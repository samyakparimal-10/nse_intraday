"""Phase 4: SQLite Trueness Tracker & 3:30 PM Daily Accuracy Reporter.

Logs every confirmed signal as OPEN in data/signals.db, monitors subsequent
live candles/ticks to mark TARGET_HIT or SL_HIT (or EXPIRED at 15:15 IST),
and computes daily Win Rate %, Avg R:R, and simulated PnL.
Read-only analytics only—never places orders.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import IST, Settings
from core.db import SignalDatabase, resolve_database_url
from core.risk_manager import TradePlan, compute_position_sizing, round_to_tick

logger = logging.getLogger(__name__)

STATUS_OPEN = "OPEN"
STATUS_TARGET_HIT = "TARGET_HIT"
STATUS_TRAIL_PROFIT = "TRAIL_PROFIT"
STATUS_SL_HIT = "SL_HIT"
STATUS_EXPIRED = "EXPIRED"


@dataclass(frozen=True)
class TrackedSignal:
    """Persisted signal record in SQLite."""

    id: int
    symbol: str
    direction: str
    date_ist: str
    signal_time_ist: str
    entry_price: float
    stop_loss: float
    target_price: float
    risk_per_share: float
    reward_per_share: float
    atr: float
    vwap: float
    orb_high: float
    volume_ratio: float
    premarket_score: float
    catalyst: str
    status: str
    exit_price: float | None
    exit_time_ist: str | None
    pnl_per_share: float | None
    r_multiple: float | None
    simulated_qty: int
    simulated_pnl: float | None
    setup_type: str = "ORB_BREAKOUT"


@dataclass(frozen=True)
class DailyReport:
    """3:30 PM IST Daily Accuracy Scorecard."""

    date_ist: str
    total_signals: int
    target_hits: int
    sl_hits: int
    expired: int
    still_open: int
    win_rate_pct: float
    avg_rr: float
    simulated_pnl: float
    signals: list[TrackedSignal]
    trail_profits: int = 0


def _ensure_ist(ts: datetime) -> datetime:
    return ts.astimezone(IST) if ts.tzinfo else ts.replace(tzinfo=IST)


def compute_shoonya_charge_breakdown(
    entry_price: float,
    exit_price: float,
    qty: int,
    direction: str = "BUY",
) -> dict[str, float]:
    """Compute exact Shoonya NSE Equity Intraday (MIS) brokerage + statutory charges.

    Matches Shoonya's retail tariff:
      - Brokerage: 0.03% of order value or ₹5 per executed order, whichever is lower (buy + sell = 2 orders)
      - STT: 0.025% on sell-side turnover
      - NSE Exchange + IPFT: 0.00307% on total turnover (0.00297% txn + 0.0001% IPFT)
      - SEBI Turnover Fee: ₹10 per crore (0.0001%) on total turnover
      - Stamp Duty: 0.003% on buy-side turnover
      - GST: 18% on (brokerage + NSE/IPFT + SEBI)
    """
    eff_qty = max(1, int(qty))
    dir_norm = (direction or "BUY").strip().upper()
    if dir_norm == "BUY":
        buy_val = max(0.0, float(entry_price)) * eff_qty
        sell_val = max(0.0, float(exit_price)) * eff_qty
    else:
        sell_val = max(0.0, float(entry_price)) * eff_qty
        buy_val = max(0.0, float(exit_price)) * eff_qty

    turnover = buy_val + sell_val
    brokerage = min(buy_val * 0.0003, 5.0) + min(sell_val * 0.0003, 5.0)
    stt = sell_val * 0.00025
    exchange_ipft = turnover * 0.0000307
    sebi = turnover * 0.000001
    stamp = buy_val * 0.00003
    gst = 0.18 * (brokerage + exchange_ipft + sebi)
    total = brokerage + stt + exchange_ipft + sebi + stamp + gst
    return {
        "turnover": round(turnover, 2),
        "brokerage": round(brokerage, 2),
        "stt": round(stt, 2),
        "exchange_ipft": round(exchange_ipft, 2),
        "sebi": round(sebi, 2),
        "stamp": round(stamp, 2),
        "gst": round(gst, 2),
        "total": round(total, 2),
    }


def compute_shoonya_intraday_charges(
    entry_price: float,
    exit_price: float,
    qty: int,
    direction: str = "BUY",
) -> float:
    """Return total round-trip Shoonya NSE intraday MIS brokerage and statutory fees in INR."""
    return compute_shoonya_charge_breakdown(
        entry_price=entry_price,
        exit_price=exit_price,
        qty=qty,
        direction=direction,
    )["total"]


class SignalTracker:
    """SQLite-backed signal lifecycle and accuracy tracker."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        settings: Settings | None = None,
        simulated_risk_per_trade: float | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.db_path = Path(db_path) if db_path is not None else self.settings.signals_db_path
        self.database_url = resolve_database_url(explicit_path=db_path, settings=self.settings)
        self.simulated_risk_per_trade = simulated_risk_per_trade
        self._lock = threading.RLock()
        self._last_prices: dict[str, float] = {}
        self._trail_updates: list[tuple[TrackedSignal, str]] = []
        self._db = SignalDatabase(db_path=self.db_path, database_url=self.database_url)
        self._init_db()

    def _init_db(self) -> None:
        self._db.init_schema()

    @staticmethod
    def _row_to_signal(row: dict[str, Any]) -> TrackedSignal:
        return TrackedSignal(
            id=int(row["id"]),
            symbol=str(row["symbol"]),
            direction=str(row["direction"]),
            date_ist=str(row["date_ist"]),
            signal_time_ist=str(row["signal_time_ist"]),
            entry_price=float(row["entry_price"]),
            stop_loss=float(row["stop_loss"]),
            target_price=float(row["target_price"]),
            risk_per_share=float(row["risk_per_share"]),
            reward_per_share=float(row["reward_per_share"]),
            atr=float(row["atr"]),
            vwap=float(row["vwap"]),
            orb_high=float(row["orb_high"]),
            volume_ratio=float(row["volume_ratio"]),
            premarket_score=float(row["premarket_score"]),
            catalyst=str(row["catalyst"]),
            status=str(row["status"]),
            exit_price=float(row["exit_price"]) if row["exit_price"] is not None else None,
            exit_time_ist=str(row["exit_time_ist"]) if row["exit_time_ist"] is not None else None,
            pnl_per_share=float(row["pnl_per_share"]) if row["pnl_per_share"] is not None else None,
            r_multiple=float(row["r_multiple"]) if row["r_multiple"] is not None else None,
            simulated_qty=int(row["simulated_qty"]),
            simulated_pnl=float(row["simulated_pnl"]) if row["simulated_pnl"] is not None else None,
            setup_type=str(row.get("setup_type") or "ORB_BREAKOUT"),
        )

    def _compute_simulated_qty(self, entry_price: float, risk_per_share: float) -> int:
        """Compute quantity using constant rupee risk capped by 5x intraday margin."""
        if self.simulated_risk_per_trade is not None:
            if self.simulated_risk_per_trade <= 0 or risk_per_share <= 0:
                return 1
            return max(1, int(self.simulated_risk_per_trade // risk_per_share))

        sizing = compute_position_sizing(
            entry_price=entry_price,
            risk_per_share=risk_per_share,
            max_capital_per_trade=self.settings.max_capital_per_trade,
            intraday_leverage=self.settings.intraday_leverage,
            risk_per_trade_inr=self.settings.risk_per_trade_inr,
        )
        return max(1, sizing.qty)

    def drain_trail_updates(self) -> list[tuple[TrackedSignal, str]]:
        """Pop queued breakeven / trailing stop notifications produced by on_candle()."""
        with self._lock:
            out = list(self._trail_updates)
            self._trail_updates.clear()
            return out

    def log_signal(self, plan: TradePlan) -> TrackedSignal | None:
        """Persist a new TradePlan as OPEN, enforcing max alerts/day, open-trade lock, and cooldown."""
        sig_dt = _ensure_ist(plan.timestamp)
        sig_ts = sig_dt.isoformat(timespec="seconds")
        now_str = datetime.now(IST).isoformat(timespec="seconds")
        max_per_day = max(1, int(getattr(self.settings, "max_alerts_per_stock_per_day", 1)))
        cooldown_mins = max(0, int(getattr(self.settings, "alert_cooldown_minutes", 15)))

        existing = self._db.fetch_signals(date_ist=plan.date_ist, symbol=plan.symbol)
        if max_per_day <= 1:
            if existing:
                logger.info("Signal already logged for %s on %s; skipping duplicate DB insert.", plan.symbol, plan.date_ist)
                return None
        else:
            if any(str(r.get("status", "")).upper() == STATUS_OPEN for r in existing):
                logger.info("Signal skipped for %s on %s: prior signal still OPEN.", plan.symbol, plan.date_ist)
                return None
            if len(existing) >= max_per_day:
                logger.info(
                    "Daily max alerts (%d/%d) reached for %s on %s.",
                    len(existing),
                    max_per_day,
                    plan.symbol,
                    plan.date_ist,
                )
                return None
            if cooldown_mins > 0 and existing:
                latest_prev: datetime | None = None
                for row in existing:
                    try:
                        ts_prev = _ensure_ist(datetime.fromisoformat(str(row.get("signal_time_ist", ""))))
                        if latest_prev is None or ts_prev > latest_prev:
                            latest_prev = ts_prev
                    except ValueError:
                        continue
                if latest_prev is not None and (sig_dt - latest_prev).total_seconds() < cooldown_mins * 60:
                    logger.info("Signal cooldown active for %s (%dm required).", plan.symbol, cooldown_mins)
                    return None

        sim_qty = (
            int(plan.suggested_qty)
            if (self.simulated_risk_per_trade is None and plan.margin_used > 0 and plan.suggested_qty >= 1)
            else self._compute_simulated_qty(plan.entry_price, plan.risk_per_share)
        )

        row = self._db.insert_signal(
            (
                plan.symbol,
                plan.direction,
                plan.date_ist,
                sig_ts,
                plan.entry_price,
                plan.stop_loss,
                plan.target_price,
                plan.risk_per_share,
                plan.reward_per_share,
                plan.atr,
                plan.vwap,
                plan.orb_high,
                plan.volume_ratio,
                plan.premarket_score,
                plan.catalyst,
                STATUS_OPEN,
                sim_qty,
                plan.setup_type,
                now_str,
            )
        )
        if row is None:
            logger.info(
                "Signal already logged for %s on %s; skipping duplicate DB insert.",
                plan.symbol,
                plan.date_ist,
            )
            return None
        return self._row_to_signal(row)

    def get_open_signals(self, date_ist: str | None = None) -> list[TrackedSignal]:
        """Return all OPEN signals (optionally filtered by date_ist)."""
        with self._lock:
            rows = self._db.fetch_signals(status=STATUS_OPEN, date_ist=date_ist)
            return [self._row_to_signal(r) for r in rows]

    def get_signals_for_date(self, date_ist: str) -> list[TrackedSignal]:
        """Return all signals logged on date_ist."""
        with self._lock:
            rows = self._db.fetch_signals(date_ist=date_ist)
            return [self._row_to_signal(r) for r in rows]

    def _close_signal(
        self,
        sig: TrackedSignal,
        status: str,
        exit_price: float,
        exit_time_ist: datetime,
    ) -> TrackedSignal:
        sign = 1.0 if sig.direction == "BUY" else -1.0
        eff_qty = max(1, int(sig.simulated_qty))
        gross_pnl_per_share = sign * (exit_price - sig.entry_price)
        avg_px = (sig.entry_price + exit_price) * 0.5
        slippage_per_share = avg_px * max(0.0, float(self.settings.live_cost_pct))
        shoonya_fees = (
            compute_shoonya_intraday_charges(sig.entry_price, exit_price, eff_qty, sig.direction)
            if self.settings.use_shoonya_charges
            else 0.0
        )
        fee_per_share = shoonya_fees / eff_qty
        pnl_per_share = round(gross_pnl_per_share - slippage_per_share - fee_per_share, 2)
        r_multiple = round(pnl_per_share / sig.risk_per_share, 2) if sig.risk_per_share > 0 else 0.0
        sim_pnl = round(pnl_per_share * eff_qty, 2)
        exit_ts_str = _ensure_ist(exit_time_ist).isoformat(timespec="seconds")

        row = self._db.update_signal_close(
            signal_id=sig.id,
            status=status,
            exit_price=round(exit_price, 2),
            exit_time_ist=exit_ts_str,
            pnl_per_share=pnl_per_share,
            r_multiple=r_multiple,
            simulated_pnl=sim_pnl,
        )
        return self._row_to_signal(row)

    def on_candle(
        self,
        symbol: str,
        high: float,
        low: float,
        close: float,
        timestamp: datetime,
    ) -> list[TrackedSignal]:
        """Evaluate an incoming completed candle against any OPEN signals for symbol.

        Conservative tie-break: if both SL and Target fall within the same bar's
        [low, high] range, SL_HIT takes precedence. Candles at or before signal
        entry timestamp are ignored. At/after 15:15 IST, remaining OPEN signals
        for that date are marked EXPIRED.
        """
        sym = symbol.strip().upper().removesuffix("-EQ")
        ts_ist = _ensure_ist(timestamp)
        date_str = ts_ist.strftime("%Y-%m-%d")

        transitions: list[TrackedSignal] = []

        with self._lock:
            self._last_prices[sym] = float(close)
            rows = self._db.fetch_signals(status=STATUS_OPEN, date_ist=date_str, symbol=sym)

            for row in rows:
                sig = self._row_to_signal(row)
                sig_dt = datetime.fromisoformat(sig.signal_time_ist)
                if ts_ist <= sig_dt:
                    continue

                if ts_ist.time() >= self.settings.signal_cutoff:
                    transitions.append(
                        self._close_signal(sig, STATUS_EXPIRED, close, ts_ist)
                    )
                    continue

                if sig.direction == "BUY":
                    hit_sl = low <= sig.stop_loss
                    hit_target = high >= sig.target_price
                else:
                    hit_sl = high >= sig.stop_loss
                    hit_target = low <= sig.target_price

                if hit_sl:
                    is_trail_locked = (
                        (sig.direction == "BUY" and sig.stop_loss >= sig.entry_price)
                        or (sig.direction == "SELL" and sig.stop_loss <= sig.entry_price)
                    )
                    close_status = STATUS_TRAIL_PROFIT if is_trail_locked else STATUS_SL_HIT
                    transitions.append(
                        self._close_signal(sig, close_status, sig.stop_loss, ts_ist)
                    )
                elif hit_target:
                    transitions.append(
                        self._close_signal(sig, STATUS_TARGET_HIT, sig.target_price, ts_ist)
                    )
                elif self.settings.enable_breakeven_lock and sig.risk_per_share > 0:
                    tick = self.settings.tick_size
                    sign = 1.0 if sig.direction == "BUY" else -1.0
                    mfe_r = (
                        (high - sig.entry_price) / sig.risk_per_share
                        if sig.direction == "BUY"
                        else (sig.entry_price - low) / sig.risk_per_share
                    )
                    candidate_sl: float | None = None
                    stage_label = ""
                    if mfe_r >= 1.65:
                        candidate_sl = round_to_tick(sig.entry_price + sign * 0.75 * sig.risk_per_share, tick)
                        stage_label = "+0.75R Trail Lock"
                    elif mfe_r >= 1.30:
                        fee_buf = sig.entry_price * max(0.0, float(self.settings.live_cost_pct))
                        candidate_sl = round_to_tick(sig.entry_price + sign * fee_buf, tick)
                        stage_label = "Breakeven Lock (0R)"

                    if candidate_sl is not None and candidate_sl > 0:
                        tightened = (
                            (sig.direction == "BUY" and candidate_sl > sig.stop_loss)
                            or (sig.direction == "SELL" and candidate_sl < sig.stop_loss)
                        )
                        if tightened:
                            updated_row = self._db.update_signal_stop_loss(sig.id, candidate_sl)
                            self._trail_updates.append((self._row_to_signal(updated_row), stage_label))

        return transitions

    def on_tick(self, symbol: str, price: float, timestamp: datetime) -> list[TrackedSignal]:
        """Evaluate a live tick price against any OPEN signals for symbol."""
        return self.on_candle(
            symbol=symbol,
            high=price,
            low=price,
            close=price,
            timestamp=timestamp,
        )

    def expire_open_signals(
        self,
        date_ist: str | None = None,
        now: datetime | None = None,
        last_prices: dict[str, float] | None = None,
    ) -> list[TrackedSignal]:
        """Mark any remaining OPEN signals for date_ist as EXPIRED (used at 15:15 IST)."""
        current = _ensure_ist(now) if now else datetime.now(IST)
        target_date = date_ist or current.strftime("%Y-%m-%d")
        price_lookup = dict(self._last_prices)
        if last_prices:
            price_lookup.update({k.upper(): float(v) for k, v in last_prices.items()})

        expired: list[TrackedSignal] = []
        with self._lock:
            rows = self._db.fetch_signals(status=STATUS_OPEN, date_ist=target_date)
            for row in rows:
                sig = self._row_to_signal(row)
                exit_px = price_lookup.get(sig.symbol, sig.entry_price)
                expired.append(
                    self._close_signal(sig, STATUS_EXPIRED, exit_px, current)
                )

        return expired

    def generate_daily_report(self, date_ist: str | None = None) -> DailyReport:
        """Build the 3:30 PM Daily Accuracy Report (Win Rate %, Avg R:R, simulated PnL)."""
        target_date = date_ist or datetime.now(IST).strftime("%Y-%m-%d")
        signals = self.get_signals_for_date(target_date)

        target_hits = sum(1 for s in signals if s.status == STATUS_TARGET_HIT)
        trail_profits = sum(1 for s in signals if s.status == STATUS_TRAIL_PROFIT)
        sl_hits = sum(1 for s in signals if s.status == STATUS_SL_HIT)
        expired = sum(1 for s in signals if s.status == STATUS_EXPIRED)
        still_open = sum(1 for s in signals if s.status == STATUS_OPEN)

        decided = target_hits + trail_profits + sl_hits
        win_rate_pct = round(((target_hits + trail_profits) / decided) * 100.0, 2) if decided > 0 else 0.0

        resolved = [s for s in signals if s.status != STATUS_OPEN and s.r_multiple is not None]
        avg_rr = (
            round(sum(s.r_multiple for s in resolved if s.r_multiple is not None) / len(resolved), 2)
            if resolved
            else 0.0
        )
        simulated_pnl = round(
            sum(s.simulated_pnl for s in resolved if s.simulated_pnl is not None), 2
        )

        return DailyReport(
            date_ist=target_date,
            total_signals=len(signals),
            target_hits=target_hits,
            sl_hits=sl_hits,
            expired=expired,
            still_open=still_open,
            win_rate_pct=win_rate_pct,
            avg_rr=avg_rr,
            simulated_pnl=simulated_pnl,
            signals=signals,
            trail_profits=trail_profits,
        )
