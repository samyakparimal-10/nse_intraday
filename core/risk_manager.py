"""Phase 3: Read-only Risk & Trade-Card Manager.

Computes Entry, Stop-Loss (1.5x ATR), and Target (1:2 Risk-Reward) for
confirmed StrategySignal objects, and blocks duplicate alerts per stock per day.
Never places, modifies, or executes orders.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config.settings import IST, Settings
from core.db import SignalDatabase, resolve_database_url
from core.strategy import StrategySignal
from core.universe import get_symbol_sector

logger = logging.getLogger(__name__)


class RiskValidationError(ValueError):
    """Raised when signal inputs cannot produce valid risk levels."""


@dataclass(frozen=True)
class TradePlan:
    """Read-only trade-card levels derived from a StrategySignal."""

    symbol: str
    direction: str
    date_ist: str
    timestamp: datetime
    entry_price: float
    stop_loss: float
    target_price: float
    risk_per_share: float
    reward_per_share: float
    risk_reward_ratio: float
    atr: float
    vwap: float
    orb_high: float
    volume_ratio: float
    premarket_score: float
    catalyst: str
    setup_type: str = "ORB_BREAKOUT"
    suggested_qty: int = 1
    risk_inr: float = 0.0
    margin_used: float = 0.0
    sector: str = "OTHER"


@dataclass(frozen=True)
class PositionSizing:
    """Margin-capped constant-risk intraday quantity calculation."""

    qty: int
    buying_power: float
    margin_used: float
    risk_inr: float
    rejected_reason: str = ""


def compute_position_sizing(
    entry_price: float,
    risk_per_share: float,
    max_capital_per_trade: float = 2000.0,
    intraday_leverage: float = 5.0,
    risk_per_trade_inr: float = 0.0,
    min_order_value_inr: float = 0.0,
) -> PositionSizing:
    """Compute share quantity capped by slot margin, min order value, and constant rupee risk."""
    buying_power = max(0.0, float(max_capital_per_trade) * max(1.0, float(intraday_leverage)))
    if entry_price <= 0:
        return PositionSizing(0, buying_power, 0.0, 0.0, "Non-positive entry price")

    qty_margin = int(buying_power // entry_price) if buying_power > 0 else 1
    eff_lev = max(1.0, float(intraday_leverage))

    if risk_per_trade_inr > 0 and risk_per_share > 0:
        if buying_power > 0 and qty_margin < 1:
            return PositionSizing(
                0,
                buying_power,
                0.0,
                0.0,
                f"1 share (₹{entry_price:,.2f}) exceeds buying power ₹{buying_power:,.0f}",
            )
        qty_risk = int(risk_per_trade_inr // risk_per_share)
        if qty_risk < 1:
            if risk_per_share > risk_per_trade_inr * 1.5:
                return PositionSizing(
                    0,
                    buying_power,
                    0.0,
                    0.0,
                    f"1-share risk ₹{risk_per_share:,.2f} exceeds 1.5x risk budget ₹{risk_per_trade_inr:,.0f}",
                )
            qty = 1
        else:
            qty = min(qty_risk, qty_margin) if buying_power > 0 else qty_risk
    else:
        qty = max(1, qty_margin)

    order_value = round(qty * entry_price, 2)
    if min_order_value_inr > 0 and order_value < float(min_order_value_inr):
        return PositionSizing(
            0,
            buying_power,
            0.0,
            0.0,
            f"Order value ₹{order_value:,.2f} below min allocation ₹{min_order_value_inr:,.0f}",
        )

    margin_used = round((qty * entry_price) / eff_lev, 2)
    risk_inr = round(qty * max(0.0, risk_per_share), 2)
    return PositionSizing(qty=qty, buying_power=buying_power, margin_used=margin_used, risk_inr=risk_inr)


def resolve_slot_capital_budget(
    setup_type: str,
    settings: Settings,
    open_rows: list[dict] | None = None,
) -> float:
    """Return allowed margin for a trade under priority-tiered slots & free wallet cash."""
    total_cap = max(0.0, float(settings.max_capital_per_trade))
    tag = (setup_type or "").upper()
    is_ict = ("ICT" in tag) or ("STRATEGY_13" in tag)
    raw_pct = settings.ict_slot_alloc_pct if is_ict else settings.default_slot_alloc_pct
    slot_pct = min(1.0, max(0.0, float(raw_pct))) if raw_pct > 0 else 1.0
    slot_cap = round(total_cap * slot_pct, 2)

    if not settings.enforce_wallet_cash_cap or not open_rows:
        return slot_cap

    eff_lev = max(1.0, float(settings.intraday_leverage))
    locked_margin = 0.0
    for row in open_rows:
        try:
            px = float(row.get("entry_price") or 0.0)
            q = int(row.get("simulated_qty") or 0)
            if px > 0 and q > 0:
                locked_margin += (px * q) / eff_lev
        except (TypeError, ValueError):
            continue
    free_cash = max(0.0, round(total_cap - locked_margin, 2))
    return min(slot_cap, free_cash)


def round_to_tick(price: float, tick_size: float = 0.05) -> float:
    """Round a price to the nearest NSE equity tick size (default ₹0.05)."""
    if tick_size <= 0:
        return round(price, 2)
    return round(round(price / tick_size) * tick_size, 2)


class RiskManager:
    """Calculates ATR-based SL/Target levels and enforces per-stock-per-day deduping."""

    def __init__(
        self,
        settings: Settings | None = None,
        dedup_cache_path: str | Path | None = None,
        signals_db_path: str | Path | None = None,
        persist_dedup: bool = True,
    ) -> None:
        self.settings = settings or Settings()
        self.dedup_cache_path = (
            Path(dedup_cache_path) if dedup_cache_path is not None else self.settings.dedup_cache_path
        )
        self.signals_db_path = (
            Path(signals_db_path) if signals_db_path is not None else self.settings.signals_db_path
        )
        self.database_url = resolve_database_url(explicit_path=signals_db_path, settings=self.settings)
        self.persist_dedup = persist_dedup

        self._lock = threading.RLock()
        self._alerted_by_date: dict[str, set[str]] = {}
        self._alerted_counts: dict[str, dict[str, int]] = {}
        self._last_alert_ts: dict[str, dict[str, datetime]] = {}
        self.last_block_reason: str = ""
        self._load_persisted_state()

    def _load_persisted_state(self) -> None:
        """Load already-alerted symbols from dedup JSON and/or SQLite signals DB."""
        if self.persist_dedup and self.dedup_cache_path.exists():
            try:
                raw = json.loads(self.dedup_cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for date_key, syms in raw.items():
                        if isinstance(syms, list):
                            self._alerted_by_date[str(date_key)] = {
                                str(s).strip().upper() for s in syms if str(s).strip()
                            }
            except Exception as exc:
                logger.warning("Could not read dedup cache %s: %s", self.dedup_cache_path, exc)

        db = SignalDatabase(db_path=self.signals_db_path, database_url=self.database_url)
        try:
            for sym, sig_date in db.fetch_symbol_date_pairs():
                if sym and sig_date:
                    self._alerted_by_date.setdefault(str(sig_date), set()).add(
                        str(sym).strip().upper()
                    )
        except Exception as exc:
            logger.warning("Could not inspect signals DB %s for dedup: %s", self.signals_db_path, exc)

    def _save_dedup_cache(self) -> None:
        if not self.persist_dedup:
            return
        self.dedup_cache_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            date_key: sorted(syms) for date_key, syms in self._alerted_by_date.items() if syms
        }
        self.dedup_cache_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    @staticmethod
    def _normalize_date(ts: datetime) -> str:
        ts_ist = ts.astimezone(IST) if ts.tzinfo else ts.replace(tzinfo=IST)
        return ts_ist.strftime("%Y-%m-%d")

    def calculate_levels(
        self,
        entry_price: float,
        atr: float,
        direction: str = "BUY",
    ) -> tuple[float, float, float, float, float, float]:
        """Return (entry, stop_loss, target, risk_per_share, reward_per_share, actual_rr)."""
        if entry_price <= 0:
            raise RiskValidationError(f"Entry price must be positive (got {entry_price}).")
        if atr <= 0:
            raise RiskValidationError(f"ATR must be positive (got {atr}).")

        dir_norm = direction.strip().upper()
        if dir_norm not in ("BUY", "SELL"):
            raise RiskValidationError(f"Unsupported direction '{direction}'. Expected BUY or SELL.")

        tick = self.settings.tick_size
        entry = round_to_tick(entry_price, tick)
        raw_risk = max(tick, atr * self.settings.atr_sl_multiplier)
        sign = 1 if dir_norm == "BUY" else -1

        stop_loss = round_to_tick(entry - sign * raw_risk, tick)
        if dir_norm == "BUY" and stop_loss >= entry:
            stop_loss = round(entry - tick, 2)
        elif dir_norm == "SELL" and stop_loss <= entry:
            stop_loss = round(entry + tick, 2)

        if stop_loss <= 0:
            raise RiskValidationError(
                f"Computed stop-loss ({stop_loss}) is non-positive for entry {entry} and ATR {atr}."
            )

        risk_per_share = round(abs(entry - stop_loss), 2)
        target_price = round_to_tick(
            entry + sign * self.settings.risk_reward_ratio * risk_per_share,
            tick,
        )
        if target_price <= 0:
            raise RiskValidationError(f"Computed target price ({target_price}) must be positive.")

        reward_per_share = round(abs(target_price - entry), 2)
        actual_rr = round(reward_per_share / risk_per_share, 2)
        return entry, stop_loss, target_price, risk_per_share, reward_per_share, actual_rr

    def is_duplicate(self, symbol: str, date_ist: str) -> bool:
        """Return True if an alert has already been registered for symbol on date_ist."""
        sym = symbol.strip().upper().removesuffix("-EQ")
        with self._lock:
            return sym in self._alerted_by_date.get(date_ist, set())

    def alerted_symbols(self, date_ist: str) -> set[str]:
        """Return a copy of symbols already alerted on date_ist."""
        with self._lock:
            return set(self._alerted_by_date.get(date_ist, set()))

    def check_portfolio_guardrails(
        self,
        symbol: str,
        direction: str,
        date_ist: str,
    ) -> tuple[bool, str]:
        """Check daily kill-switch, max trades/day, max open trades, and sector caps."""
        sym = symbol.strip().upper().removesuffix("-EQ")
        dir_norm = direction.strip().upper()
        sector = get_symbol_sector(sym)

        need_db = any(
            v > 0
            for v in (
                self.settings.max_trades_per_day,
                self.settings.max_open_trades,
                self.settings.daily_max_loss_r,
                self.settings.max_sector_positions,
            )
        )
        if not need_db:
            return True, ""

        db = SignalDatabase(db_path=self.signals_db_path, database_url=self.database_url)
        try:
            today_rows = db.fetch_signals(date_ist=date_ist)
        except Exception as exc:
            logger.warning("Portfolio guardrail DB check failed: %s", exc)
            today_rows = []

        if self.settings.daily_max_loss_r > 0:
            realized_r = sum(
                float(r["r_multiple"])
                for r in today_rows
                if r.get("status") != "OPEN" and r.get("r_multiple") is not None
            )
            if realized_r <= -float(self.settings.daily_max_loss_r):
                return (
                    False,
                    f"Daily loss limit reached ({realized_r:+.2f}R <= -{self.settings.daily_max_loss_r:.1f}R); halted for {date_ist}.",
                )

        if self.settings.max_trades_per_day > 0:
            day_count = max(len(today_rows), len(self._alerted_by_date.get(date_ist, set())))
            if day_count >= self.settings.max_trades_per_day:
                return (
                    False,
                    f"Daily max trades cap reached ({day_count}/{self.settings.max_trades_per_day}).",
                )

        open_rows = [r for r in today_rows if r.get("status") == "OPEN"]
        if self.settings.max_open_trades > 0 and len(open_rows) >= self.settings.max_open_trades:
            return (
                False,
                f"Max concurrent open trades reached ({len(open_rows)}/{self.settings.max_open_trades}).",
            )

        if self.settings.max_sector_positions > 0 and sector != "OTHER":
            same_sector_open = sum(
                1
                for r in open_rows
                if str(r.get("direction", "")).upper() == dir_norm
                and get_symbol_sector(str(r.get("symbol", ""))) == sector
            )
            if same_sector_open >= self.settings.max_sector_positions:
                return (
                    False,
                    f"Sector correlation cap reached for {sector} {dir_norm} ({same_sector_open}/{self.settings.max_sector_positions}).",
                )

        return True, ""

    def evaluate_and_register(self, signal: StrategySignal) -> TradePlan | None:
        """Build a TradePlan from a StrategySignal, enforcing dedup, sizing & portfolio caps."""
        sym = signal.symbol.strip().upper().removesuffix("-EQ")
        date_ist = self._normalize_date(signal.timestamp)
        sector = get_symbol_sector(sym)

        with self._lock:
            self.last_block_reason = ""
            day_set = self._alerted_by_date.setdefault(date_ist, set())
            day_counts = self._alerted_counts.setdefault(date_ist, {})
            day_ts = self._last_alert_ts.setdefault(date_ist, {})
            max_per_day = max(1, int(getattr(self.settings, "max_alerts_per_stock_per_day", 1)))
            cooldown_mins = max(0, int(getattr(self.settings, "alert_cooldown_minutes", 15)))
            sig_ts_ist = (
                signal.timestamp.astimezone(IST)
                if signal.timestamp.tzinfo
                else signal.timestamp.replace(tzinfo=IST)
            )

            if max_per_day <= 1:
                if sym in day_set:
                    self.last_block_reason = f"Duplicate alert blocked for {sym} on {date_ist}."
                    logger.info(self.last_block_reason)
                    return None
            else:
                db = SignalDatabase(db_path=self.signals_db_path, database_url=self.database_url)
                sym_rows: list[dict] = []
                try:
                    sym_rows = db.fetch_signals(date_ist=date_ist, symbol=sym)
                except Exception:
                    sym_rows = []
                if any(str(r.get("status", "")).upper() == "OPEN" for r in sym_rows):
                    self.last_block_reason = f"Active OPEN trade already running for {sym} on {date_ist}."
                    logger.info(self.last_block_reason)
                    return None
                eff_count = max(len(sym_rows), day_counts.get(sym, 0))
                if eff_count >= max_per_day:
                    self.last_block_reason = f"Daily alert cap ({eff_count}/{max_per_day}) reached for {sym} on {date_ist}."
                    logger.info(self.last_block_reason)
                    return None
                last_seen = day_ts.get(sym)
                for row in sym_rows:
                    try:
                        row_ts = datetime.fromisoformat(str(row.get("signal_time_ist", "")))
                        if row_ts.tzinfo is None:
                            row_ts = row_ts.replace(tzinfo=IST)
                        if last_seen is None or row_ts > last_seen:
                            last_seen = row_ts
                    except ValueError:
                        continue
                if cooldown_mins > 0 and last_seen is not None:
                    elapsed = (sig_ts_ist - last_seen).total_seconds()
                    if elapsed < cooldown_mins * 60:
                        self.last_block_reason = f"Cooldown active for {sym} ({int(elapsed // 60)}m/{cooldown_mins}m)."
                        logger.info(self.last_block_reason)
                        return None

            ok_guard, guard_reason = self.check_portfolio_guardrails(sym, signal.direction, date_ist)
            if not ok_guard:
                self.last_block_reason = guard_reason
                logger.info("Signal blocked for %s: %s", sym, guard_reason)
                return None

            if (
                signal.suggested_stop_loss is not None
                and signal.suggested_target_price is not None
                and signal.suggested_stop_loss > 0
                and signal.suggested_target_price > 0
            ):
                tick = self.settings.tick_size
                entry = round_to_tick(signal.entry_price, tick)
                stop_loss = round_to_tick(signal.suggested_stop_loss, tick)
                target = round_to_tick(signal.suggested_target_price, tick)
                dir_norm = signal.direction.strip().upper()
                valid_levels = (
                    (dir_norm == "BUY" and stop_loss < entry < target)
                    or (dir_norm == "SELL" and target < entry < stop_loss)
                )
                if valid_levels and round(abs(entry - stop_loss), 2) >= tick:
                    risk = round(abs(entry - stop_loss), 2)
                    reward = round(abs(target - entry), 2)
                    rr = round(reward / risk, 2)
                else:
                    entry, stop_loss, target, risk, reward, rr = self.calculate_levels(
                        entry_price=signal.entry_price,
                        atr=signal.atr,
                        direction=signal.direction,
                    )
            else:
                entry, stop_loss, target, risk, reward, rr = self.calculate_levels(
                    entry_price=signal.entry_price,
                    atr=signal.atr,
                    direction=signal.direction,
                )

            open_rows: list[dict] = []
            if self.settings.enforce_wallet_cash_cap:
                try:
                    db = SignalDatabase(db_path=self.signals_db_path, database_url=self.database_url)
                    open_rows = db.fetch_signals(status="OPEN", date_ist=date_ist)
                except Exception as exc:
                    logger.warning("Open margin DB check failed: %s", exc)

            slot_budget = resolve_slot_capital_budget(
                setup_type=signal.setup_type,
                settings=self.settings,
                open_rows=open_rows,
            )
            sizing = compute_position_sizing(
                entry_price=entry,
                risk_per_share=risk,
                max_capital_per_trade=slot_budget,
                intraday_leverage=self.settings.intraday_leverage,
                risk_per_trade_inr=self.settings.risk_per_trade_inr,
                min_order_value_inr=self.settings.min_order_value_inr,
            )
            if sizing.qty < 1:
                self.last_block_reason = f"Position sizing rejected {sym}: {sizing.rejected_reason}"
                logger.info(self.last_block_reason)
                return None

            day_set.add(sym)
            day_counts[sym] = day_counts.get(sym, 0) + 1
            day_ts[sym] = sig_ts_ist
            self._save_dedup_cache()

        return TradePlan(
            symbol=sym,
            direction=signal.direction,
            date_ist=date_ist,
            timestamp=signal.timestamp,
            entry_price=entry,
            stop_loss=stop_loss,
            target_price=target,
            risk_per_share=risk,
            reward_per_share=reward,
            risk_reward_ratio=rr,
            atr=signal.atr,
            vwap=signal.vwap,
            orb_high=signal.orb_high,
            volume_ratio=signal.volume_ratio,
            premarket_score=signal.premarket_score,
            catalyst=signal.catalyst,
            setup_type=signal.setup_type,
            suggested_qty=sizing.qty,
            risk_inr=sizing.risk_inr,
            margin_used=sizing.margin_used,
            sector=sector,
        )
