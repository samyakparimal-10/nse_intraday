"""Phase 4: SQLite Trueness Tracker & 3:30 PM Daily Accuracy Reporter.

Logs every confirmed signal as OPEN in data/signals.db, monitors subsequent
live candles/ticks to mark TARGET_HIT or SL_HIT (or EXPIRED at 15:15 IST),
and computes daily Win Rate %, Avg R:R, and simulated PnL.
Read-only analytics only—never places orders.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config.settings import IST, Settings
from core.risk_manager import TradePlan

logger = logging.getLogger(__name__)

STATUS_OPEN = "OPEN"
STATUS_TARGET_HIT = "TARGET_HIT"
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


def _ensure_ist(ts: datetime) -> datetime:
    return ts.astimezone(IST) if ts.tzinfo else ts.replace(tzinfo=IST)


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
        self.simulated_risk_per_trade = simulated_risk_per_trade
        self._lock = threading.RLock()
        self._last_prices: dict[str, float] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    date_ist TEXT NOT NULL,
                    signal_time_ist TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target_price REAL NOT NULL,
                    risk_per_share REAL NOT NULL,
                    reward_per_share REAL NOT NULL,
                    atr REAL NOT NULL,
                    vwap REAL NOT NULL,
                    orb_high REAL NOT NULL,
                    volume_ratio REAL NOT NULL,
                    premarket_score REAL NOT NULL,
                    catalyst TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    exit_price REAL,
                    exit_time_ist TEXT,
                    pnl_per_share REAL,
                    r_multiple REAL,
                    simulated_qty INTEGER NOT NULL DEFAULT 1,
                    simulated_pnl REAL,
                    setup_type TEXT NOT NULL DEFAULT 'ORB_BREAKOUT',
                    created_at_ist TEXT NOT NULL,
                    UNIQUE(symbol, date_ist)
                )
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(signals)").fetchall()}
            if "setup_type" not in cols:
                conn.execute(
                    "ALTER TABLE signals ADD COLUMN setup_type TEXT NOT NULL DEFAULT 'ORB_BREAKOUT'"
                )
            conn.commit()

    @staticmethod
    def _row_to_signal(row: sqlite3.Row) -> TrackedSignal:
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
            setup_type=str(row["setup_type"]) if "setup_type" in row.keys() and row["setup_type"] else "ORB_BREAKOUT",
        )

    def _compute_simulated_qty(self, entry_price: float, risk_per_share: float) -> int:
        """Compute quantity using 5x intraday leverage on capital (or explicit test risk override)."""
        if self.simulated_risk_per_trade is not None:
            if self.simulated_risk_per_trade <= 0 or risk_per_share <= 0:
                return 1
            return max(1, int(self.simulated_risk_per_trade // risk_per_share))

        buying_power = self.settings.max_capital_per_trade * self.settings.intraday_leverage
        if buying_power <= 0 or entry_price <= 0:
            return 1
        return max(1, int(buying_power // entry_price))

    def log_signal(self, plan: TradePlan) -> TrackedSignal | None:
        """Persist a new TradePlan as OPEN. Returns None if duplicate for (symbol, date_ist)."""
        sig_ts = _ensure_ist(plan.timestamp).isoformat(timespec="seconds")
        now_str = datetime.now(IST).isoformat(timespec="seconds")
        sim_qty = self._compute_simulated_qty(plan.entry_price, plan.risk_per_share)

        with self._lock, self._connect() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO signals (
                        symbol, direction, date_ist, signal_time_ist,
                        entry_price, stop_loss, target_price,
                        risk_per_share, reward_per_share,
                        atr, vwap, orb_high, volume_ratio,
                        premarket_score, catalyst, status,
                        simulated_qty, setup_type, created_at_ist
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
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
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM signals WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
                return self._row_to_signal(row)
            except sqlite3.IntegrityError:
                logger.info(
                    "Signal already logged for %s on %s; skipping duplicate DB insert.",
                    plan.symbol,
                    plan.date_ist,
                )
                return None

    def get_open_signals(self, date_ist: str | None = None) -> list[TrackedSignal]:
        """Return all OPEN signals (optionally filtered by date_ist)."""
        with self._lock, self._connect() as conn:
            if date_ist:
                rows = conn.execute(
                    "SELECT * FROM signals WHERE status = ? AND date_ist = ? ORDER BY id",
                    (STATUS_OPEN, date_ist),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM signals WHERE status = ? ORDER BY id",
                    (STATUS_OPEN,),
                ).fetchall()
            return [self._row_to_signal(r) for r in rows]

    def get_signals_for_date(self, date_ist: str) -> list[TrackedSignal]:
        """Return all signals logged on date_ist."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM signals WHERE date_ist = ? ORDER BY id",
                (date_ist,),
            ).fetchall()
            return [self._row_to_signal(r) for r in rows]

    def _close_signal(
        self,
        conn: sqlite3.Connection,
        sig: TrackedSignal,
        status: str,
        exit_price: float,
        exit_time_ist: datetime,
    ) -> TrackedSignal:
        sign = 1.0 if sig.direction == "BUY" else -1.0
        pnl_per_share = round(sign * (exit_price - sig.entry_price), 2)
        r_multiple = round(pnl_per_share / sig.risk_per_share, 2) if sig.risk_per_share > 0 else 0.0
        sim_pnl = round(pnl_per_share * sig.simulated_qty, 2)
        exit_ts_str = _ensure_ist(exit_time_ist).isoformat(timespec="seconds")

        conn.execute(
            """
            UPDATE signals
            SET status = ?, exit_price = ?, exit_time_ist = ?,
                pnl_per_share = ?, r_multiple = ?, simulated_pnl = ?
            WHERE id = ?
            """,
            (
                status,
                round(exit_price, 2),
                exit_ts_str,
                pnl_per_share,
                r_multiple,
                sim_pnl,
                sig.id,
            ),
        )
        row = conn.execute("SELECT * FROM signals WHERE id = ?", (sig.id,)).fetchone()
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

        with self._lock, self._connect() as conn:
            self._last_prices[sym] = float(close)
            rows = conn.execute(
                "SELECT * FROM signals WHERE symbol = ? AND date_ist = ? AND status = ?",
                (sym, date_str, STATUS_OPEN),
            ).fetchall()

            for row in rows:
                sig = self._row_to_signal(row)
                sig_dt = datetime.fromisoformat(sig.signal_time_ist)
                if ts_ist <= sig_dt:
                    continue

                if ts_ist.time() >= self.settings.signal_cutoff:
                    transitions.append(
                        self._close_signal(conn, sig, STATUS_EXPIRED, close, ts_ist)
                    )
                    continue

                if sig.direction == "BUY":
                    hit_sl = low <= sig.stop_loss
                    hit_target = high >= sig.target_price
                else:
                    hit_sl = high >= sig.stop_loss
                    hit_target = low <= sig.target_price

                if hit_sl:
                    transitions.append(
                        self._close_signal(conn, sig, STATUS_SL_HIT, sig.stop_loss, ts_ist)
                    )
                elif hit_target:
                    transitions.append(
                        self._close_signal(conn, sig, STATUS_TARGET_HIT, sig.target_price, ts_ist)
                    )

            if transitions:
                conn.commit()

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
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM signals WHERE date_ist = ? AND status = ? ORDER BY id",
                (target_date, STATUS_OPEN),
            ).fetchall()

            for row in rows:
                sig = self._row_to_signal(row)
                exit_px = price_lookup.get(sig.symbol, sig.entry_price)
                expired.append(
                    self._close_signal(conn, sig, STATUS_EXPIRED, exit_px, current)
                )

            if expired:
                conn.commit()

        return expired

    def generate_daily_report(self, date_ist: str | None = None) -> DailyReport:
        """Build the 3:30 PM Daily Accuracy Report (Win Rate %, Avg R:R, simulated PnL)."""
        target_date = date_ist or datetime.now(IST).strftime("%Y-%m-%d")
        signals = self.get_signals_for_date(target_date)

        target_hits = sum(1 for s in signals if s.status == STATUS_TARGET_HIT)
        sl_hits = sum(1 for s in signals if s.status == STATUS_SL_HIT)
        expired = sum(1 for s in signals if s.status == STATUS_EXPIRED)
        still_open = sum(1 for s in signals if s.status == STATUS_OPEN)

        decided = target_hits + sl_hits
        win_rate_pct = round((target_hits / decided) * 100.0, 2) if decided > 0 else 0.0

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
        )
