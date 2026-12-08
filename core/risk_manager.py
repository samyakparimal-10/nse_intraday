"""Phase 3: Read-only Risk & Trade-Card Manager.

Computes Entry, Stop-Loss (1.5x ATR), and Target (1:2 Risk-Reward) for
confirmed StrategySignal objects, and blocks duplicate alerts per stock per day.
Never places, modifies, or executes orders.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config.settings import IST, Settings
from core.strategy import StrategySignal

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
        self.persist_dedup = persist_dedup

        self._lock = threading.RLock()
        self._alerted_by_date: dict[str, set[str]] = {}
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

        if self.signals_db_path.exists():
            try:
                with sqlite3.connect(self.signals_db_path) as conn:
                    row = conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='signals'"
                    ).fetchone()
                    if row:
                        for sym, sig_date in conn.execute(
                            "SELECT symbol, date_ist FROM signals"
                        ).fetchall():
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

    def evaluate_and_register(self, signal: StrategySignal) -> TradePlan | None:
        """Build a TradePlan from a StrategySignal, returning None if duplicate for the day."""
        sym = signal.symbol.strip().upper().removesuffix("-EQ")
        date_ist = self._normalize_date(signal.timestamp)

        with self._lock:
            day_set = self._alerted_by_date.setdefault(date_ist, set())
            if sym in day_set:
                logger.info("Duplicate alert blocked for %s on %s.", sym, date_ist)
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

            day_set.add(sym)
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
        )
