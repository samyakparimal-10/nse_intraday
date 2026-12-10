"""10-year daily historical context loader, Shoonya EOD sync, and intraday alignment filter.

Reads multi-year daily OHLCV CSVs (from `data/historical/`, `knowledge_base/historical/`,
and dataset mappings declared in `knowledge_base.md`) and enriches/merges them with
live Shoonya `get_daily_price_series` data when connected.

Read-only market analysis only; never places or modifies orders.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")

DEFAULT_DAILY_DIR = Path("data/historical")
DEFAULT_KB_DAILY_DIR = Path("knowledge_base/historical")
DEFAULT_KB_MD_PATH = Path("knowledge_base.md")

DAILY_SYMBOL_ALIASES: dict[str, str] = {
    "TATAMOTORS": "TMPV",
    "TATAMOTOR": "TMPV",
    "TMPV": "TATAMOTORS",
}

_KB_DATASET_RE = re.compile(
    r"^\s*[-*]\s*(?P<syms>(?:`[^`]+`\s*(?:/|,|\|)?\s*)+)->\s*`(?P<path>[^`]+\.csv)`",
    re.MULTILINE,
)


@dataclass(frozen=True)
class DailyContext:
    """Multi-year daily technical & S/R snapshot for an NSE stock."""

    symbol: str
    bars_count: int
    start_date: str
    end_date: str
    last_close: float
    ema_20: float
    ema_50: float
    ema_200: float
    atr_14: float
    high_52w: float
    low_52w: float
    high_all: float
    low_all: float
    nearest_support: float | None
    nearest_resistance: float | None
    trend_regime: str  # "UPTREND", "DOWNTREND", "SIDEWAYS"

    def format_tag(self, entry_price: float | None = None) -> str:
        """Compact summary tag for Telegram cards and strategy logs."""
        parts = [f"{self.trend_regime} ({self.bars_count}d)"]
        parts.append(f"EMA200 {self.ema_200:.1f}")
        parts.append(f"52W {self.low_52w:.1f}-{self.high_52w:.1f}")
        if self.nearest_support is not None and self.nearest_resistance is not None and entry_price:
            parts.append(f"S/R {self.nearest_support:.1f}/{self.nearest_resistance:.1f}")
        return f"[10Y Daily: {' | '.join(parts)}]"

    def evaluate_signal_alignment(
        self,
        direction: str,
        entry_price: float,
        stop_loss: float,
    ) -> tuple[bool, str, str]:
        """Validate intraday signal against daily macro trend and major S/R levels."""
        dir_norm = direction.strip().upper()
        tag = self.format_tag(entry_price)
        risk = abs(float(entry_price) - float(stop_loss))
        min_room = max(0.35 * self.atr_14, 0.8 * risk) if self.atr_14 > 0 else 0.8 * risk

        if dir_norm == "BUY":
            if self.trend_regime == "DOWNTREND" and self.last_close < self.ema_20:
                return (
                    False,
                    f"10Y Daily filter blocked BUY: macro DOWNTREND "
                    f"(Close ₹{self.last_close:.2f} < EMA50 ₹{self.ema_50:.2f} < EMA200 ₹{self.ema_200:.2f}).",
                    tag,
                )
            if self.nearest_resistance is not None and entry_price > 0:
                room = self.nearest_resistance - entry_price
                if 0 <= room < min_room:
                    return (
                        False,
                        f"10Y Daily filter blocked BUY: major daily resistance at ₹{self.nearest_resistance:.2f} "
                        f"(room ₹{room:.2f} < required ₹{min_room:.2f}).",
                        tag,
                    )
            return True, "Aligned with daily historical trend & S/R.", tag

        if dir_norm == "SELL":
            if self.trend_regime == "UPTREND" and self.last_close > self.ema_20:
                return (
                    False,
                    f"10Y Daily filter blocked SELL: macro UPTREND "
                    f"(Close ₹{self.last_close:.2f} > EMA50 ₹{self.ema_50:.2f} > EMA200 ₹{self.ema_200:.2f}).",
                    tag,
                )
            if self.nearest_support is not None and entry_price > 0:
                room = entry_price - self.nearest_support
                if 0 <= room < min_room:
                    return (
                        False,
                        f"10Y Daily filter blocked SELL: major daily support at ₹{self.nearest_support:.2f} "
                        f"(room ₹{room:.2f} < required ₹{min_room:.2f}).",
                        tag,
                    )
            return True, "Aligned with daily historical trend & S/R.", tag

        return True, "No directional daily filter applied.", tag


def parse_kb_daily_datasets(kb_path: str | Path = DEFAULT_KB_MD_PATH) -> dict[str, Path]:
    """Read `SYMBOL -> csv_path` dataset references declared in knowledge_base.md."""
    path = Path(kb_path)
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return {}

    mapping: dict[str, Path] = {}
    for m in _KB_DATASET_RE.finditer(text):
        csv_path = Path(m.group("path").strip())
        for raw_sym in re.findall(r"`([^`]+)`", m.group("syms")):
            sym = raw_sym.strip().upper().removesuffix("-EQ")
            if sym:
                mapping[sym] = csv_path
    return mapping


def _normalize_daily_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]
    if "date" not in work.columns and "timestamp" in work.columns:
        work["date"] = pd.to_datetime(work["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d")

    required = {"date", "open", "high", "low", "close"}
    if not required.issubset(work.columns):
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    if "volume" not in work.columns:
        work["volume"] = 0.0

    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=["date", "open", "high", "low", "close"])
    work = work.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return work


def _candidate_symbols(symbol: str) -> list[str]:
    sym = (symbol or "").strip().upper().removesuffix("-EQ")
    if not sym:
        return []
    candidates = [sym]
    alias = DAILY_SYMBOL_ALIASES.get(sym)
    if alias and alias not in candidates:
        candidates.append(alias)
    return candidates


def load_daily_history(
    symbol: str,
    daily_dir: str | Path = DEFAULT_DAILY_DIR,
    kb_dir: str | Path = DEFAULT_KB_DAILY_DIR,
    kb_path: str | Path = DEFAULT_KB_MD_PATH,
) -> pd.DataFrame:
    """Load and merge daily historical OHLCV for a symbol across KB and local cache."""
    candidates = _candidate_symbols(symbol)
    if not candidates:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    kb_map = parse_kb_daily_datasets(kb_path)
    paths_to_load: list[Path] = []

    # Load KB reference datasets first, then local data/historical (so fresher Shoonya bars win on date conflicts).
    for c_sym in candidates:
        mapped = kb_map.get(c_sym)
        if mapped is not None and mapped.exists():
            paths_to_load.append(mapped)
        kb_file = Path(kb_dir) / f"{c_sym}_1d.csv"
        if kb_file.exists() and kb_file not in paths_to_load:
            paths_to_load.append(kb_file)

    for c_sym in candidates:
        local_file = Path(daily_dir) / f"{c_sym}_1d.csv"
        if local_file.exists() and local_file not in paths_to_load:
            paths_to_load.append(local_file)

    frames: list[pd.DataFrame] = []
    for p in paths_to_load:
        try:
            df = pd.read_csv(p)
            norm = _normalize_daily_df(df)
            if not norm.empty:
                frames.append(norm)
        except Exception as exc:
            logger.warning("Failed reading daily history %s: %s", p, exc)

    if not frames:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    merged = pd.concat(frames, ignore_index=True)
    return _normalize_daily_df(merged)


def parse_shoonya_daily_series(raw_rows: list[Any] | None) -> pd.DataFrame:
    """Convert Shoonya `get_daily_price_series` response rows into a clean daily DataFrame."""
    if not raw_rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    parsed_rows: list[dict[str, Any]] = []
    for item in raw_rows:
        row = item
        if isinstance(row, str):
            try:
                row = json.loads(row)
            except json.JSONDecodeError:
                continue
        if not isinstance(row, dict):
            continue

        dt_str: str | None = None
        raw_time = str(row.get("time") or "").strip()
        if raw_time:
            for fmt in ("%d-%b-%Y", "%d-%m-%Y %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y"):
                try:
                    dt_str = datetime.strptime(raw_time, fmt).strftime("%Y-%m-%d")
                    break
                except ValueError:
                    continue
            if dt_str is None:
                ts = pd.to_datetime(raw_time, errors="coerce")
                if pd.notna(ts):
                    dt_str = ts.strftime("%Y-%m-%d")
        if dt_str is None and row.get("ssboe") is not None:
            try:
                dt_str = datetime.fromtimestamp(int(float(row["ssboe"])), tz=IST).strftime("%Y-%m-%d")
            except (TypeError, ValueError):
                dt_str = None

        if dt_str is None:
            continue

        try:
            parsed_rows.append(
                {
                    "date": dt_str,
                    "open": float(row.get("into") or row.get("open")),
                    "high": float(row.get("inth") or row.get("high")),
                    "low": float(row.get("intl") or row.get("low")),
                    "close": float(row.get("intc") or row.get("close")),
                    "volume": float(row.get("intv") or row.get("v") or row.get("volume") or 0.0),
                }
            )
        except (TypeError, ValueError):
            continue

    return _normalize_daily_df(pd.DataFrame(parsed_rows))


def sync_daily_history_from_shoonya(
    api: Any,
    instruments: dict[str, dict[str, str]],
    cache_dir: str | Path = DEFAULT_DAILY_DIR,
    kb_dir: str | Path = DEFAULT_KB_DAILY_DIR,
    kb_path: str | Path = DEFAULT_KB_MD_PATH,
    lookback_days: int = 3650,
    now_ist: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    """Fetch daily history from Shoonya and merge with cached 10Y CSVs."""
    if api is None or not hasattr(api, "get_daily_price_series"):
        return {}

    end_dt = now_ist.astimezone(IST) if (now_ist and now_ist.tzinfo) else datetime.now(IST)
    start_dt = end_dt - timedelta(days=lookback_days)
    start_epoch = int(start_dt.timestamp())
    end_epoch = int(end_dt.timestamp())

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    synced: dict[str, pd.DataFrame] = {}

    for meta in instruments.values():
        sym = str(meta.get("symbol", "")).strip().upper().removesuffix("-EQ")
        tsym = str(meta.get("tsym") or f"{sym}-EQ").strip()
        if not sym:
            continue

        existing_df = load_daily_history(sym, daily_dir=out_dir, kb_dir=kb_dir, kb_path=kb_path)
        try:
            raw_rows = api.get_daily_price_series(
                exchange="NSE",
                tradingsymbol=tsym,
                startdate=start_epoch,
                enddate=end_epoch,
            )
            shoonya_df = parse_shoonya_daily_series(raw_rows)
        except Exception as exc:
            logger.warning("Shoonya daily history fetch failed for %s: %s", sym, exc)
            shoonya_df = pd.DataFrame()

        frames = [f for f in (existing_df, shoonya_df) if not f.empty]
        if not frames:
            continue

        merged = _normalize_daily_df(pd.concat(frames, ignore_index=True))
        if not shoonya_df.empty or not (out_dir / f"{sym}_1d.csv").exists():
            merged.to_csv(out_dir / f"{sym}_1d.csv", index=False)
            logger.info(
                "Synced daily history for %s: %d total daily bars (%s -> %s, +%d from Shoonya).",
                sym,
                len(merged),
                merged["date"].iloc[0],
                merged["date"].iloc[-1],
                len(shoonya_df),
            )
        synced[sym] = merged

    return synced


def _find_major_sr_levels(df: pd.DataFrame, ref_price: float, window: int = 10) -> tuple[float | None, float | None]:
    """Identify nearest multi-year/swing daily support below and resistance above `ref_price`."""
    recent = df.tail(500).reset_index(drop=True)
    highs = recent["high"].to_numpy(dtype=float)
    lows = recent["low"].to_numpy(dtype=float)

    resistances: list[float] = [float(df["high"].tail(252).max()), float(df["high"].max())]
    supports: list[float] = [float(df["low"].tail(252).min()), float(df["low"].min())]

    n = len(recent)
    if n >= 2 * window + 1:
        for i in range(window, n - window):
            if highs[i] >= float(np.max(highs[i - window : i + window + 1])):
                resistances.append(float(highs[i]))
            if lows[i] <= float(np.min(lows[i - window : i + window + 1])):
                supports.append(float(lows[i]))

    above = [r for r in resistances if r > ref_price]
    below = [s for s in supports if s < ref_price]
    nearest_res = round(min(above), 2) if above else None
    nearest_sup = round(max(below), 2) if below else None
    return nearest_sup, nearest_res


def compute_daily_context(
    df: pd.DataFrame,
    current_price: float | None = None,
    symbol: str = "",
) -> DailyContext | None:
    """Compute EMAs, ATR(14), 52W/10Y range, and major S/R zones from daily OHLCV."""
    work = _normalize_daily_df(df)
    if len(work) < 20:
        return None

    closes = work["close"]
    ema_20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
    ema_50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
    ema_200 = float(closes.ewm(span=200, adjust=False).mean().iloc[-1])

    prev_close = closes.shift(1)
    tr = pd.concat(
        [
            work["high"] - work["low"],
            (work["high"] - prev_close).abs(),
            (work["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = float(tr.rolling(14, min_periods=5).mean().iloc[-1])
    if np.isnan(atr_14):
        atr_14 = float((work["high"] - work["low"]).mean())

    last_close = float(closes.iloc[-1])
    ref_px = float(current_price) if (current_price is not None and current_price > 0) else last_close

    recent_52w = work.tail(252)
    high_52w = float(recent_52w["high"].max())
    low_52w = float(recent_52w["low"].min())
    high_all = float(work["high"].max())
    low_all = float(work["low"].min())

    nearest_sup, nearest_res = _find_major_sr_levels(work, ref_px)

    if last_close > ema_50 > ema_200:
        trend_regime = "UPTREND"
    elif last_close < ema_50 < ema_200:
        trend_regime = "DOWNTREND"
    else:
        trend_regime = "SIDEWAYS"

    return DailyContext(
        symbol=symbol.strip().upper().removesuffix("-EQ"),
        bars_count=len(work),
        start_date=str(work["date"].iloc[0]),
        end_date=str(work["date"].iloc[-1]),
        last_close=round(last_close, 2),
        ema_20=round(ema_20, 2),
        ema_50=round(ema_50, 2),
        ema_200=round(ema_200, 2),
        atr_14=round(atr_14, 2),
        high_52w=round(high_52w, 2),
        low_52w=round(low_52w, 2),
        high_all=round(high_all, 2),
        low_all=round(low_all, 2),
        nearest_support=nearest_sup,
        nearest_resistance=nearest_res,
        trend_regime=trend_regime,
    )
