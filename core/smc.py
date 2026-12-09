"""Smart Money Concepts (SMC) structural analysis primitives for NSE 5m intraday data.

Provides strictly causal (zero lookahead) detectors aligned with institutional price action:
  - Swing Market Structure (HH / HL / LL / LH, BoS, CHoCH, Premium/Discount 50% equilibrium)
  - Liquidity Pool Sweep detection (PDH/PDL, ORH/ORL, equal/swing BSL & SSL wick traps)
  - 3-Candle Fair Value Gaps (Bullish & Bearish FVG / Inverted FVG)
  - Unmitigated Order Blocks (last opposing candle preceding displacement structure shift)

Read-only analytical toolkit; never places orders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FairValueGap:
    """3-candle institutional price imbalance zone."""

    direction: str  # "BUY" (Bullish FVG) | "SELL" (Bearish FVG)
    bar_idx: int
    zone_low: float
    zone_high: float

    @property
    def midpoint(self) -> float:
        return round((self.zone_low + self.zone_high) / 2.0, 2)


@dataclass(frozen=True)
class OrderBlock:
    """Last opposing candle before impulsive BoS / CHoCH displacement."""

    direction: str  # "BUY" (Bullish Demand OB) | "SELL" (Bearish Supply OB)
    bar_idx: int
    zone_low: float
    zone_high: float


@dataclass(frozen=True)
class BreakerBlock:
    """Failed Order Block whose polarity flipped after impulsive displacement break."""

    direction: str  # "BUY" (flipped Bullish support) | "SELL" (flipped Bearish resistance)
    ob_idx: int
    break_idx: int
    zone_low: float
    zone_high: float


def detect_fvgs(df: pd.DataFrame, start_idx: int = 2, end_idx: int | None = None) -> list[FairValueGap]:
    """Identify strict 3-candle Fair Value Gaps across [start_idx .. end_idx]."""
    if len(df) < 3:
        return []
    hi_end = len(df) - 1 if end_idx is None else min(end_idx, len(df) - 1)
    lo_start = max(2, start_idx)
    if lo_start > hi_end:
        return []

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    gaps: list[FairValueGap] = []
    for c in range(lo_start, hi_end + 1):
        if lows[c] > highs[c - 2]:
            gaps.append(
                FairValueGap(
                    direction="BUY",
                    bar_idx=c,
                    zone_low=float(highs[c - 2]),
                    zone_high=float(lows[c]),
                )
            )
        elif highs[c] < lows[c - 2]:
            gaps.append(
                FairValueGap(
                    direction="SELL",
                    bar_idx=c,
                    zone_low=float(highs[c]),
                    zone_high=float(lows[c - 2]),
                )
            )
    return gaps


def detect_order_blocks(df: pd.DataFrame, start_idx: int = 0, end_idx: int | None = None) -> list[OrderBlock]:
    """Identify candidate opposing Order Block candles before displacement moves."""
    if len(df) < 2:
        return []
    hi_end = len(df) - 2 if end_idx is None else min(end_idx, len(df) - 2)
    lo_start = max(0, start_idx)
    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    blocks: list[OrderBlock] = []
    for i in range(lo_start, hi_end + 1):
        if closes[i] < opens[i] and closes[i + 1] > highs[i]:
            blocks.append(
                OrderBlock(direction="BUY", bar_idx=i, zone_low=float(lows[i]), zone_high=float(highs[i]))
            )
        elif closes[i] > opens[i] and closes[i + 1] < lows[i]:
            blocks.append(
                OrderBlock(direction="SELL", bar_idx=i, zone_low=float(lows[i]), zone_high=float(highs[i]))
            )
    return blocks


def compute_premium_discount_zone(swing_low: float, swing_high: float, price: float) -> str:
    """Classify price within a structural range as DISCOUNT (<50%), PREMIUM (>50%), or EQUILIBRIUM."""
    if swing_high <= swing_low:
        return "EQUILIBRIUM"
    eq = (swing_low + swing_high) / 2.0
    if price < eq:
        return "DISCOUNT"
    if price > eq:
        return "PREMIUM"
    return "EQUILIBRIUM"


def detect_market_structure_events(df: pd.DataFrame, swing_window: int = 4) -> list[dict[str, Any]]:
    """Detect causal BoS & CHoCH structure breaks across completed bars."""
    if len(df) < swing_window * 2 + 2:
        return []
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()

    events: list[dict[str, Any]] = []
    trend = 0  # +1 bullish, -1 bearish
    last_swing_high = float(np.max(highs[:swing_window]))
    last_swing_low = float(np.min(lows[:swing_window]))

    for i in range(swing_window * 2, len(df)):
        pivot = i - swing_window
        left_h = highs[pivot - swing_window : pivot]
        right_h = highs[pivot + 1 : i + 1]
        if len(left_h) > 0 and len(right_h) > 0 and highs[pivot] >= float(np.max(left_h)) and highs[pivot] > float(np.max(right_h)):
            last_swing_high = float(highs[pivot])

        left_l = lows[pivot - swing_window : pivot]
        right_l = lows[pivot + 1 : i + 1]
        if len(left_l) > 0 and len(right_l) > 0 and lows[pivot] <= float(np.min(left_l)) and lows[pivot] < float(np.min(right_l)):
            last_swing_low = float(lows[pivot])

        if closes[i] > last_swing_high:
            ev_type = "CHoCH" if trend == -1 else "BoS"
            trend = 1
            events.append({"bar_idx": i, "direction": "BUY", "event": ev_type, "level": last_swing_high})
            last_swing_high = float(highs[i])
        elif closes[i] < last_swing_low:
            ev_type = "CHoCH" if trend == 1 else "BoS"
            trend = -1
            events.append({"bar_idx": i, "direction": "SELL", "event": ev_type, "level": last_swing_low})
            last_swing_low = float(lows[i])

    return events


_TF_ALIASES: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "15min": "15min",
    "30m": "30min",
    "30min": "30min",
    "1h": "60min",
    "60m": "60min",
    "60min": "60min",
}


def normalize_timeframe_label(raw: str) -> str:
    """Normalize timeframe tokens like '15m', '1H', '5 min' into '1m'|'5m'|'15m'|'30m'|'1h'."""
    low = (raw or "").strip().lower().replace(" ", "")
    if "15m" in low:
        return "15m"
    if "30m" in low:
        return "30m"
    if "1h" in low or "60m" in low:
        return "1h"
    if "1m" in low and "15m" not in low:
        return "1m"
    return "5m"


def resample_ohlcv(df: pd.DataFrame, timeframe: str = "15m") -> pd.DataFrame:
    """Resample 1m/5m NSE bars into clean higher-timeframe bars anchored at 09:15 IST."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    norm = normalize_timeframe_label(timeframe)
    freq = _TF_ALIASES.get(norm, "5min")
    if freq == "5min" and len(df) >= 2:
        deltas = df.index.to_series().diff().dropna().dt.total_seconds()
        if not deltas.empty and float(deltas.median()) >= 280.0:
            return df.copy()
    agg = df.resample(freq, origin="start_day", offset="15min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return agg.dropna(subset=["open", "high", "low", "close"])


def is_timeframe_bar_close(bar_ts: Any, timeframe: str, source_timeframe: str = "5m") -> bool:
    """Return True when a closed `source_timeframe` bar closes the target `timeframe` period."""
    norm_t = normalize_timeframe_label(timeframe)
    norm_s = normalize_timeframe_label(source_timeframe)
    if norm_t == norm_s or norm_t in ("1m", "5m"):
        return True
    minute = int(bar_ts.minute)
    if norm_t == "15m":
        return minute % 15 == 10
    if norm_t == "30m":
        return minute % 30 == 10
    if norm_t == "1h":
        return minute == 10
    return True


def compute_mtf_bias(df_5m: pd.DataFrame, as_of_idx: int | None = None) -> dict[str, str]:
    """Compute causal Higher-Timeframe (1H & 15m) directional bias from market structure & EMA."""
    sub = df_5m if as_of_idx is None else df_5m.iloc[max(0, as_of_idx - 250) : as_of_idx + 1]
    if len(sub) < 12:
        return {"1h": "NEUTRAL", "15m": "NEUTRAL", "label": "1H:NEUTRAL 15m:NEUTRAL"}

    biases: dict[str, str] = {}
    for label, freq in (("1h", "1h"), ("15m", "15m")):
        htf = resample_ohlcv(sub, freq)
        # Drop potentially in-progress final HTF bar vs closed 5m slice only if <=1 bar completed
        if len(htf) >= 2:
            closed = htf.iloc[:-1] if label == "1h" and len(htf) >= 3 else htf
        else:
            closed = htf
        if closed.empty:
            biases[label] = "NEUTRAL"
            continue
        events = detect_market_structure_events(closed, swing_window=2)
        if events:
            biases[label] = "BULL" if events[-1]["direction"] == "BUY" else "BEAR"
        elif len(closed) >= 3:
            ema = float(closed["close"].ewm(span=min(10, len(closed)), adjust=False).mean().iloc[-1])
            last_c = float(closed.iloc[-1]["close"])
            biases[label] = "BULL" if last_c > ema else ("BEAR" if last_c < ema else "NEUTRAL")
        else:
            biases[label] = "NEUTRAL"
    biases["label"] = f"1H:{biases['1h']} 15m:{biases['15m']}"
    return biases


def summarize_smc_context(df: pd.DataFrame, start_idx: int, end_idx: int, direction: str) -> str:
    """Format FVG / Order Block / Breaker Block / Displacement / MTF bias for a Sweep -> MSS leg."""
    tags: list[str] = ["SMC Sweep->MSS"]
    fvgs = [g for g in detect_fvgs(df, max(2, start_idx), end_idx) if g.direction == direction]
    if fvgs:
        latest = fvgs[-1]
        tags.append(f"FVG {latest.zone_low:.1f}-{latest.zone_high:.1f}")
    else:
        obs = [b for b in detect_order_blocks(df, max(0, start_idx - 1), end_idx - 1) if b.direction == direction]
        if obs:
            latest_ob = obs[-1]
            tags.append(f"OB {latest_ob.zone_low:.1f}-{latest_ob.zone_high:.1f}")
    if is_displacement_bar(df, end_idx):
        tags.append("Disp")
    mtf = compute_mtf_bias(df, as_of_idx=end_idx)
    tags.append(f"MTF {mtf['label']}")
    return " | ".join(tags)


def is_displacement_bar(
    df: pd.DataFrame,
    idx_pos: int,
    min_body_ratio: float = 0.55,
    min_atr_mult: float = 1.0,
    atr_series: pd.Series | None = None,
) -> bool:
    """Return True when bar `idx_pos` shows institutional Displacement (large body + ATR expansion)."""
    if idx_pos < 0 or idx_pos >= len(df):
        return False
    row = df.iloc[idx_pos]
    rng = float(row["high"]) - float(row["low"])
    if rng <= 0:
        return False
    body = abs(float(row["close"]) - float(row["open"]))
    if (body / rng) < min_body_ratio:
        return False
    if atr_series is not None:
        atr_val = float(atr_series.iloc[idx_pos])
    else:
        tr = np.maximum(
            df["high"] - df["low"],
            np.maximum((df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()),
        )
        atr_val = float(tr.iloc[max(0, idx_pos - 13) : idx_pos + 1].mean())
    return not np.isnan(atr_val) and atr_val > 0 and rng >= min_atr_mult * atr_val


def detect_breaker_blocks(
    df: pd.DataFrame,
    start_idx: int = 2,
    end_idx: int | None = None,
    max_age_bars: int = 5,
) -> list[BreakerBlock]:
    """Identify failed Order Blocks broken decisively by displacement (polarity-flip zones)."""
    if len(df) < 4:
        return []
    hi_end = len(df) - 1 if end_idx is None else min(end_idx, len(df) - 1)
    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()

    breakers: list[BreakerBlock] = []
    for i in range(max(2, start_idx), hi_end + 1):
        if not is_displacement_bar(df, i):
            continue
        for b in range(i - 2, max(-1, i - max_age_bars - 1), -1):
            # Failed up-candle (bearish OB) sliced above -> Bullish Breaker Block
            if closes[b] > opens[b] and closes[i] > highs[b] and closes[i - 1] <= highs[b]:
                breakers.append(
                    BreakerBlock(
                        direction="BUY",
                        ob_idx=b,
                        break_idx=i,
                        zone_low=float(lows[b]),
                        zone_high=float(highs[b]),
                    )
                )
                break
            # Failed down-candle (bullish OB) sliced below -> Bearish Breaker Block
            if closes[b] < opens[b] and closes[i] < lows[b] and closes[i - 1] >= lows[b]:
                breakers.append(
                    BreakerBlock(
                        direction="SELL",
                        ob_idx=b,
                        break_idx=i,
                        zone_low=float(lows[b]),
                        zone_high=float(highs[b]),
                    )
                )
                break
    return breakers


def compute_ote_zone(swing_low: float, swing_high: float, direction: str) -> dict[str, float]:
    """Compute ICT Optimal Trade Entry Fib zone (0.618, 0.705 sweet spot, 0.786)."""
    span = swing_high - swing_low
    if span <= 0:
        mid = round((swing_low + swing_high) / 2.0, 2)
        return {"fib_618": mid, "fib_705": mid, "fib_786": mid}
    if direction == "BUY":
        return {
            "fib_618": round(swing_high - 0.618 * span, 2),
            "fib_705": round(swing_high - 0.705 * span, 2),
            "fib_786": round(swing_high - 0.786 * span, 2),
        }
    return {
        "fib_618": round(swing_low + 0.618 * span, 2),
        "fib_705": round(swing_low + 0.705 * span, 2),
        "fib_786": round(swing_low + 0.786 * span, 2),
    }


def detect_equal_levels(
    df: pd.DataFrame,
    lookback: int = 20,
    tolerance_pct: float = 0.0015,
) -> dict[str, list[float]]:
    """Detect clustered Equal Highs (EQH -> BSL) and Equal Lows (EQL -> SSL) liquidity pools."""
    if len(df) < 4:
        return {"EQH": [], "EQL": []}
    sub = df.iloc[-lookback:]
    highs = sub["high"].to_numpy()
    lows = sub["low"].to_numpy()
    eqh: list[float] = []
    eql: list[float] = []
    for i in range(1, len(sub) - 1):
        if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]:
            for j in range(i + 2, len(sub) - 1):
                if highs[j] >= highs[j - 1] and highs[j] >= highs[j + 1]:
                    if highs[i] > 0 and abs(highs[i] - highs[j]) / highs[i] <= tolerance_pct:
                        eqh.append(round((float(highs[i]) + float(highs[j])) / 2.0, 2))
        if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
            for j in range(i + 2, len(sub) - 1):
                if lows[j] <= lows[j - 1] and lows[j] <= lows[j + 1]:
                    if lows[i] > 0 and abs(lows[i] - lows[j]) / lows[i] <= tolerance_pct:
                        eql.append(round((float(lows[i]) + float(lows[j])) / 2.0, 2))
    return {"EQH": eqh, "EQL": eql}


def compute_cdh_cdl_levels(work: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Compute causal Current Day High (CDH) and Current Day Low (CDL) up to prior bar."""
    if work.empty:
        empty = pd.Series(dtype=float)
        return empty, empty
    dates = work.index.date
    cdh = work.groupby(dates)["high"].transform(lambda s: s.shift(1).cummax())
    cdl = work.groupby(dates)["low"].transform(lambda s: s.shift(1).cummin())
    return cdh, cdl


def detect_smt_divergence(
    df_primary: pd.DataFrame,
    df_benchmark: pd.DataFrame,
    lookback: int = 12,
) -> str:
    """Compare correlated instruments for ICT SMT Divergence ('BULLISH_SMT' | 'BEARISH_SMT' | 'NONE')."""
    if len(df_primary) < lookback or len(df_benchmark) < lookback:
        return "NONE"
    half = max(3, lookback // 2)
    p1 = df_primary.iloc[-lookback:-half]
    p2 = df_primary.iloc[-half:]
    b1 = df_benchmark.iloc[-lookback:-half]
    b2 = df_benchmark.iloc[-half:]

    p_ll = float(p2["low"].min()) < float(p1["low"].min())
    b_hl = float(b2["low"].min()) > float(b1["low"].min())
    if p_ll and b_hl:
        return "BULLISH_SMT"

    p_hh = float(p2["high"].max()) > float(p1["high"].max())
    b_lh = float(b2["high"].max()) < float(b1["high"].max())
    if p_hh and b_lh:
        return "BEARISH_SMT"

    return "NONE"
