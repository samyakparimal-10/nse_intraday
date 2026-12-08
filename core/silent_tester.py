"""Silent non-blocking strategy tester for knowledge_base.md.

Reads candidate strategies with `Status: TESTING` from `knowledge_base.md`,
silently backtests each across a 30–50 stock liquid NSE universe (Nifty 50 list)
using 5-minute Shoonya historical candles cached offline in `data/historical/`
with a 0.08% cost/slippage deduction per trade, and assigns a fair 3-tier status:

  - VERIFIED:     Trades >= 30, Profit Factor >= 1.25, and Win Rate >= 40.0%
  - NEEDS_TUNING: Profit Factor in [1.05, 1.25), Trades < 30, or WR < 40% with PF >= 1.05
  - REJECTED:     Only when Trades >= 30 AND Profit Factor < 1.05 (appends to rejected_log.csv)

Never sends Telegram alerts and never blocks live signal generation.
Read-only historical analytics only; never places orders.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import threading
import time as time_mod
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

# Support direct execution (`python core/silent_tester.py`) from any working dir.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from config.settings import IST, SIGNAL_CUTOFF_TIME
from core.backtester import (
    DEFAULT_SLIPPAGE_TAX_PCT,
    REJECTED_CSV_HEADER,
    BacktestReport,
    SimulatedTrade,
    _append_rejected_log,
    _compute_rsi,
    _compute_supertrend_dir,
    backtest_symbol,
)
from core.risk_manager import round_to_tick
from core.shoonya_auth import ShoonyaAuthManager, ShoonyaConfig, resolve_nse_equity_tokens
from core.shoonya_feed import parse_shoonya_tpseries
from core.strategy import compute_atr, normalize_candles_df

logger = logging.getLogger(__name__)

DEFAULT_KB_MD_PATH = Path("knowledge_base.md")
DEFAULT_WATCHLIST_PATH = Path("data/watchlist_today.json")
DEFAULT_REJECTED_LOG_PATH = Path("rejected_log.csv")
DEFAULT_HISTORICAL_DIR = Path("data/historical")

# Fair 3-tier promotion gate thresholds across the Nifty 50 liquid NSE universe
SILENT_MIN_PROFIT_FACTOR = 1.25
SILENT_TUNING_MIN_PROFIT_FACTOR = 1.05
SILENT_MIN_WIN_RATE_PCT = 40.0
SILENT_MIN_TRADES = 30

NIFTY_50_SYMBOLS: tuple[str, ...] = (
    "ADANIENT",
    "ADANIPORTS",
    "APOLLOHOSP",
    "ASIANPAINT",
    "AXISBANK",
    "BAJAJ-AUTO",
    "BAJFINANCE",
    "BAJAJFINSV",
    "BEL",
    "BHARTIARTL",
    "BPCL",
    "BRITANNIA",
    "CIPLA",
    "COALINDIA",
    "DRREDDY",
    "EICHERMOT",
    "GRASIM",
    "HCLTECH",
    "HDFCBANK",
    "HDFCLIFE",
    "HEROMOTOCO",
    "HINDALCO",
    "HINDUNILVR",
    "ICICIBANK",
    "INDUSINDBK",
    "INFY",
    "ITC",
    "JIOFIN",
    "JSWSTEEL",
    "KOTAKBANK",
    "LT",
    "M&M",
    "MARUTI",
    "NESTLEIND",
    "NTPC",
    "ONGC",
    "POWERGRID",
    "RELIANCE",
    "SBILIFE",
    "SBIN",
    "SHRIRAMFIN",
    "SUNPHARMA",
    "TATACONSUM",
    "TATAMOTORS",
    "TATASTEEL",
    "TCS",
    "TECHM",
    "TITAN",
    "TRENT",
    "ULTRACEMCO",
)

_INDEX_SYMBOLS = frozenset({"NIFTY", "NIFTY50", "BANKNIFTY", "FINNIFTY", "SENSEX", "INDIAVIX"})

_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_STATUS_LINE_RE = re.compile(
    r"^(?P<prefix>\s*(?:-\s*)?\*\*Status:\*\*\s*)(?P<quote>`?)(?P<status>[A-Za-z_]+)(?P=quote)(?P<suffix>\s*)$",
    re.MULTILINE | re.IGNORECASE,
)
_PLAIN_STATUS_RE = re.compile(
    r"^(?P<prefix>\s*(?:-\s*)?Status:\s*)(?P<quote>`?)(?P<status>[A-Za-z_]+)(?P=quote)(?P<suffix>\s*)$",
    re.MULTILINE | re.IGNORECASE,
)
_RESULT_HEADER_RE = re.compile(
    r"^(?P<prefix>\s*-\s*\*\*Backtest Result[^:\n]*:\*\*)(?P<inline>.*)$",
    re.MULTILINE | re.IGNORECASE,
)
_TRADES_SUBLINE_RE = re.compile(
    r"^(?P<indent>\s*-\s*)Trades:\s*.*$",
    re.MULTILINE | re.IGNORECASE,
)
_JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_TIME_WINDOW_RE = re.compile(
    r"(\d{1,2}:\d{2}\s*(?:AM|PM)?)\s*[–\-to]+\s*(\d{1,2}:\d{2}\s*(?:AM|PM)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class KBStrategy:
    """Parsed strategy definition from knowledge_base.md."""

    strategy_id: str
    name: str
    status: str
    source: str
    direction: str
    start_time_ist: time
    end_time_ist: time
    rule_kind: str  # "double_inverted_hammer" | "json_dsl" | "unsupported"
    dsl_dict: dict[str, Any] | None
    raw_section: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SilentTestResult:
    """Outcome from running silent backtest on one TESTING strategy."""

    strategy_id: str
    strategy_name: str
    symbols: list[str]
    total_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    profit_factor: float
    net_pnl_pct: float
    max_drawdown_pct: float
    passed: bool
    new_status: str
    rejection_reasons: list[str]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:64] or "kb_strategy"


def _parse_clock_time(raw: str, default: time) -> time:
    txt = raw.strip().upper()
    m = re.match(r"^(\d{1,2}):(\d{2})(?:\s*(AM|PM))?$", txt)
    if not m:
        return default
    hr = int(m.group(1))
    mn = int(m.group(2))
    ampm = m.group(3)
    if ampm == "PM" and hr < 12:
        hr += 12
    elif ampm == "AM" and hr == 12:
        hr = 0
    try:
        return time(hr, mn)
    except ValueError:
        return default


def _extract_field_value(section: str, field_name: str) -> str:
    pat = re.compile(
        rf"^\s*-\s*\*\*{re.escape(field_name)}[^:\n]*:\*\*\s*(.+?)\s*$",
        re.MULTILINE | re.IGNORECASE,
    )
    m = pat.search(section)
    if not m:
        return ""
    val = m.group(1).strip()
    return val.strip("`").strip()


def _detect_rule_kind(title: str, section: str) -> tuple[str, dict[str, Any] | None]:
    m_json = _JSON_BLOCK_RE.search(section)
    if m_json:
        try:
            parsed = json.loads(m_json.group(1))
            if isinstance(parsed, dict) and parsed.get("entry_rules"):
                return "json_dsl", parsed
        except json.JSONDecodeError:
            pass

    lower_blob = f"{title}\n{section}".lower()
    if "inverted hammer" in lower_blob or "absorption reversal" in lower_blob:
        return "double_inverted_hammer", None
    if "fixed range volume profile" in lower_blob or "frvp" in lower_blob or ("vah" in lower_blob and "val" in lower_blob):
        return "frvp_fakeout", None
    if "break of structure" in lower_blob or ("bos" in lower_blob and ("0.70" in lower_blob or "0.79" in lower_blob or "ote" in lower_blob)):
        return "bos_ote_retracement", None
    if "byr momentum" in lower_blob or ("supertrend" in lower_blob and "rsi" in lower_blob and "9:20" in lower_blob):
        return "byr_momentum_breakout", None
    if "first 1h candle" in lower_blob or "wick-zone rejection" in lower_blob or ("upper_box" in lower_blob and "lower_box" in lower_blob):
        return "first_1h_wick_rejection", None

    return "unsupported", None


def _split_markdown_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (preamble, list of (title, full_section_text))."""
    # Find headings only outside fenced code blocks.
    fence_ranges: list[tuple[int, int]] = []
    for fm in re.finditer(r"```.*?```", text, flags=re.DOTALL):
        fence_ranges.append((fm.start(), fm.end()))

    headings: list[tuple[int, int, str]] = []
    for hm in _HEADING_RE.finditer(text):
        pos = hm.start()
        if any(a <= pos < b for a, b in fence_ranges):
            continue
        headings.append((pos, hm.end(), hm.group(1).strip()))

    if not headings:
        return text, []

    preamble = text[: headings[0][0]]
    sections: list[tuple[str, str]] = []
    for idx, (start, _end, title) in enumerate(headings):
        next_start = headings[idx + 1][0] if idx + 1 < len(headings) else len(text)
        sections.append((title, text[start:next_start]))
    return preamble, sections


def _parse_section_to_strategy(title: str, section: str) -> KBStrategy:
    m_status = _STATUS_LINE_RE.search(section) or _PLAIN_STATUS_RE.search(section)
    status = m_status.group("status").strip().upper() if m_status else "TESTING"

    source_raw = _extract_field_value(section, "Source")
    source_clean = source_raw.split("`")[1] if "`" in source_raw else source_raw.split("(")[0].strip()

    rule_kind, dsl_dict = _detect_rule_kind(title, section)

    direction = "BUY"
    if dsl_dict and str(dsl_dict.get("direction", "")).upper() in ("BUY", "SELL", "BOTH"):
        direction = str(dsl_dict["direction"]).upper()
    elif rule_kind in ("frvp_fakeout", "first_1h_wick_rejection"):
        has_long = "entry rules (long)" in section.lower()
        has_short = "entry rules (short)" in section.lower() and "short):** none" not in section.lower()
        if has_long and has_short:
            direction = "BOTH"
        elif has_short and not has_long:
            direction = "SELL"
    elif "short-only" in section.lower() and "long-only" not in section.lower():
        direction = "SELL"

    if rule_kind == "first_1h_wick_rejection":
        start_t = time(10, 15)
    elif rule_kind in ("frvp_fakeout", "bos_ote_retracement"):
        start_t = time(9, 15)
    else:
        start_t = time(9, 30)
    end_t = time(14, 30) if rule_kind == "double_inverted_hammer" else time(15, 0)
    time_line = _extract_field_value(section, "Time / Regime Filters")
    m_tw = _TIME_WINDOW_RE.search(time_line)
    if m_tw:
        start_t = _parse_clock_time(m_tw.group(1), start_t)
        end_t = min(_parse_clock_time(m_tw.group(2), end_t), SIGNAL_CUTOFF_TIME)

    params: dict[str, Any] = {}
    sec_clean = section.lower().replace("`", "")
    if rule_kind == "double_inverted_hammer":
        min_bearish = 1 if "at least 1" in sec_clean else 2
        m_drop = re.search(r"drop\s*>=?\s*(\d+(?:\.\d+)?)\s*\*\s*atr", sec_clean)
        atr_drop_mult = float(m_drop.group(1)) if m_drop else 2.0
        m_lw = re.search(r"lower wick\s*<=?\s*(0\.\d+)", sec_clean)
        lower_wick_max = float(m_lw.group(1)) if m_lw else 0.30
        sl_line = _extract_field_value(section, "Stop-Loss").lower().replace("`", "")
        m_sl_buf = re.search(r"-\s*(\d+(?:\.\d+)?)\s*\*\s*atr", sl_line)
        sl_atr_buf = float(m_sl_buf.group(1)) if m_sl_buf else 0.0
        params = {
            "min_bearish": min_bearish,
            "atr_drop_mult": atr_drop_mult,
            "lower_wick_max": lower_wick_max,
            "min_uw_rng": 0.35 if lower_wick_max > 0.30 else 0.0,
            "sl_atr_buf": sl_atr_buf,
        }
    elif rule_kind == "byr_momentum_breakout":
        m_gap = re.search(r"\+(\d+(?:\.\d+)?)%\s*(?:to|and|-)\s*\+?(\d+(?:\.\d+)?)%", sec_clean)
        gap_min = float(m_gap.group(1)) / 100.0 if m_gap else 0.01
        gap_max = float(m_gap.group(2)) / 100.0 if m_gap else 0.04
        require_close = "close > high[9:20]" in sec_clean or "closes above" in sec_clean
        tgt_line = _extract_field_value(section, "Target / Exit").lower().replace("`", "")
        m_rr = re.search(r"1\s*:\s*(\d+(?:\.\d+)?)\s*risk-to-reward", tgt_line)
        rr_target = float(m_rr.group(1)) if m_rr else 0.0
        params = {
            "gap_min": gap_min,
            "gap_max": gap_max,
            "require_close_break": require_close,
            "rr_target": rr_target,
        }

    return KBStrategy(
        strategy_id=_slugify(title),
        name=title,
        status=status,
        source=source_clean or title,
        direction=direction,
        start_time_ist=start_t,
        end_time_ist=end_t,
        rule_kind=rule_kind,
        dsl_dict=dsl_dict,
        raw_section=section,
        params=params,
    )


def load_kb_strategies(
    kb_path: str | Path = DEFAULT_KB_MD_PATH,
    status_filter: str | None = None,
) -> list[KBStrategy]:
    """Read and parse strategy sections from knowledge_base.md."""
    path = Path(kb_path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    _, sections = _split_markdown_sections(text)
    strategies = [_parse_section_to_strategy(title, sec) for title, sec in sections]
    if status_filter:
        wanted = status_filter.strip().upper()
        strategies = [s for s in strategies if s.status == wanted]
    return strategies


def _update_section_status_and_result(
    section: str,
    new_status: str,
    trades: int,
    win_rate_pct: float,
    profit_factor: float,
    max_dd_pct: float,
) -> str:
    """Update Status and Backtest Result lines inside one markdown section."""
    updated = section
    status_norm = new_status.strip().upper()

    if _STATUS_LINE_RE.search(updated):
        updated = _STATUS_LINE_RE.sub(
            lambda m: f"{m.group('prefix')}`{status_norm}`{m.group('suffix')}",
            updated,
            count=1,
        )
    elif _PLAIN_STATUS_RE.search(updated):
        updated = _PLAIN_STATUS_RE.sub(
            lambda m: f"{m.group('prefix')}`{status_norm}`{m.group('suffix')}",
            updated,
            count=1,
        )
    else:
        lines = updated.splitlines(keepends=True)
        lines.insert(1, f"- **Status:** `{status_norm}`\n")
        updated = "".join(lines)

    metrics_line = (
        f"Trades: {trades} | Win Rate: {win_rate_pct:.1f}% | "
        f"Profit Factor: {profit_factor:.2f} | Max DD: {max_dd_pct:.2f}%"
    )
    if _TRADES_SUBLINE_RE.search(updated):
        updated = _TRADES_SUBLINE_RE.sub(
            lambda m: f"{m.group('indent')}{metrics_line}",
            updated,
            count=1,
        )
    elif _RESULT_HEADER_RE.search(updated):
        updated = _RESULT_HEADER_RE.sub(
            lambda m: f"{m.group('prefix')} {metrics_line}",
            updated,
            count=1,
        )
    else:
        if not updated.endswith("\n"):
            updated += "\n"
        updated += (
            f"- **Backtest Result (NSE 5m, after 0.08% costs):**\n"
            f"  - {metrics_line}\n"
        )

    return updated


def select_backtest_symbols(
    watchlist_path: str | Path = DEFAULT_WATCHLIST_PATH,
    max_symbols: int = 50,
) -> list[str]:
    """Return 30–50 liquid NSE equity symbols (Nifty 50 universe) for backtesting."""
    limit = max(30, min(50, max_symbols)) if max_symbols >= 30 else max_symbols
    picked: list[str] = []
    for sym in NIFTY_50_SYMBOLS:
        norm = sym.strip().upper().removesuffix("-EQ")
        if norm and norm not in _INDEX_SYMBOLS and norm not in picked:
            picked.append(norm)
            if len(picked) >= limit:
                break

    # If caller didn't restrict below 30, ensure watchlist doesn't leave universe short.
    _ = watchlist_path
    return picked[:limit]


def _is_inverted_hammer(
    row: pd.Series,
    upper_wick_ratio: float = 2.0,
    lower_wick_max: float = 0.30,
    min_uw_rng: float = 0.0,
) -> bool:
    """Return True if bar satisfies Double Inverted Hammer absorption geometry."""
    o = float(row["open"])
    h = float(row["high"])
    l = float(row["low"])
    c = float(row["close"])
    rng = h - l
    if rng <= 0:
        return False
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    return (
        upper_wick >= upper_wick_ratio * body
        and lower_wick <= lower_wick_max * rng
        and upper_wick >= min_uw_rng * rng
    )


def evaluate_double_inverted_hammer_at(
    work: pd.DataFrame,
    idx_pos: int,
    atr_series: pd.Series | None = None,
    start_time: time = time(9, 30),
    end_time: time = time(14, 30),
    tick_size: float = 0.05,
    min_bearish: int = 2,
    atr_drop_mult: float = 2.0,
    lower_wick_max: float = 0.30,
    min_uw_rng: float = 0.0,
    sl_atr_buf: float = 0.0,
) -> dict[str, Any] | None:
    """Check Strategy 01 entry trigger on bar `idx_pos` (shared by live & backtest)."""
    if idx_pos < 4 or idx_pos >= len(work):
        return None

    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None

    bar_date = bar_ts.date()
    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    curr_close = float(work.iloc[idx_pos]["close"])

    for offset in (1, 2):
        t2 = idx_pos - offset
        t1 = t2 - 1
        b_end = t1 - 1
        if b_end < 1:
            continue

        # Keep impulse end, twin hammers, and trigger within the same trading session.
        if (
            work.index[b_end].date() != bar_date
            or work.index[t1].date() != bar_date
            or work.index[t2].date() != bar_date
        ):
            continue

        row_t1 = work.iloc[t1]
        row_t2 = work.iloc[t2]
        if not (
            _is_inverted_hammer(row_t1, lower_wick_max=lower_wick_max, min_uw_rng=min_uw_rng)
            and _is_inverted_hammer(row_t2, lower_wick_max=lower_wick_max, min_uw_rng=min_uw_rng)
        ):
            continue
        if float(row_t2["close"]) < float(row_t1["low"]):
            continue

        trigger_high = max(float(row_t1["high"]), float(row_t2["high"]))
        if curr_close <= trigger_high:
            continue

        # On t+2 trigger, avoid re-firing if t+1 already closed above pattern high.
        if offset == 2 and float(work.iloc[t2 + 1]["close"]) > trigger_high:
            continue

        # Prior bearish impulse: >= 2 consecutive red candles ending at b_end, drop >= 2 * ATR(14).
        bearish_count = 0
        b_start = b_end
        cursor = b_end
        while cursor >= 0 and work.index[cursor].date() == bar_date:
            r = work.iloc[cursor]
            if float(r["close"]) < float(r["open"]):
                bearish_count += 1
                b_start = cursor
                cursor -= 1
            else:
                break

        if bearish_count < min_bearish:
            continue

        atr_val = float(atr_vals.iloc[b_end])
        if np.isnan(atr_val) or atr_val <= 0:
            continue

        cum_drop = float(work.iloc[b_start]["open"]) - float(work.iloc[b_end]["close"])
        if cum_drop < atr_drop_mult * atr_val:
            continue

        entry_px = round_to_tick(curr_close, tick_size)
        pattern_low = min(float(row_t1["low"]), float(row_t2["low"]))
        raw_sl = (pattern_low - sl_atr_buf * atr_val) if sl_atr_buf > 0 else (pattern_low * 0.999)
        stop_loss = round_to_tick(raw_sl, tick_size)
        if entry_px <= 0 or stop_loss <= 0 or stop_loss >= entry_px:
            continue

        risk = round(entry_px - stop_loss, 2)
        if risk < tick_size:
            continue
        target_px = round_to_tick(entry_px + 2.0 * risk, tick_size)
        if target_px <= entry_px:
            continue

        latest_atr = float(atr_vals.iloc[idx_pos])
        return {
            "direction": "BUY",
            "entry_price": entry_px,
            "stop_loss": stop_loss,
            "target_price": target_px,
            "atr": atr_val if np.isnan(latest_atr) or latest_atr <= 0 else latest_atr,
            "trigger_high": trigger_high,
        }

    return None


def _compute_frvp_for_session(
    sess_df: pd.DataFrame,
    num_bins: int = 24,
    value_area_pct: float = 0.70,
) -> tuple[float, float] | None:
    """Compute (VAL, VAH) 70% Value Area from a prior session's 5m OHLCV bars."""
    if sess_df.empty:
        return None
    lows = sess_df["low"].to_numpy(dtype=float)
    highs = sess_df["high"].to_numpy(dtype=float)
    vols = sess_df["volume"].to_numpy(dtype=float)
    sess_low = float(np.nanmin(lows))
    sess_high = float(np.nanmax(highs))
    total_vol = float(np.nansum(vols))
    if not np.isfinite(sess_low) or not np.isfinite(sess_high) or sess_high <= sess_low or total_vol <= 0:
        return None

    step = (sess_high - sess_low) / num_bins
    hist = np.zeros(num_bins, dtype=float)
    for lo, hi, vol in zip(lows, highs, vols):
        if vol <= 0 or not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        b_lo = max(0, min(num_bins - 1, int((lo - sess_low) / step)))
        b_hi = max(0, min(num_bins - 1, int((hi - sess_low) / step)))
        hist[b_lo : b_hi + 1] += vol / (b_hi - b_lo + 1)

    poc_idx = int(np.argmax(hist))
    lo_idx = poc_idx
    hi_idx = poc_idx
    acc = float(hist[poc_idx])
    target_vol = total_vol * value_area_pct

    while acc < target_vol and (lo_idx > 0 or hi_idx < num_bins - 1):
        left_vol = float(hist[lo_idx - 1]) if lo_idx > 0 else -1.0
        right_vol = float(hist[hi_idx + 1]) if hi_idx < num_bins - 1 else -1.0
        if right_vol >= left_vol:
            hi_idx += 1
            acc += float(hist[hi_idx])
        else:
            lo_idx -= 1
            acc += float(hist[lo_idx])

    val = sess_low + lo_idx * step
    vah = sess_low + (hi_idx + 1) * step
    if vah <= val:
        return None
    return round(val, 4), round(vah, 4)


def compute_previous_day_frvp_levels(work: pd.DataFrame) -> dict[Any, tuple[float, float]]:
    """Map each trading date in `work` to prior session's (VAL, VAH)."""
    levels: dict[Any, tuple[float, float]] = {}
    dates_ordered = sorted(set(work.index.date))
    prev_date = None
    for d in dates_ordered:
        if prev_date is not None:
            prev_df = work[work.index.date == prev_date]
            frvp = _compute_frvp_for_session(prev_df)
            if frvp is not None:
                levels[d] = frvp
        prev_date = d
    return levels


def evaluate_frvp_fakeout_at(
    work: pd.DataFrame,
    idx_pos: int,
    frvp_by_date: dict[Any, tuple[float, float]],
    atr_series: pd.Series | None = None,
    start_time: time = time(9, 15),
    end_time: time = time(15, 0),
    tick_size: float = 0.05,
    allowed_direction: str = "BOTH",
) -> dict[str, Any] | None:
    """Check Strategy 02 FRVP (VAL/VAH) Fakeout Reversal at bar `idx_pos`."""
    if idx_pos < 1 or idx_pos >= len(work):
        return None

    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None

    bar_date = bar_ts.date()
    frvp = frvp_by_date.get(bar_date)
    if frvp is None:
        return None
    val, vah = frvp

    # Must have at least 1 prior bar in the same trading session (fakeout -> re-entry).
    prev_ts = work.index[idx_pos - 1].to_pydatetime()
    if prev_ts.date() != bar_date:
        return None

    curr = work.iloc[idx_pos]
    prev = work.iloc[idx_pos - 1]
    curr_close = float(curr["close"])
    prev_close = float(prev["close"])
    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    latest_atr = float(atr_vals.iloc[idx_pos])

    # Long Reversal: prior bar(s) traded below VAL, current bar closes back above VAL.
    if allowed_direction in ("BUY", "BOTH") and curr_close > val and prev_close <= val:
        swing_low = float(curr["low"])
        traded_below = False
        k = idx_pos - 1
        while k >= 0 and work.index[k].date() == bar_date:
            r = work.iloc[k]
            r_low = float(r["low"])
            r_close = float(r["close"])
            if r_close <= val or r_low < val:
                if r_low < val:
                    traded_below = True
                swing_low = min(swing_low, r_low)
                k -= 1
            else:
                break

        if traded_below:
            entry_px = round_to_tick(curr_close, tick_size)
            stop_loss = round_to_tick(swing_low - tick_size, tick_size)
            risk = round(entry_px - stop_loss, 2)
            if 0 < stop_loss < entry_px and risk >= tick_size:
                target_px = round_to_tick(entry_px + 2.0 * risk, tick_size)
                return {
                    "direction": "BUY",
                    "entry_price": entry_px,
                    "stop_loss": stop_loss,
                    "target_price": target_px,
                    "atr": latest_atr if np.isfinite(latest_atr) and latest_atr > 0 else risk,
                    "val": val,
                    "vah": vah,
                }

    # Short Reversal: prior bar(s) traded above VAH, current bar closes back below VAH.
    if allowed_direction in ("SELL", "BOTH") and curr_close < vah and prev_close >= vah:
        swing_high = float(curr["high"])
        traded_above = False
        k = idx_pos - 1
        while k >= 0 and work.index[k].date() == bar_date:
            r = work.iloc[k]
            r_high = float(r["high"])
            r_close = float(r["close"])
            if r_close >= vah or r_high > vah:
                if r_high > vah:
                    traded_above = True
                swing_high = max(swing_high, r_high)
                k -= 1
            else:
                break

        if traded_above:
            entry_px = round_to_tick(curr_close, tick_size)
            stop_loss = round_to_tick(swing_high + tick_size, tick_size)
            risk = round(stop_loss - entry_px, 2)
            if stop_loss > entry_px > 0 and risk >= tick_size:
                target_px = round_to_tick(entry_px - 2.0 * risk, tick_size)
                if target_px > 0:
                    return {
                        "direction": "SELL",
                        "entry_price": entry_px,
                        "stop_loss": stop_loss,
                        "target_price": target_px,
                        "atr": latest_atr if np.isfinite(latest_atr) and latest_atr > 0 else risk,
                        "val": val,
                        "vah": vah,
                    }

    return None


def scan_bos_ote_signals(
    work: pd.DataFrame,
    atr_series: pd.Series | None = None,
    pivot_n: int = 3,
    start_time: time = time(9, 15),
    end_time: time = time(15, 0),
    tick_size: float = 0.05,
) -> dict[int, dict[str, Any]]:
    """Causally detect Strategy 03 BoS + Fib 0.70–0.79 OTE Retracement Long entries."""
    n = len(work)
    if n < (2 * pivot_n + 4):
        return {}

    atr_vals = (atr_series if atr_series is not None else compute_atr(work, period=14)).to_numpy(dtype=float)
    opens = work["open"].to_numpy(dtype=float)
    highs = work["high"].to_numpy(dtype=float)
    lows = work["low"].to_numpy(dtype=float)
    closes = work["close"].to_numpy(dtype=float)
    dates = work.index.date
    times = work.index.time

    signals: dict[int, dict[str, Any]] = {}
    curr_date = None
    sess_start = 0
    sh_prev: float | None = None
    sh_prev_idx = -1
    sl_pivot: tuple[int, float] | None = None
    active_bos: dict[str, Any] | None = None

    for i in range(n):
        if dates[i] != curr_date:
            curr_date = dates[i]
            sess_start = i
            sh_prev = None
            sh_prev_idx = -1
            sl_pivot = None
            active_bos = None

        c = i - pivot_n
        if c - pivot_n >= sess_start:
            left_hi = float(highs[c - pivot_n : c].max())
            right_hi = float(highs[c + 1 : c + pivot_n + 1].max())
            if highs[c] >= left_hi and highs[c] > right_hi:
                sh_val = float(highs[c])
                if active_bos is not None and c > active_bos["bos_idx"] and sh_val > active_bos["sh_prev"]:
                    new_sh = max(active_bos["sh_new"] or 0.0, sh_val)
                    imp_range = new_sh - active_bos["sl"]
                    if imp_range > 0:
                        active_bos["sh_new"] = new_sh
                        active_bos["zone_top"] = new_sh - 0.70 * imp_range
                        active_bos["zone_bottom"] = new_sh - 0.79 * imp_range
                sh_prev = sh_val
                sh_prev_idx = c

            left_lo = float(lows[c - pivot_n : c].min())
            right_lo = float(lows[c + 1 : c + pivot_n + 1].min())
            if lows[c] <= left_lo and lows[c] < right_lo:
                sl_pivot = (c, float(lows[c]))

        if sh_prev is not None and closes[i] > sh_prev:
            if active_bos is None or active_bos["sh_prev_idx"] != sh_prev_idx:
                trough_start = max(sess_start, sh_prev_idx)
                sl_val = float(lows[trough_start : i + 1].min())
                if sl_pivot is not None and sl_pivot[0] >= trough_start and sl_pivot[0] < i:
                    sl_val = min(sl_val, sl_pivot[1])
                active_bos = {
                    "sh_prev": sh_prev,
                    "sh_prev_idx": sh_prev_idx,
                    "bos_idx": i,
                    "sl": sl_val,
                    "sh_new": None,
                    "zone_top": None,
                    "zone_bottom": None,
                    "triggered": False,
                }

        if active_bos is not None:
            if lows[i] < active_bos["sl"]:
                active_bos = None
                continue

            z_top = active_bos["zone_top"]
            z_bot = active_bos["zone_bottom"]
            sh_new = active_bos["sh_new"]
            if (
                z_top is not None
                and z_bot is not None
                and sh_new is not None
                and not active_bos["triggered"]
                and start_time <= times[i] < end_time
            ):
                if lows[i] <= z_top and closes[i] >= z_bot and closes[i] > opens[i]:
                    atr_val = float(atr_vals[i])
                    entry_px = round_to_tick(float(closes[i]), tick_size)
                    buf = 0.25 * atr_val if (np.isfinite(atr_val) and atr_val > 0) else 0.0
                    raw_sl = z_bot - buf if buf > 0 else active_bos["sl"]
                    raw_sl = max(active_bos["sl"] - tick_size, min(raw_sl, z_bot - tick_size))
                    stop_loss = round_to_tick(raw_sl, tick_size)
                    risk = round(entry_px - stop_loss, 2)
                    if 0 < stop_loss < entry_px and risk >= tick_size:
                        target_px = round_to_tick(max(sh_new + tick_size, entry_px + 3.0 * risk), tick_size)
                        if target_px > entry_px:
                            signals[i] = {
                                "direction": "BUY",
                                "entry_price": entry_px,
                                "stop_loss": stop_loss,
                                "target_price": target_px,
                                "atr": atr_val if (np.isfinite(atr_val) and atr_val > 0) else risk,
                                "sh_new": sh_new,
                                "zone_bottom": z_bot,
                                "zone_top": z_top,
                            }
                            active_bos["triggered"] = True

    return signals


def evaluate_byr_momentum_at(
    work: pd.DataFrame,
    idx_pos: int,
    st_dir: pd.Series | None = None,
    rsi_series: pd.Series | None = None,
    vol_sma_series: pd.Series | None = None,
    atr_series: pd.Series | None = None,
    start_time: time = time(9, 20),
    end_time: time = time(9, 25),
    tick_size: float = 0.05,
    gap_min: float = 0.01,
    gap_max: float = 0.04,
    require_close_break: bool = False,
    rr_target: float = 0.0,
) -> dict[str, Any] | None:
    """Check Strategy 04 9:20 AM BYR Momentum Breakout on the 09:20–09:25 trigger bar."""
    if idx_pos < 21 or idx_pos >= len(work):
        return None

    curr_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= curr_ts.time() < end_time):
        return None

    curr_date = curr_ts.date()
    open_idx = idx_pos - 1
    prev_day_idx = idx_pos - 2
    if work.index[open_idx].date() != curr_date or work.index[prev_day_idx].date() == curr_date:
        return None

    open_bar = work.iloc[open_idx]
    prev_day_close = float(work.iloc[prev_day_idx]["close"])
    if prev_day_close <= 0:
        return None

    open_px = float(open_bar["open"])
    open_close = float(open_bar["close"])
    open_high = float(open_bar["high"])
    open_low = float(open_bar["low"])
    open_vol = float(open_bar["volume"])

    # Rule 1 & 2: Gap-up filter at 9:20 close + green opening 5m bar.
    gap_pct = (open_close - prev_day_close) / prev_day_close
    if not (gap_min <= gap_pct <= gap_max) or open_close <= open_px:
        return None

    st_vals = st_dir if st_dir is not None else _compute_supertrend_dir(work, period=10, multiplier=3.0)
    rsi_vals = rsi_series if rsi_series is not None else _compute_rsi(work["close"], period=14)
    vol_sma_vals = (
        vol_sma_series
        if vol_sma_series is not None
        else work["volume"].shift(1).rolling(20, min_periods=20).mean()
    )

    st_v = float(st_vals.iloc[open_idx])
    rsi_v = float(rsi_vals.iloc[open_idx])
    vol_avg = float(vol_sma_vals.iloc[open_idx])

    # Rule 3, 4, 5: Close > Supertrend(10,3), RSI(14) > 55, Volume > SMA(Volume, 20).
    if not np.isfinite(st_v) or st_v <= 0:
        return None
    if not np.isfinite(rsi_v) or rsi_v <= 55.0:
        return None
    if not np.isfinite(vol_avg) or vol_avg <= 0 or open_vol <= vol_avg:
        return None

    # Rule 6: Breakout above High[9:15-9:20] during 9:20-9:25 AM bar.
    curr_bar = work.iloc[idx_pos]
    if require_close_break:
        if float(curr_bar["close"]) <= open_high:
            return None
        entry_px = round_to_tick(float(curr_bar["close"]), tick_size)
        intrabar = False
    else:
        if float(curr_bar["high"]) <= open_high:
            return None
        trigger_px = round_to_tick(open_high + tick_size, tick_size)
        entry_px = max(round_to_tick(float(curr_bar["open"]), tick_size), trigger_px)
        intrabar = True

    stop_loss = round_to_tick(open_low, tick_size)
    risk = round(entry_px - stop_loss, 2)
    if not (0 < stop_loss < entry_px) or risk < tick_size:
        return None

    target_px = round_to_tick(
        (entry_px + rr_target * risk) if rr_target > 0 else (entry_px * 1.0065),
        tick_size,
    )
    if target_px <= entry_px:
        return None

    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    atr_v = float(atr_vals.iloc[idx_pos])
    return {
        "direction": "BUY",
        "entry_price": entry_px,
        "stop_loss": stop_loss,
        "target_price": target_px,
        "atr": atr_v if np.isfinite(atr_v) and atr_v > 0 else risk,
        "intrabar_entry": intrabar,
    }


def compute_first_1h_wick_zones(
    work: pd.DataFrame,
    atr_series: pd.Series | None = None,
    tick_size: float = 0.05,
) -> dict[Any, dict[str, float]]:
    """Build daily 9:15–10:15 IST 1H wick zones (Lower_Box & Upper_Box)."""
    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    zones: dict[Any, dict[str, float]] = {}

    for d in sorted(set(work.index.date)):
        day_mask = work.index.date == d
        day_df = work[day_mask]
        h1_mask = (day_df.index.time >= time(9, 15)) & (day_df.index.time < time(10, 15))
        h1_df = day_df[h1_mask]
        if len(h1_df) < 6:
            continue

        open_1h = float(h1_df.iloc[0]["open"])
        high_1h = float(h1_df["high"].max())
        low_1h = float(h1_df["low"].min())
        close_1h = float(h1_df.iloc[-1]["close"])
        if high_1h <= low_1h:
            continue

        body_top = max(open_1h, close_1h)
        body_bot = min(open_1h, close_1h)
        upper_wick = high_1h - body_top
        lower_wick = body_bot - low_1h

        last_h1_ts = h1_df.index[-1]
        atr_1015 = float(atr_vals.loc[last_h1_ts])
        # 1H bar ~= 12x 5m bars -> 1H ATR proxy ~= sqrt(12) * ATR_5m (approx 3.5x 5m ATR)
        long_wick_thresh = 3.5 * atr_1015 if np.isfinite(atr_1015) and atr_1015 > 0 else float("inf")

        upper_floor = round_to_tick(high_1h - tick_size, tick_size) if upper_wick > long_wick_thresh else body_top
        lower_ceil = round_to_tick(low_1h + tick_size, tick_size) if lower_wick > long_wick_thresh else body_bot

        zones[d] = {
            "high_1h": high_1h,
            "low_1h": low_1h,
            "upper_floor": upper_floor,
            "lower_ceil": lower_ceil,
        }

    return zones


def evaluate_first_1h_wick_rejection_at(
    work: pd.DataFrame,
    idx_pos: int,
    zones_by_date: dict[Any, dict[str, float]],
    atr_series: pd.Series | None = None,
    start_time: time = time(10, 15),
    end_time: time = time(15, 0),
    tick_size: float = 0.05,
    allowed_direction: str = "BOTH",
) -> dict[str, Any] | None:
    """Check Strategy 05 First 1H Candle Wick-Zone Rejection on 5m bar `idx_pos`."""
    if idx_pos < 2 or idx_pos >= len(work):
        return None

    curr_ts = work.index[idx_pos].to_pydatetime()
    sig_ts = work.index[idx_pos - 1].to_pydatetime()
    curr_date = curr_ts.date()
    if sig_ts.date() != curr_date:
        return None
    if not (start_time <= sig_ts.time() and start_time <= curr_ts.time() < end_time):
        return None

    zone = zones_by_date.get(curr_date)
    if zone is None:
        return None

    sig = work.iloc[idx_pos - 1]
    curr = work.iloc[idx_pos]

    sig_o = float(sig["open"])
    sig_h = float(sig["high"])
    sig_l = float(sig["low"])
    sig_c = float(sig["close"])
    sig_rng = sig_h - sig_l
    if sig_rng <= 0:
        return None

    body_ratio = abs(sig_c - sig_o) / sig_rng
    if body_ratio < 0.60:
        return None

    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    atr_val = float(atr_vals.iloc[idx_pos - 1])
    curr_c = float(curr["close"])
    sl_buf = max(tick_size, 0.1 * atr_val) if (np.isfinite(atr_val) and atr_val > 0) else max(tick_size, curr_c * 0.0005)

    # Long: strong green candle rejecting from Lower_Box + next bar closes above Signal High.
    if (
        allowed_direction in ("BUY", "BOTH")
        and sig_c > sig_o
        and sig_l <= zone["lower_ceil"]
        and sig_c >= zone["low_1h"] - sl_buf
        and curr_c > sig_h
    ):
        entry_px = round_to_tick(curr_c, tick_size)
        stop_loss = round_to_tick(zone["low_1h"] - sl_buf, tick_size)
        risk = round(entry_px - stop_loss, 2)
        if 0 < stop_loss < entry_px and risk >= tick_size:
            target_px = round_to_tick(entry_px + 2.0 * risk, tick_size)
            return {
                "direction": "BUY",
                "entry_price": entry_px,
                "stop_loss": stop_loss,
                "target_price": target_px,
                "atr": atr_val if np.isfinite(atr_val) and atr_val > 0 else risk,
            }

    # Short: strong red candle rejecting from Upper_Box + next bar closes below Signal Low.
    if (
        allowed_direction in ("SELL", "BOTH")
        and sig_c < sig_o
        and sig_h >= zone["upper_floor"]
        and sig_c <= zone["high_1h"] + sl_buf
        and curr_c < sig_l
    ):
        entry_px = round_to_tick(curr_c, tick_size)
        stop_loss = round_to_tick(zone["high_1h"] + sl_buf, tick_size)
        risk = round(stop_loss - entry_px, 2)
        if stop_loss > entry_px > 0 and risk >= tick_size:
            target_px = round_to_tick(entry_px - 2.0 * risk, tick_size)
            if target_px > 0:
                return {
                    "direction": "SELL",
                    "entry_price": entry_px,
                    "stop_loss": stop_loss,
                    "target_price": target_px,
                    "atr": atr_val if np.isfinite(atr_val) and atr_val > 0 else risk,
                }

    return None


def evaluate_kb_strategy_latest_bar(
    kb_strategy: KBStrategy,
    candles_5m: pd.DataFrame,
    tick_size: float = 0.05,
    preferred_direction: str | None = None,
) -> dict[str, Any] | None:
    """Evaluate a verified knowledge_base.md strategy on the latest closed 5m candle."""
    work = normalize_candles_df(candles_5m)
    if len(work) < 20:
        return None

    if kb_strategy.rule_kind == "double_inverted_hammer":
        if preferred_direction == "SELL":
            return None
        return evaluate_double_inverted_hammer_at(
            work,
            idx_pos=len(work) - 1,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            **kb_strategy.params,
        )

    if kb_strategy.rule_kind == "frvp_fakeout":
        frvp_levels = compute_previous_day_frvp_levels(work)
        allowed_dir = preferred_direction or kb_strategy.direction
        return evaluate_frvp_fakeout_at(
            work,
            idx_pos=len(work) - 1,
            frvp_by_date=frvp_levels,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            allowed_direction=allowed_dir,
        )

    if kb_strategy.rule_kind == "bos_ote_retracement":
        if preferred_direction == "SELL":
            return None
        sigs = scan_bos_ote_signals(
            work,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
        )
        return sigs.get(len(work) - 1)

    if kb_strategy.rule_kind == "byr_momentum_breakout":
        if preferred_direction == "SELL":
            return None
        return evaluate_byr_momentum_at(
            work,
            idx_pos=len(work) - 1,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            **kb_strategy.params,
        )

    if kb_strategy.rule_kind == "first_1h_wick_rejection":
        atr_vals = compute_atr(work, period=14)
        zones = compute_first_1h_wick_zones(work, atr_series=atr_vals, tick_size=tick_size)
        allowed_dir = preferred_direction or kb_strategy.direction
        return evaluate_first_1h_wick_rejection_at(
            work,
            idx_pos=len(work) - 1,
            zones_by_date=zones,
            atr_series=atr_vals,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            allowed_direction=allowed_dir,
        )

    if kb_strategy.rule_kind == "json_dsl" and kb_strategy.dsl_dict:
        from core.backtester import _check_entry_rules, _compute_exit_levels, compute_strategy_indicators

        enriched = compute_strategy_indicators(work, kb_strategy.dsl_dict)
        if len(enriched) < 2:
            return None
        latest_ts = enriched.index[-1].to_pydatetime()
        if not (kb_strategy.start_time_ist <= latest_ts.time() < kb_strategy.end_time_ist):
            return None
        if not _check_entry_rules(enriched, len(enriched) - 1, kb_strategy.dsl_dict["entry_rules"]):
            return None
        levels = _compute_exit_levels(enriched.iloc[-1], kb_strategy.dsl_dict, tick_size=tick_size)
        if levels is None:
            return None
        entry_px, sl_px, tgt_px = levels
        atr_val = float(compute_atr(work, period=14).iloc[-1])
        return {
            "direction": kb_strategy.direction,
            "entry_price": entry_px,
            "stop_loss": sl_px,
            "target_price": tgt_px,
            "atr": atr_val if not np.isnan(atr_val) and atr_val > 0 else round(abs(entry_px - sl_px), 2),
        }

    return None


def _simulate_forward_exit(
    symbol: str,
    work: pd.DataFrame,
    entry_idx: int,
    hit: dict[str, Any],
    slippage_tax_pct: float,
) -> tuple[SimulatedTrade, int] | None:
    """Walk forward bar-by-bar on same session until SL, Target, or 15:15 EOD exit."""
    n = len(work)
    direction = hit["direction"]
    sign = 1.0 if direction == "BUY" else -1.0
    entry_px = float(hit["entry_price"])
    sl_px = float(hit["stop_loss"])
    target_px = float(hit["target_price"])
    risk = round(abs(entry_px - sl_px), 2)
    entry_ts = work.index[entry_idx].to_pydatetime()
    date_str = entry_ts.strftime("%Y-%m-%d")

    exit_idx: int | None = None
    exit_px = entry_px
    outcome = "EXPIRED_EOD"

    start_j = entry_idx if hit.get("intrabar_entry") else entry_idx + 1
    for j in range(start_j, n):
        fwd_ts = work.index[j].to_pydatetime()
        fwd_date = fwd_ts.strftime("%Y-%m-%d")
        fwd_bar = work.iloc[j]

        if fwd_date != date_str:
            exit_idx = j - 1
            exit_px = float(work.iloc[j - 1]["close"])
            outcome = "EXPIRED_EOD"
            break

        hi = float(fwd_bar["high"])
        lo = float(fwd_bar["low"])
        hit_sl = lo <= sl_px if direction == "BUY" else hi >= sl_px
        hit_tgt = hi >= target_px if direction == "BUY" else lo <= target_px

        if hit_sl:
            exit_idx = j
            exit_px = sl_px
            outcome = "SL_HIT"
            break
        if hit_tgt:
            exit_idx = j
            exit_px = target_px
            outcome = "TARGET_HIT"
            break

        if fwd_ts.time() >= SIGNAL_CUTOFF_TIME or j == n - 1:
            exit_idx = j
            exit_px = float(fwd_bar["close"])
            outcome = "EXPIRED_EOD"
            break

    if exit_idx is None:
        return None

    exit_ts = work.index[exit_idx].to_pydatetime()
    gross_pnl = round(sign * (exit_px - entry_px), 4)
    cost = round(entry_px * slippage_tax_pct, 4)
    net_pnl = round(gross_pnl - cost, 4)
    net_ret_pct = round((net_pnl / entry_px) * 100.0, 4)
    r_mult = round(net_pnl / risk, 3) if risk > 0 else 0.0

    trade = SimulatedTrade(
        symbol=symbol,
        direction=direction,
        date_ist=date_str,
        entry_time=entry_ts.isoformat(timespec="minutes"),
        exit_time=exit_ts.isoformat(timespec="minutes"),
        entry_price=entry_px,
        stop_loss=sl_px,
        target_price=target_px,
        exit_price=round(exit_px, 2),
        outcome=outcome,
        gross_pnl_per_share=gross_pnl,
        cost_per_share=cost,
        net_pnl_per_share=net_pnl,
        net_return_pct=net_ret_pct,
        r_multiple=r_mult,
    )
    return trade, exit_idx


def _backtest_double_inverted_hammer_symbol(
    symbol: str,
    df_5m: pd.DataFrame,
    kb_strategy: KBStrategy,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> list[SimulatedTrade]:
    work = normalize_candles_df(df_5m)
    if len(work) < 25:
        return []

    atr_series = compute_atr(work, period=14)
    trades: list[SimulatedTrade] = []
    n = len(work)
    i = 4

    while i < n - 1:
        hit = evaluate_double_inverted_hammer_at(
            work,
            idx_pos=i,
            atr_series=atr_series,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            **kb_strategy.params,
        )
        if hit is None:
            i += 1
            continue
        res = _simulate_forward_exit(symbol, work, i, hit, slippage_tax_pct)
        if res is None:
            break
        trade, exit_idx = res
        trades.append(trade)
        i = exit_idx + 1

    return trades


def _backtest_frvp_symbol(
    symbol: str,
    df_5m: pd.DataFrame,
    kb_strategy: KBStrategy,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> list[SimulatedTrade]:
    work = normalize_candles_df(df_5m)
    if len(work) < 25:
        return []

    frvp_by_date = compute_previous_day_frvp_levels(work)
    if not frvp_by_date:
        return []

    atr_series = compute_atr(work, period=14)
    trades: list[SimulatedTrade] = []
    n = len(work)
    i = 1

    while i < n - 1:
        hit = evaluate_frvp_fakeout_at(
            work,
            idx_pos=i,
            frvp_by_date=frvp_by_date,
            atr_series=atr_series,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            allowed_direction=kb_strategy.direction,
        )
        if hit is None:
            i += 1
            continue
        res = _simulate_forward_exit(symbol, work, i, hit, slippage_tax_pct)
        if res is None:
            break
        trade, exit_idx = res
        trades.append(trade)
        i = exit_idx + 1

    return trades


def _backtest_bos_ote_symbol(
    symbol: str,
    df_5m: pd.DataFrame,
    kb_strategy: KBStrategy,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> list[SimulatedTrade]:
    work = normalize_candles_df(df_5m)
    if len(work) < 25:
        return []

    atr_series = compute_atr(work, period=14)
    signals = scan_bos_ote_signals(
        work,
        atr_series=atr_series,
        start_time=kb_strategy.start_time_ist,
        end_time=kb_strategy.end_time_ist,
    )
    if not signals:
        return []

    trades: list[SimulatedTrade] = []
    n = len(work)
    i = 0
    while i < n - 1:
        hit = signals.get(i)
        if hit is None:
            i += 1
            continue
        res = _simulate_forward_exit(symbol, work, i, hit, slippage_tax_pct)
        if res is None:
            break
        trade, exit_idx = res
        trades.append(trade)
        i = exit_idx + 1

    return trades


def _backtest_byr_momentum_symbol(
    symbol: str,
    df_5m: pd.DataFrame,
    kb_strategy: KBStrategy,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> list[SimulatedTrade]:
    work = normalize_candles_df(df_5m)
    if len(work) < 25:
        return []

    st_dir = _compute_supertrend_dir(work, period=10, multiplier=3.0)
    rsi_series = _compute_rsi(work["close"], period=14)
    vol_sma = work["volume"].shift(1).rolling(20, min_periods=20).mean()
    atr_series = compute_atr(work, period=14)

    trades: list[SimulatedTrade] = []
    n = len(work)
    i = 21
    while i < n:
        hit = evaluate_byr_momentum_at(
            work,
            idx_pos=i,
            st_dir=st_dir,
            rsi_series=rsi_series,
            vol_sma_series=vol_sma,
            atr_series=atr_series,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            **kb_strategy.params,
        )
        if hit is None:
            i += 1
            continue
        res = _simulate_forward_exit(symbol, work, i, hit, slippage_tax_pct)
        if res is None:
            break
        trade, exit_idx = res
        trades.append(trade)
        i = exit_idx + 1

    return trades


def _backtest_first_1h_wick_symbol(
    symbol: str,
    df_5m: pd.DataFrame,
    kb_strategy: KBStrategy,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> list[SimulatedTrade]:
    work = normalize_candles_df(df_5m)
    if len(work) < 25:
        return []

    atr_series = compute_atr(work, period=14)
    zones = compute_first_1h_wick_zones(work, atr_series=atr_series)
    if not zones:
        return []

    trades: list[SimulatedTrade] = []
    n = len(work)
    i = 2
    while i < n - 1:
        hit = evaluate_first_1h_wick_rejection_at(
            work,
            idx_pos=i,
            zones_by_date=zones,
            atr_series=atr_series,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            allowed_direction=kb_strategy.direction,
        )
        if hit is None:
            i += 1
            continue
        res = _simulate_forward_exit(symbol, work, i, hit, slippage_tax_pct)
        if res is None:
            break
        trade, exit_idx = res
        trades.append(trade)
        i = exit_idx + 1

    return trades


def _compute_max_drawdown_pct(trades: list[SimulatedTrade]) -> float:
    if not trades:
        return 0.0
    ordered = sorted(trades, key=lambda t: t.exit_time)
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in ordered:
        equity += t.net_return_pct
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd
    return round(max_dd, 2)


def backtest_kb_strategy(
    kb_strategy: KBStrategy,
    historical_data: dict[str, pd.DataFrame],
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
    min_profit_factor: float = SILENT_MIN_PROFIT_FACTOR,
    min_tuning_profit_factor: float = SILENT_TUNING_MIN_PROFIT_FACTOR,
    min_win_rate_pct: float = SILENT_MIN_WIN_RATE_PCT,
    min_trades: int = SILENT_MIN_TRADES,
) -> SilentTestResult:
    """Evaluate a KBStrategy across historical 5m candles and assign 3-tier status."""
    all_trades: list[SimulatedTrade] = []
    tested_symbols: list[str] = []

    for sym, df_5m in historical_data.items():
        if df_5m is None or df_5m.empty:
            continue
        tested_symbols.append(sym)
        if kb_strategy.rule_kind == "double_inverted_hammer":
            all_trades.extend(
                _backtest_double_inverted_hammer_symbol(
                    sym, df_5m, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "frvp_fakeout":
            all_trades.extend(
                _backtest_frvp_symbol(
                    sym, df_5m, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "bos_ote_retracement":
            all_trades.extend(
                _backtest_bos_ote_symbol(
                    sym, df_5m, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "byr_momentum_breakout":
            all_trades.extend(
                _backtest_byr_momentum_symbol(
                    sym, df_5m, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "first_1h_wick_rejection":
            all_trades.extend(
                _backtest_first_1h_wick_symbol(
                    sym, df_5m, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "json_dsl" and kb_strategy.dsl_dict:
            all_trades.extend(
                backtest_symbol(sym, df_5m, kb_strategy.dsl_dict, slippage_tax_pct=slippage_tax_pct)
            )

    total_trades = len(all_trades)
    wins = sum(1 for t in all_trades if t.net_pnl_per_share > 0)
    losses = sum(1 for t in all_trades if t.net_pnl_per_share <= 0)
    win_rate_pct = round((wins / total_trades) * 100.0, 2) if total_trades > 0 else 0.0

    gross_profit = sum(t.net_return_pct for t in all_trades if t.net_return_pct > 0)
    gross_loss = abs(sum(t.net_return_pct for t in all_trades if t.net_return_pct < 0))
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    net_pnl_pct = round(sum(t.net_return_pct for t in all_trades), 2)
    max_dd_pct = _compute_max_drawdown_pct(all_trades)

    reasons: list[str] = []
    if kb_strategy.rule_kind == "unsupported":
        reasons.append("unsupported/unparsed strategy rules")
        new_status = "NEEDS_TUNING"
    elif total_trades < min_trades:
        reasons.append(f"total_trades {total_trades} < {min_trades} (insufficient sample)")
        new_status = "NEEDS_TUNING"
    elif profit_factor < min_tuning_profit_factor:
        reasons.append(f"profit_factor {profit_factor:.2f} < {min_tuning_profit_factor:.2f}")
        new_status = "REJECTED"
    elif profit_factor >= min_profit_factor and win_rate_pct >= min_win_rate_pct:
        new_status = "VERIFIED"
    else:
        if profit_factor < min_profit_factor:
            reasons.append(
                f"profit_factor {profit_factor:.2f} in tuning band ({min_tuning_profit_factor:.2f}–{min_profit_factor:.2f})"
            )
        if win_rate_pct < min_win_rate_pct:
            reasons.append(f"win_rate {win_rate_pct:.2f}% < {min_win_rate_pct:.1f}%")
        new_status = "NEEDS_TUNING"

    passed = new_status == "VERIFIED"
    return SilentTestResult(
        strategy_id=kb_strategy.strategy_id,
        strategy_name=kb_strategy.name,
        symbols=tested_symbols,
        total_trades=total_trades,
        wins=wins,
        losses=losses,
        win_rate_pct=win_rate_pct,
        profit_factor=profit_factor,
        net_pnl_pct=net_pnl_pct,
        max_drawdown_pct=max_dd_pct,
        passed=passed,
        new_status=new_status,
        rejection_reasons=reasons,
    )


def _get_silent_shoonya_client() -> Any | None:
    """Return authenticated Shoonya API only if non-interactive session already exists."""
    try:
        auth = ShoonyaAuthManager(ShoonyaConfig.from_env())
    except Exception as exc:
        logger.debug("Shoonya config unavailable for background fetch: %s", exc)
        return None

    cached = auth._load_cached_token()
    if cached is not None:
        auth._apply_session(cached.access_token, cached.uid, cached.account_id)
        try:
            if auth.validate_session():
                return auth.api
        except Exception:
            pass

    if os.getenv("SHOONYA_AUTH_CODE", "").strip():
        try:
            return auth.authenticate(open_browser=False)
        except Exception as exc:
            logger.debug("Silent auth via SHOONYA_AUTH_CODE failed: %s", exc)
    return None


def _fetch_universe_history_nonblocking(
    symbols: list[str],
    lookback_days: int = 60,
    cache_dir: str | Path = DEFAULT_HISTORICAL_DIR,
    use_cache: bool = True,
    api: Any = None,
    request_delay_sec: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Load 5m candles offline from data/historical/ first, fetching missing symbols gently."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    result: dict[str, pd.DataFrame] = {}
    missing_symbols: list[str] = []

    for raw_sym in symbols:
        sym = raw_sym.strip().upper().removesuffix("-EQ")
        if not sym:
            continue
        csv_file = cache_path / f"{sym}_5m.csv"
        if use_cache and csv_file.exists():
            try:
                cached_df = pd.read_csv(csv_file)
                norm_df = normalize_candles_df(cached_df)
                if not norm_df.empty:
                    result[sym] = norm_df
                    continue
            except Exception as exc:
                logger.warning("Failed reading cached CSV %s: %s", csv_file, exc)
        missing_symbols.append(sym)

    if not missing_symbols:
        return result

    client = api if api is not None else _get_silent_shoonya_client()
    if client is None:
        if result:
            logger.info(
                "Offline mode: using %d cached symbols from %s (%d missing without active Shoonya session).",
                len(result),
                cache_path,
                len(missing_symbols),
            )
        return result

    try:
        instruments = resolve_nse_equity_tokens(client, missing_symbols)
    except Exception as exc:
        logger.warning("Failed resolving Nifty 50 tokens from Shoonya: %s", exc)
        return result

    end_dt = datetime.now(IST)
    start_dt = end_dt - timedelta(days=lookback_days)

    for idx, meta in enumerate(instruments.values()):
        sym = meta["symbol"]
        token = meta["token"]
        chunks: list[pd.DataFrame] = []
        cursor = start_dt

        while cursor < end_dt:
            chunk_end = min(end_dt, cursor + timedelta(days=20))
            try:
                rows = client.get_time_price_series(
                    exchange="NSE",
                    token=token,
                    starttime=int(cursor.timestamp()),
                    endtime=int(chunk_end.timestamp()),
                    interval=5,
                )
                chunk_df = parse_shoonya_tpseries(rows)
                if not chunk_df.empty:
                    chunks.append(chunk_df)
            except Exception as exc:
                logger.warning("Shoonya TPSeries chunk failed for %s: %s", sym, exc)
            cursor = chunk_end
            if request_delay_sec > 0:
                time_mod.sleep(request_delay_sec)

        if chunks:
            full_df = pd.concat(chunks)
            full_df = full_df[~full_df.index.duplicated(keep="last")].sort_index()
            result[sym] = full_df
            full_df.reset_index().to_csv(cache_path / f"{sym}_5m.csv", index=False)
            logger.info("Fetched & cached %d 5m candles -> %s/%s_5m.csv", len(full_df), cache_path, sym)

        if request_delay_sec > 0 and idx + 1 < len(instruments):
            time_mod.sleep(request_delay_sec)

    return result


def run_silent_tests(
    kb_path: str | Path = DEFAULT_KB_MD_PATH,
    watchlist_path: str | Path = DEFAULT_WATCHLIST_PATH,
    rejected_log_path: str | Path = DEFAULT_REJECTED_LOG_PATH,
    cache_dir: str | Path = DEFAULT_HISTORICAL_DIR,
    lookback_days: int = 60,
    use_cache: bool = True,
    api: Any = None,
    historical_data: dict[str, pd.DataFrame] | None = None,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
    max_symbols: int = 50,
) -> list[SilentTestResult]:
    """Backtest every Status: TESTING strategy in knowledge_base.md across 30–50 NSE stocks."""
    kb_file = Path(kb_path)
    if not kb_file.exists():
        logger.debug("No %s found; skipping silent tester.", kb_file)
        return []

    original_text = kb_file.read_text(encoding="utf-8")
    preamble, sections = _split_markdown_sections(original_text)
    if not sections:
        return []

    parsed_pairs = [(title, sec, _parse_section_to_strategy(title, sec)) for title, sec in sections]
    testing_entries = [s for _, _, s in parsed_pairs if s.status == "TESTING"]
    if not testing_entries:
        logger.debug("No Status: TESTING strategies found in %s.", kb_file)
        return []

    symbols = (
        list(historical_data.keys())
        if historical_data is not None
        else select_backtest_symbols(watchlist_path=watchlist_path, max_symbols=max_symbols)
    )

    if historical_data is None:
        try:
            historical_data = _fetch_universe_history_nonblocking(
                symbols=symbols,
                lookback_days=lookback_days,
                cache_dir=cache_dir,
                use_cache=use_cache,
                api=api,
            )
        except Exception as exc:
            logger.info("Silent tester paused (no Shoonya 5m history yet): %s", exc)
            return []

    has_any_bars = any(df is not None and not df.empty for df in historical_data.values())
    if not has_any_bars:
        logger.info("Silent tester skipped: 0 historical 5m bars available in %s.", cache_dir)
        return []

    results: list[SilentTestResult] = []
    updated_sections: list[str] = []
    changed = False

    for title, sec_text, kb_strat in parsed_pairs:
        if kb_strat.status != "TESTING":
            updated_sections.append(sec_text)
            continue

        res = backtest_kb_strategy(
            kb_strategy=kb_strat,
            historical_data=historical_data,
            slippage_tax_pct=slippage_tax_pct,
        )
        results.append(res)

        new_sec = _update_section_status_and_result(
            section=sec_text,
            new_status=res.new_status,
            trades=res.total_trades,
            win_rate_pct=res.win_rate_pct,
            profit_factor=res.profit_factor,
            max_dd_pct=res.max_drawdown_pct,
        )
        updated_sections.append(new_sec)
        changed = True

        if res.new_status == "REJECTED":
            report = BacktestReport(
                strategy_id=res.strategy_id,
                strategy_name=res.strategy_name,
                source_file=kb_strat.source,
                symbols_tested=len(res.symbols),
                total_trades=res.total_trades,
                wins=res.wins,
                losses=res.losses,
                win_rate_pct=res.win_rate_pct,
                profit_factor=res.profit_factor,
                avg_rr=2.0,
                net_pnl_pct=res.net_pnl_pct,
                slippage_tax_pct=slippage_tax_pct,
                passed=False,
                rejection_reasons=res.rejection_reasons,
            )
            _append_rejected_log(Path(rejected_log_path), report)
            logger.info(
                "Silent test REJECTED '%s' across %d stocks (Trades=%d, WR=%.1f%%, PF=%.2f) -> %s",
                res.strategy_name,
                len(res.symbols),
                res.total_trades,
                res.win_rate_pct,
                res.profit_factor,
                "; ".join(res.rejection_reasons),
            )
        elif res.new_status == "NEEDS_TUNING":
            logger.info(
                "Silent test NEEDS_TUNING '%s' across %d stocks (Trades=%d, WR=%.1f%%, PF=%.2f) -> %s",
                res.strategy_name,
                len(res.symbols),
                res.total_trades,
                res.win_rate_pct,
                res.profit_factor,
                "; ".join(res.rejection_reasons),
            )
        else:
            logger.info(
                "Silent test VERIFIED '%s' across %d stocks (Trades=%d, WR=%.1f%%, PF=%.2f, DD=%.2f%%)",
                res.strategy_name,
                len(res.symbols),
                res.total_trades,
                res.win_rate_pct,
                res.profit_factor,
                res.max_drawdown_pct,
            )

    if changed:
        kb_file.write_text(preamble + "".join(updated_sections), encoding="utf-8")

    return results


def start_silent_tester_background(
    kb_path: str | Path = DEFAULT_KB_MD_PATH,
    watchlist_path: str | Path = DEFAULT_WATCHLIST_PATH,
    rejected_log_path: str | Path = DEFAULT_REJECTED_LOG_PATH,
    cache_dir: str | Path = DEFAULT_HISTORICAL_DIR,
    api: Any = None,
) -> threading.Thread | None:
    """Spawn a silent daemon thread to test TESTING strategies without blocking startup."""
    testing = load_kb_strategies(kb_path=kb_path, status_filter="TESTING")
    if not testing:
        return None

    def _worker() -> None:
        try:
            run_silent_tests(
                kb_path=kb_path,
                watchlist_path=watchlist_path,
                rejected_log_path=rejected_log_path,
                cache_dir=cache_dir,
                api=api,
            )
        except Exception as exc:
            logger.warning("Background silent tester failed safely: %s", exc)

    thread = threading.Thread(target=_worker, name="silent-strategy-tester", daemon=True)
    thread.start()
    return thread


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Silent Nifty 50 strategy backtester for knowledge_base.md.")
    parser.add_argument("--kb", default=str(DEFAULT_KB_MD_PATH), help="Path to knowledge_base.md")
    parser.add_argument("--watchlist", default=str(DEFAULT_WATCHLIST_PATH), help="Optional watchlist path")
    parser.add_argument("--rejected-log", default=str(DEFAULT_REJECTED_LOG_PATH), help="Path to rejected_log.csv")
    parser.add_argument("--cache-dir", default=str(DEFAULT_HISTORICAL_DIR), help="Directory for offline 5m CSVs")
    parser.add_argument("--lookback-days", type=int, default=60, help="Lookback calendar days for 5m history")
    parser.add_argument("--max-symbols", type=int, default=50, help="Number of Nifty 50 symbols to test (30-50)")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached 5m CSVs and fetch fresh from Shoonya")
    args = parser.parse_args()

    results = run_silent_tests(
        kb_path=args.kb,
        watchlist_path=args.watchlist,
        rejected_log_path=args.rejected_log,
        cache_dir=args.cache_dir,
        lookback_days=args.lookback_days,
        use_cache=not args.no_cache,
        max_symbols=args.max_symbols,
    )
    if not results:
        print("No Status: TESTING strategies evaluated.")
        return

    for res in results:
        print(
            f"[{res.new_status}] {res.strategy_name} | Stocks={len(res.symbols)} | "
            f"Trades={res.total_trades} | WR={res.win_rate_pct:.1f}% | "
            f"PF={res.profit_factor:.2f} | MaxDD={res.max_drawdown_pct:.2f}%"
        )


if __name__ == "__main__":
    _main()
