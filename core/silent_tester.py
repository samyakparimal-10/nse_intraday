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
from core.smc import (
    compute_cdh_cdl_levels,
    compute_mtf_bias,
    detect_equal_levels,
    detect_fvgs,
    detect_order_blocks,
    is_timeframe_bar_close,
    normalize_timeframe_label,
    resample_ohlcv,
    summarize_smc_context,
)
from core.strategy import compute_atr, compute_session_vwap, normalize_candles_df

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
    timeframe: str = "5m"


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
    is_profit_factor: float = 0.0
    oos_profit_factor: float = 0.0
    oos_win_rate_pct: float = 0.0
    stress_profit_factor: float = 0.0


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
    if "bullish flag" in lower_blob:
        return "bullish_flag", None
    if ("ema(5)" in lower_blob or "5 ema" in lower_blob) and ("ema(20)" in lower_blob or "20 ema" in lower_blob):
        return "ema_crossover", None
    if ("external liquidity" in lower_blob or ("cdh" in lower_blob and "cdl" in lower_blob)) and ("1h" in lower_blob or "htf" in lower_blob):
        return "ict_external_liquidity", None
    if ("eqh" in lower_blob or "eql" in lower_blob or "equal high" in lower_blob) and ("sweep" in lower_blob or "liquidity" in lower_blob):
        return "smc_eqhl_ob_fvg", None
    if ("smart money" in lower_blob or "smc" in lower_blob) and ("choch" in lower_blob or "liquidity sweep" in lower_blob or "mss" in lower_blob):
        return "smc_liquidity_sweep", None
    if "rvol" in lower_blob and ("probability" in lower_blob or "screener" in lower_blob or "volume-shock" in lower_blob):
        return "rvol_probability", None
    if "nr7" in lower_blob:
        return "nr7_prb", None
    if "previous range breakout" in lower_blob or "prb" in lower_blob or ("pdh" in lower_blob and "pdl" in lower_blob):
        return "prb_breakout", None
    if "opening range breakout" in lower_blob or ("orh" in lower_blob and "orl" in lower_blob):
        return "orb_breakout", None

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
    elif rule_kind in (
        "frvp_fakeout",
        "first_1h_wick_rejection",
        "ema_crossover",
        "prb_breakout",
        "orb_breakout",
        "nr7_prb",
        "rvol_probability",
        "smc_eqhl_ob_fvg",
        "smc_liquidity_sweep",
        "ict_external_liquidity",
    ):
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
    elif rule_kind in ("frvp_fakeout", "bos_ote_retracement", "ema_crossover"):
        start_t = time(9, 15)
    else:
        start_t = time(9, 30)
    end_t = time(14, 30) if rule_kind == "double_inverted_hammer" else time(15, 0)
    time_line = _extract_field_value(section, "Time / Regime Filters")
    time_lower = time_line.lower()
    tw_source = time_line.split("active window", 1)[1] if "active window" in time_lower else time_line
    m_tw = None if ("active window" not in time_lower and ("avoid" in time_lower or "no entries prior" in time_lower)) else _TIME_WINDOW_RE.search(tw_source)
    if m_tw:
        start_t = _parse_clock_time(m_tw.group(1), start_t)
        end_t = min(_parse_clock_time(m_tw.group(2), end_t), SIGNAL_CUTOFF_TIME)

    params: dict[str, Any] = {}
    sec_clean = section.lower().replace("`", "")
    tf_raw = _extract_field_value(section, "Timeframe").lower()
    if dsl_dict and dsl_dict.get("timeframe"):
        exec_tf = normalize_timeframe_label(str(dsl_dict["timeframe"]))
    elif re.search(r"15\s*m\s*\(?execution", tf_raw):
        exec_tf = "15m"
    elif re.search(r"30\s*m\s*\(?execution", tf_raw):
        exec_tf = "30m"
    elif re.search(r"(?:1\s*h|60\s*m)\s*\(?execution", tf_raw):
        exec_tf = "1h"
    elif re.search(r"\b1\s*m\s*\(?execution", tf_raw):
        exec_tf = "1m"
    elif re.search(r"\b5\s*m\b", tf_raw) or not tf_raw:
        exec_tf = "5m"
    else:
        exec_tf = normalize_timeframe_label(tf_raw)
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
    elif rule_kind == "orb_breakout":
        sl_line = _extract_field_value(section, "Stop-Loss").lower().replace("`", "")
        tgt_line = _extract_field_value(section, "Target / Exit").lower().replace("`", "")
        m_sl = re.search(r"(\d+(?:\.\d+)?)%", sl_line)
        m_tg = re.search(r"(\d+(?:\.\d+)?)%", tgt_line)
        m_gap = re.search(r"gap\s*(?:>=|>|aligned)?\s*[±+\-]?\s*(\d+(?:\.\d+)?)%", sec_clean)
        m_vol = re.search(r"volume\s*>=?\s*(\d+(?:\.\d+)?)\s*(?:\*|x)\s*sma", sec_clean)
        params = {
            "require_vwap": "vwap" in sec_clean,
            "vol_mult": float(m_vol.group(1)) if m_vol else 0.0,
            "min_gap_pct": float(m_gap.group(1)) / 100.0 if m_gap else 0.0,
            "sl_pct": float(m_sl.group(1)) / 100.0 if m_sl else 0.005,
            "target_pct": float(m_tg.group(1)) / 100.0 if m_tg else 0.008,
            "one_per_day": any(k in sec_clean for k in ("max 1", "1 setup/day", "1 trade per")),
        }
    elif rule_kind == "rvol_probability":
        sl_line = _extract_field_value(section, "Stop-Loss").lower().replace("`", "")
        tgt_line = _extract_field_value(section, "Target / Exit").lower().replace("`", "")
        m_sl = re.search(r"(\d+(?:\.\d+)?)%", sl_line)
        m_tg = re.search(r"(\d+(?:\.\d+)?)%", tgt_line)
        m_rtod = re.search(r"rvol[_\s]*(?:tod)?\s*>=?\s*(\d+(?:\.\d+)?)", sec_clean)
        m_prob = re.search(r"probability\s*>=?\s*(\d+(?:\.\d+)?)%", sec_clean)
        m_v20 = re.search(r"vol[_\s]*5m\s*>=?\s*(\d+(?:\.\d+)?)\s*(?:\*|x)", sec_clean)
        params = {
            "min_rvol_tod": float(m_rtod.group(1)) if m_rtod else 1.5,
            "min_rvol_20": float(m_v20.group(1)) if m_v20 else 1.2,
            "min_probability": float(m_prob.group(1)) if m_prob else 55.0,
            "sl_pct": float(m_sl.group(1)) / 100.0 if m_sl else 0.008,
            "target_pct": float(m_tg.group(1)) / 100.0 if m_tg else 0.016,
            "one_per_day": True,
        }
    elif rule_kind == "smc_eqhl_ob_fvg":
        tgt_line = _extract_field_value(section, "Target / Exit").lower().replace("`", "")
        m_rr = re.search(r"1\s*:\s*(\d+(?:\.\d+)?)", tgt_line)
        m_rtod = re.search(r"rvol[_\s]*(?:tod)?\s*>=?\s*(\d+(?:\.\d+)?)", sec_clean)
        params = {
            "min_rvol_tod": float(m_rtod.group(1)) if m_rtod else 1.2,
            "rr_ratio": float(m_rr.group(1)) if m_rr else 2.0,
            "min_body_ratio": 0.50,
            "min_sl_pct": 0.0045,
            "max_sl_pct": 0.012,
            "one_per_day": True,
        }
    elif rule_kind == "smc_liquidity_sweep":
        tgt_line = _extract_field_value(section, "Target / Exit").lower().replace("`", "")
        m_rr = re.search(r"1\s*:\s*(\d+(?:\.\d+)?)", tgt_line)
        m_rtod = re.search(r"rvol[_\s]*(?:tod)?\s*>=?\s*(\d+(?:\.\d+)?)", sec_clean)
        params = {
            "min_rvol_tod": float(m_rtod.group(1)) if m_rtod else 1.3,
            "rr_ratio": float(m_rr.group(1)) if m_rr else 2.0,
            "require_vwap": "vwap" in sec_clean,
            "require_1h_htf": ("1h" in sec_clean or "htf" in sec_clean),
            "max_sl_pct": 0.012,
            "one_per_day": True,
        }
    elif rule_kind == "ict_external_liquidity":
        tgt_line = _extract_field_value(section, "Target / Exit").lower().replace("`", "")
        m_rr = re.search(r"1\s*:\s*(\d+(?:\.\d+)?)", tgt_line)
        m_rtod = re.search(r"rvol[_\s]*(?:tod)?\s*>=?\s*(\d+(?:\.\d+)?)", sec_clean)
        params = {
            "min_rvol_tod": float(m_rtod.group(1)) if m_rtod else 1.0,
            "rr_ratio": float(m_rr.group(1)) if m_rr else 2.0,
            "require_vwap": "vwap" in sec_clean,
            "include_cdhl": True,
            "require_1h_htf": True,
            "max_sl_pct": 0.012,
            "min_swing_bars": 3,
            "one_per_day": True,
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
        timeframe=exec_tf,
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


def _build_trade_hit(
    direction: str,
    entry_px: float,
    stop_loss: float,
    target_px: float,
    atr_val: float,
) -> dict[str, Any]:
    risk = round(abs(entry_px - stop_loss), 2)
    return {
        "direction": direction,
        "entry_price": entry_px,
        "stop_loss": stop_loss,
        "target_price": target_px,
        "atr": atr_val if np.isfinite(atr_val) and atr_val > 0 else risk,
    }


def evaluate_bullish_flag_at(
    work: pd.DataFrame,
    idx_pos: int,
    atr_series: pd.Series | None = None,
    start_time: time = time(9, 30),
    end_time: time = time(15, 0),
    tick_size: float = 0.05,
    pole_bars: int = 6,
    cons_bars: int = 5,
) -> dict[str, Any] | None:
    """Check Strategy 06 Bullish Flag Pattern Breakout at bar `idx_pos`."""
    lookback = pole_bars + cons_bars
    if idx_pos < lookback or idx_pos >= len(work):
        return None

    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None
    if work.index[idx_pos - lookback].date() != bar_ts.date():
        return None

    pole = work.iloc[idx_pos - lookback : idx_pos - cons_bars]
    cons = work.iloc[idx_pos - cons_bars : idx_pos]
    curr = work.iloc[idx_pos]
    prev = work.iloc[idx_pos - 1]

    pole_open = float(pole.iloc[0]["open"])
    pole_close = float(pole.iloc[-1]["close"])
    pole_low = float(pole["low"].min())
    pole_high = float(pole["high"].max())
    pole_height = pole_high - pole_low
    pole_gain = pole_close - pole_open
    if pole_open <= 0 or pole_height <= 0 or pole_gain < 0.01 * pole_open:
        return None

    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    latest_atr = float(atr_vals.iloc[idx_pos])
    if np.isfinite(latest_atr) and latest_atr > 0 and pole_gain < 1.5 * latest_atr:
        return None

    cons_high = float(cons["high"].max())
    cons_low = float(cons["low"].min())
    cons_range = cons_high - cons_low
    if cons_low < pole_low + 0.45 * pole_height:
        return None
    if cons_range > 0.65 * pole_height or cons_range <= 0:
        return None
    if float(cons["high"].iloc[-2:].max()) > float(cons["high"].iloc[:3].max()) * 1.001:
        return None

    curr_close = float(curr["close"])
    curr_open = float(curr["open"])
    prev_close = float(prev["close"])
    if not (curr_close > cons_high and curr_close > curr_open and prev_close <= cons_high):
        return None

    entry_px = round_to_tick(curr_close, tick_size)
    sl_buf = max(0.50, 0.1 * latest_atr) if np.isfinite(latest_atr) else 0.50
    stop_loss = round_to_tick(cons_low - sl_buf, tick_size)
    risk = entry_px - stop_loss
    if entry_px <= 0 or risk < 0.002 * entry_px or risk > 0.012 * entry_px:
        return None

    target_px = round_to_tick(max(entry_px * 1.01, entry_px + risk), tick_size)
    return _build_trade_hit("BUY", entry_px, stop_loss, target_px, latest_atr)


def evaluate_ema_crossover_at(
    work: pd.DataFrame,
    idx_pos: int,
    ema5: pd.Series,
    ema20: pd.Series,
    atr_series: pd.Series | None = None,
    start_time: time = time(9, 15),
    end_time: time = time(15, 0),
    tick_size: float = 0.05,
    allowed_direction: str = "BOTH",
    target_pct: float = 0.010,
) -> dict[str, Any] | None:
    """Check Strategy 07 5 EMA / 20 EMA Intraday Crossover at bar `idx_pos`."""
    if idx_pos < 20 or idx_pos >= len(work):
        return None

    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None
    if work.index[idx_pos - 1].date() != bar_ts.date():
        return None

    e5_prev, e20_prev = float(ema5.iloc[idx_pos - 1]), float(ema20.iloc[idx_pos - 1])
    e5_curr, e20_curr = float(ema5.iloc[idx_pos]), float(ema20.iloc[idx_pos])
    if any(np.isnan(v) for v in (e5_prev, e20_prev, e5_curr, e20_curr)):
        return None

    curr = work.iloc[idx_pos]
    prev = work.iloc[idx_pos - 1]
    entry_px = round_to_tick(float(curr["close"]), tick_size)
    if entry_px <= 0:
        return None

    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    latest_atr = float(atr_vals.iloc[idx_pos])

    if allowed_direction in ("BUY", "BOTH") and e5_prev <= e20_prev and e5_curr > e20_curr:
        stop_loss = round_to_tick(float(prev["low"]), tick_size)
        risk = entry_px - stop_loss
        if 0.0015 * entry_px <= risk <= 0.012 * entry_px:
            target_px = round_to_tick(entry_px * (1.0 + target_pct), tick_size)
            return _build_trade_hit("BUY", entry_px, stop_loss, target_px, latest_atr)

    if allowed_direction in ("SELL", "BOTH") and e5_prev >= e20_prev and e5_curr < e20_curr:
        stop_loss = round_to_tick(float(prev["high"]), tick_size)
        risk = stop_loss - entry_px
        if 0.0015 * entry_px <= risk <= 0.012 * entry_px:
            target_px = round_to_tick(entry_px * (1.0 - target_pct), tick_size)
            if target_px > 0:
                return _build_trade_hit("SELL", entry_px, stop_loss, target_px, latest_atr)

    return None


def compute_previous_day_hl(work: pd.DataFrame) -> dict[Any, tuple[float, float]]:
    """Map each trading date in `work` to prior session's (PDH, PDL)."""
    daily_ranges = {d: (float(g["high"].max()), float(g["low"].min())) for d, g in work.groupby(work.index.date)}
    dates_ordered = sorted(daily_ranges.keys())
    return {dates_ordered[i]: daily_ranges[dates_ordered[i - 1]] for i in range(1, len(dates_ordered))}


def compute_nr7_dates(work: pd.DataFrame, window: int = 7) -> set[Any]:
    """Return trading dates whose prior session had the narrowest High-Low range in 7 sessions."""
    daily_span = {d: float(g["high"].max() - g["low"].min()) for d, g in work.groupby(work.index.date)}
    dates_ordered = sorted(daily_span.keys())
    qualified: set[Any] = set()
    for idx in range(window, len(dates_ordered)):
        prev_spans = [daily_span[dates_ordered[k]] for k in range(idx - window, idx)]
        if prev_spans[-1] == min(prev_spans):
            qualified.add(dates_ordered[idx])
    return qualified


def evaluate_prb_breakout_at(
    work: pd.DataFrame,
    idx_pos: int,
    pdhl_by_date: dict[Any, tuple[float, float]],
    atr_series: pd.Series | None = None,
    nr7_dates: set[Any] | None = None,
    start_time: time = time(9, 30),
    end_time: time = time(15, 0),
    tick_size: float = 0.05,
    allowed_direction: str = "BOTH",
    rr_ratio: float = 1.75,
) -> dict[str, Any] | None:
    """Check Strategy 08 (PRB) or Strategy 10 (NR7 + PRB) at bar `idx_pos`."""
    if idx_pos < 1 or idx_pos >= len(work):
        return None

    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None
    bar_date = bar_ts.date()
    if work.index[idx_pos - 1].date() != bar_date:
        return None
    if nr7_dates is not None and bar_date not in nr7_dates:
        return None

    levels = pdhl_by_date.get(bar_date)
    if levels is None:
        return None
    pdh, pdl = levels

    curr = work.iloc[idx_pos]
    prev = work.iloc[idx_pos - 1]
    curr_close = float(curr["close"])
    prev_close = float(prev["close"])
    entry_px = round_to_tick(curr_close, tick_size)
    if entry_px <= 0:
        return None

    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    latest_atr = float(atr_vals.iloc[idx_pos])

    if allowed_direction in ("BUY", "BOTH") and curr_close > pdh and prev_close <= pdh:
        stop_loss = round_to_tick(float(prev["low"]), tick_size)
        risk = entry_px - stop_loss
        if 0.001 * entry_px <= risk <= 0.012 * entry_px:
            target_px = round_to_tick(entry_px + rr_ratio * risk, tick_size)
            return _build_trade_hit("BUY", entry_px, stop_loss, target_px, latest_atr)

    if allowed_direction in ("SELL", "BOTH") and curr_close < pdl and prev_close >= pdl:
        stop_loss = round_to_tick(float(prev["high"]), tick_size)
        risk = stop_loss - entry_px
        if 0.001 * entry_px <= risk <= 0.012 * entry_px:
            target_px = round_to_tick(entry_px - rr_ratio * risk, tick_size)
            if target_px > 0:
                return _build_trade_hit("SELL", entry_px, stop_loss, target_px, latest_atr)

    return None


def compute_opening_ranges(work: pd.DataFrame, orb_end: time = time(9, 30)) -> dict[Any, tuple[float, float]]:
    """Map each trading date in `work` to its (ORH, ORL) opening range."""
    ranges: dict[Any, tuple[float, float]] = {}
    for d, day_df in work.groupby(work.index.date):
        orb_df = day_df[(day_df.index.time >= time(9, 15)) & (day_df.index.time < orb_end)]
        if not orb_df.empty:
            ranges[d] = (float(orb_df["high"].max()), float(orb_df["low"].min()))
    return ranges


def compute_session_open_gaps(work: pd.DataFrame) -> dict[Any, float]:
    """Map each trading date in `work` to (today_open - prev_close) / prev_close."""
    gaps: dict[Any, float] = {}
    prev_close: float | None = None
    for d, day_df in work.groupby(work.index.date, sort=True):
        day_open = float(day_df.iloc[0]["open"])
        if prev_close is not None and prev_close > 0:
            gaps[d] = (day_open - prev_close) / prev_close
        prev_close = float(day_df.iloc[-1]["close"])
    return gaps


def compute_multi_session_vwap(work: pd.DataFrame) -> pd.Series:
    """Compute intraday VWAP reset cleanly per trading date across multi-day 5m data."""
    if work.empty:
        return pd.Series(dtype=float)
    parts = [compute_session_vwap(grp) for _, grp in work.groupby(work.index.date, sort=False)]
    return pd.concat(parts).sort_index()


def evaluate_orb_breakout_at(
    work: pd.DataFrame,
    idx_pos: int,
    orb_by_date: dict[Any, tuple[float, float]],
    atr_series: pd.Series | None = None,
    vwap_series: pd.Series | None = None,
    vol_sma_series: pd.Series | None = None,
    gap_by_date: dict[Any, float] | None = None,
    start_time: time = time(9, 30),
    end_time: time = time(15, 0),
    tick_size: float = 0.05,
    allowed_direction: str = "BOTH",
    sl_pct: float = 0.005,
    target_pct: float = 0.008,
    require_vwap: bool = False,
    vol_mult: float = 0.0,
    min_gap_pct: float = 0.0,
    **_unused: Any,
) -> dict[str, Any] | None:
    """Check Strategy 09 Opening Range Breakout with optional VWAP/Volume/Gap confluence."""
    if idx_pos < 1 or idx_pos >= len(work):
        return None

    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None
    bar_date = bar_ts.date()
    if work.index[idx_pos - 1].date() != bar_date:
        return None

    orb = orb_by_date.get(bar_date)
    if orb is None:
        return None
    orh, orl = orb

    curr = work.iloc[idx_pos]
    curr_close = float(curr["close"])
    prev_close = float(work.iloc[idx_pos - 1]["close"])
    entry_px = round_to_tick(curr_close, tick_size)
    if entry_px <= 0:
        return None

    if vol_mult > 0:
        v_sma = (
            vol_sma_series
            if vol_sma_series is not None
            else work["volume"].shift(1).rolling(20, min_periods=20).mean()
        )
        avg_vol = float(v_sma.iloc[idx_pos]) if pd.notna(v_sma.iloc[idx_pos]) else 0.0
        if avg_vol <= 0 or float(curr["volume"]) < vol_mult * avg_vol:
            return None

    vwap_val = curr_close
    if require_vwap:
        v_series = vwap_series if vwap_series is not None else compute_multi_session_vwap(work)
        raw_vw = v_series.iloc[idx_pos]
        if pd.isna(raw_vw):
            return None
        vwap_val = float(raw_vw)

    gap_val = 0.0
    has_gap = True
    if min_gap_pct > 0:
        g_map = gap_by_date if gap_by_date is not None else compute_session_open_gaps(work)
        if bar_date not in g_map:
            has_gap = False
        else:
            gap_val = g_map[bar_date]
    if not has_gap:
        return None

    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    latest_atr = float(atr_vals.iloc[idx_pos])

    if (
        allowed_direction in ("BUY", "BOTH")
        and curr_close > orh
        and prev_close <= orh
        and (not require_vwap or curr_close > vwap_val)
        and gap_val >= min_gap_pct
    ):
        stop_loss = round_to_tick(entry_px * (1.0 - sl_pct), tick_size)
        target_px = round_to_tick(entry_px * (1.0 + target_pct), tick_size)
        return _build_trade_hit("BUY", entry_px, stop_loss, target_px, latest_atr)

    if (
        allowed_direction in ("SELL", "BOTH")
        and curr_close < orl
        and prev_close >= orl
        and (not require_vwap or curr_close < vwap_val)
        and (-gap_val) >= min_gap_pct
    ):
        stop_loss = round_to_tick(entry_px * (1.0 + sl_pct), tick_size)
        target_px = round_to_tick(entry_px * (1.0 - target_pct), tick_size)
        if target_px > 0:
            return _build_trade_hit("SELL", entry_px, stop_loss, target_px, latest_atr)

    return None


def compute_rvol_tod_series(work: pd.DataFrame, lookback_days: int = 10) -> pd.Series:
    """Compute strictly causal intraday Relative Volume vs same time-of-day history."""
    if work.empty:
        return pd.Series(dtype=float)
    dates = work.index.date
    min_hist = 3 if len(set(dates)) >= 4 else 1
    cum_vol = pd.concat([grp["volume"].cumsum() for _, grp in work.groupby(dates, sort=False)]).sort_index()
    tod_avg = cum_vol.groupby(work.index.time).transform(
        lambda s: s.shift(1).rolling(lookback_days, min_periods=min_hist).mean()
    )
    return (cum_vol / tod_avg.replace(0.0, np.nan)).fillna(0.0)


def score_rvol_price_action_probability(
    direction: str,
    rvol_tod: float,
    rvol_20: float,
    gap: float,
    body_ratio: float,
    close_pos: float,
    vwap_dist_pct: float,
    st_dir: int,
    ema_aligned: bool,
) -> float:
    """Compute calibrated 20..90% win probability from volume shock & price action."""
    prob = 48.0
    if rvol_tod >= 2.0:
        prob += 6.0
    elif rvol_tod >= 1.7:
        prob += 4.0
    if rvol_20 >= 2.0:
        prob += 4.0
    elif rvol_20 >= 1.5:
        prob += 2.0

    dir_gap = gap if direction == "BUY" else -gap
    if dir_gap >= 0.003:
        prob += 14.0
    elif dir_gap >= 0.0015:
        prob += 9.0
    elif dir_gap < -0.002:
        prob -= 10.0

    if body_ratio >= 0.55:
        prob += 4.0
    if (direction == "BUY" and close_pos >= 0.70) or (direction == "SELL" and close_pos <= 0.30):
        prob += 4.0
    if (direction == "BUY" and st_dir == 1) or (direction == "SELL" and st_dir == -1):
        prob += 3.0
    if ema_aligned:
        prob += 3.0
    if abs(vwap_dist_pct) > 0.015:
        prob -= 6.0

    return round(max(20.0, min(90.0, prob)), 1)


def evaluate_rvol_probability_at(
    work: pd.DataFrame,
    idx_pos: int,
    orb_by_date: dict[Any, tuple[float, float]],
    rvol_tod_series: pd.Series | None = None,
    vwap_series: pd.Series | None = None,
    vol_sma_series: pd.Series | None = None,
    ema20_series: pd.Series | None = None,
    st_dir_series: pd.Series | None = None,
    atr_series: pd.Series | None = None,
    gap_by_date: dict[Any, float] | None = None,
    start_time: time = time(9, 30),
    end_time: time = time(11, 30),
    tick_size: float = 0.05,
    allowed_direction: str = "BOTH",
    min_rvol_tod: float = 1.5,
    min_rvol_20: float = 1.2,
    min_probability: float = 55.0,
    sl_pct: float = 0.008,
    target_pct: float = 0.016,
    **_unused: Any,
) -> dict[str, Any] | None:
    """Screen by Relative Volume (RVOL), confirm ORB+VWAP Price Action, and score probability."""
    if idx_pos < 20 or idx_pos >= len(work):
        return None
    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None
    bar_date = bar_ts.date()
    if work.index[idx_pos - 1].date() != bar_date:
        return None

    orb = orb_by_date.get(bar_date)
    if orb is None:
        return None
    orh, orl = orb

    r_tod_s = rvol_tod_series if rvol_tod_series is not None else compute_rvol_tod_series(work)
    r_tod = float(r_tod_s.iloc[idx_pos])
    if r_tod < min_rvol_tod:
        return None

    v_sma_s = vol_sma_series if vol_sma_series is not None else work["volume"].shift(1).rolling(20, min_periods=10).mean()
    avg_v20 = float(v_sma_s.iloc[idx_pos]) if pd.notna(v_sma_s.iloc[idx_pos]) else 0.0
    if avg_v20 <= 0:
        return None
    curr = work.iloc[idx_pos]
    r_20 = float(curr["volume"]) / avg_v20
    if r_20 < min_rvol_20:
        return None

    vwap_s = vwap_series if vwap_series is not None else compute_multi_session_vwap(work)
    raw_vw = vwap_s.iloc[idx_pos]
    if pd.isna(raw_vw) or float(raw_vw) <= 0:
        return None
    vw = float(raw_vw)

    curr_close = float(curr["close"])
    curr_open = float(curr["open"])
    prev_close = float(work.iloc[idx_pos - 1]["close"])

    direction: str | None = None
    if allowed_direction in ("BUY", "BOTH") and curr_close > orh and prev_close <= orh and curr_close > vw and curr_close > curr_open:
        direction = "BUY"
    elif allowed_direction in ("SELL", "BOTH") and curr_close < orl and prev_close >= orl and curr_close < vw and curr_close < curr_open:
        direction = "SELL"
    if direction is None:
        return None

    hi_lo = float(curr["high"]) - float(curr["low"])
    body_ratio = abs(curr_close - curr_open) / hi_lo if hi_lo > 0 else 0.0
    close_pos = (curr_close - float(curr["low"])) / hi_lo if hi_lo > 0 else 0.5
    ema_s = ema20_series if ema20_series is not None else work["close"].ewm(span=20, adjust=False).mean()
    st_s = st_dir_series if st_dir_series is not None else _compute_supertrend_dir(work, period=10, multiplier=3.0)
    g_map = gap_by_date if gap_by_date is not None else compute_session_open_gaps(work)
    ema_val = float(ema_s.iloc[idx_pos]) if pd.notna(ema_s.iloc[idx_pos]) else curr_close

    prob = score_rvol_price_action_probability(
        direction=direction,
        rvol_tod=r_tod,
        rvol_20=r_20,
        gap=g_map.get(bar_date, 0.0),
        body_ratio=body_ratio,
        close_pos=close_pos,
        vwap_dist_pct=abs(curr_close - vw) / vw,
        st_dir=int(st_s.iloc[idx_pos]),
        ema_aligned=(curr_close > ema_val) if direction == "BUY" else (curr_close < ema_val),
    )
    if prob < min_probability:
        return None

    entry_px = round_to_tick(curr_close, tick_size)
    if entry_px <= 0:
        return None
    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    latest_atr = float(atr_vals.iloc[idx_pos])

    if direction == "BUY":
        stop_loss = round_to_tick(entry_px * (1.0 - sl_pct), tick_size)
        target_px = round_to_tick(entry_px * (1.0 + target_pct), tick_size)
    else:
        stop_loss = round_to_tick(entry_px * (1.0 + sl_pct), tick_size)
        target_px = round_to_tick(entry_px * (1.0 - target_pct), tick_size)
        if target_px <= 0:
            return None

    hit = _build_trade_hit(direction, entry_px, stop_loss, target_px, latest_atr)
    hit["probability"] = prob
    hit["rvol"] = round(r_tod, 2)
    return hit


def _compute_1h_ema_bias_series(work: pd.DataFrame) -> pd.Series:
    """Return causal 1H bias (+1 bull, -1 bear, 0 neutral) forward-filled onto work index."""
    if len(work) < 12:
        return pd.Series(0, index=work.index, dtype=int)
    df1h = resample_ohlcv(work, "1h")
    if df1h.empty:
        return pd.Series(0, index=work.index, dtype=int)
    ema10 = df1h["close"].ewm(span=10, adjust=False).mean()
    bias_1h = pd.Series(np.where(df1h["close"] > ema10, 1, np.where(df1h["close"] < ema10, -1, 0)), index=df1h.index)
    return bias_1h.shift(1).reindex(work.index, method="ffill").fillna(0).astype(int)


def evaluate_smc_sweep_choch_at(
    work: pd.DataFrame,
    idx_pos: int,
    pdhl_by_date: dict[Any, tuple[float, float]],
    rvol_tod_series: pd.Series | None = None,
    vwap_series: pd.Series | None = None,
    atr_series: pd.Series | None = None,
    cdh_series: pd.Series | None = None,
    cdl_series: pd.Series | None = None,
    h1_bias_series: pd.Series | None = None,
    start_time: time = time(9, 30),
    end_time: time = time(13, 0),
    tick_size: float = 0.05,
    allowed_direction: str = "BOTH",
    min_rvol_tod: float = 1.3,
    rr_ratio: float = 2.0,
    require_vwap: bool = True,
    max_sweep_age: int = 5,
    include_cdhl: bool = False,
    require_1h_htf: bool = False,
    min_sl_pct: float = 0.0040,
    max_sl_pct: float = 0.010,
    min_swing_bars: int = 2,
    **_unused: Any,
) -> dict[str, Any] | None:
    """Check SMC/ICT Liquidity Sweep (PDH/PDL and/or CDH/CDL) -> Displacement MSS/CHoCH."""
    if idx_pos < 6 or idx_pos >= len(work):
        return None
    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None
    bar_date = bar_ts.date()
    if work.index[idx_pos - 1].date() != bar_date:
        return None

    levels = pdhl_by_date.get(bar_date)
    if levels is None:
        return None
    pdh, pdl = levels

    r_tod_s = rvol_tod_series if rvol_tod_series is not None else compute_rvol_tod_series(work)
    r_tod = float(r_tod_s.iloc[idx_pos])
    if r_tod < min_rvol_tod:
        return None

    vwap_s = vwap_series if vwap_series is not None else compute_multi_session_vwap(work)
    raw_vw = vwap_s.iloc[idx_pos]
    if require_vwap and (pd.isna(raw_vw) or float(raw_vw) <= 0):
        return None
    vw = float(raw_vw) if pd.notna(raw_vw) else 0.0

    cdh_arr: np.ndarray | None = None
    cdl_arr: np.ndarray | None = None
    if include_cdhl:
        if cdh_series is not None and cdl_series is not None:
            cdh_s, cdl_s = cdh_series, cdl_series
        else:
            cdh_s, cdl_s = compute_cdh_cdl_levels(work)
        if pd.isna(cdh_s.iloc[idx_pos]) or pd.isna(cdl_s.iloc[idx_pos]):
            return None
        cdh_arr = cdh_s.to_numpy()
        cdl_arr = cdl_s.to_numpy()

    h1_arr: np.ndarray | None = None
    if require_1h_htf:
        h1_s = h1_bias_series if h1_bias_series is not None else _compute_1h_ema_bias_series(work)
        h1_arr = h1_s.to_numpy()

    curr = work.iloc[idx_pos]
    c = float(curr["close"])
    o = float(curr["open"])
    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    at = float(atr_vals.iloc[idx_pos])
    if not np.isfinite(at) or at <= 0:
        return None

    highs = work["high"].to_numpy()
    lows = work["low"].to_numpy()
    closes = work["close"].to_numpy()
    dates = work.index.date
    times = work.index.time

    # Replay today's bars up to idx_pos to maintain exact causal sweep -> MSS/CHoCH state.
    day_start = idx_pos
    while day_start > 0 and dates[day_start - 1] == bar_date:
        day_start -= 1

    sweep_idx: int | None = None
    sweep_dir: str | None = None
    sweep_ext = 0.0
    sweep_ref = 0.0

    for k in range(day_start + 1, idx_pos):
        if not (start_time <= times[k] < end_time):
            continue
        if sweep_idx is not None:
            if (k - sweep_idx) > max_sweep_age or (sweep_dir == "BUY" and lows[k] < sweep_ext) or (sweep_dir == "SELL" and highs[k] > sweep_ext):
                sweep_idx = None
                sweep_dir = None

        if k - day_start >= min_swing_bars:
            win_start = max(day_start, k - 4)
            ssl_hit = lows[k] < pdl <= closes[k]
            bsl_hit = highs[k] > pdh >= closes[k]
            if include_cdhl and cdh_arr is not None and cdl_arr is not None:
                if not np.isnan(cdl_arr[k]):
                    ssl_hit = ssl_hit or (lows[k] < cdl_arr[k] <= closes[k])
                if not np.isnan(cdh_arr[k]):
                    bsl_hit = bsl_hit or (highs[k] > cdh_arr[k] >= closes[k])

            if include_cdhl and ssl_hit and bsl_hit:
                continue
            if allowed_direction in ("BUY", "BOTH") and ssl_hit:
                sweep_idx = k
                sweep_dir = "BUY"
                sweep_ext = float(lows[k])
                sweep_ref = float(np.max(highs[win_start:k]))
            elif allowed_direction in ("SELL", "BOTH") and bsl_hit:
                sweep_idx = k
                sweep_dir = "SELL"
                sweep_ext = float(highs[k])
                sweep_ref = float(np.min(lows[win_start:k]))

    if sweep_idx is None or sweep_dir is None:
        return None
    if (idx_pos - sweep_idx) > max_sweep_age or (sweep_dir == "BUY" and lows[idx_pos] < sweep_ext) or (sweep_dir == "SELL" and highs[idx_pos] > sweep_ext):
        return None
    if require_1h_htf and h1_arr is not None:
        if sweep_dir == "BUY" and int(h1_arr[idx_pos]) != 1:
            return None
        if sweep_dir == "SELL" and int(h1_arr[idx_pos]) != -1:
            return None

    direction: str | None = None
    if sweep_dir == "BUY" and c > sweep_ref and c > o and (not require_vwap or c > vw):
        direction = "BUY"
    elif sweep_dir == "SELL" and c < sweep_ref and c < o and (not require_vwap or c < vw):
        direction = "SELL"

    if direction is None:
        return None

    ep = round_to_tick(c, tick_size)
    if ep <= 0:
        return None
    if direction == "BUY":
        sl = round_to_tick(sweep_ext - 0.1 * at, tick_size)
        rk = ep - sl
        if rk < 0.002 * ep:
            return None
        floor_risk = round_to_tick(ep * min_sl_pct, tick_size) if min_sl_pct > 0 else 0.0
        if floor_risk > rk:
            rk = floor_risk
            sl = round_to_tick(ep - rk, tick_size)
        tg = round_to_tick(ep + rr_ratio * rk, tick_size)
    else:
        sl = round_to_tick(sweep_ext + 0.1 * at, tick_size)
        rk = sl - ep
        if rk < 0.002 * ep:
            return None
        floor_risk = round_to_tick(ep * min_sl_pct, tick_size) if min_sl_pct > 0 else 0.0
        if floor_risk > rk:
            rk = floor_risk
            sl = round_to_tick(ep + rk, tick_size)
        tg = round_to_tick(ep - rr_ratio * rk, tick_size)
    if tg <= 0 or rk <= 0 or rk > max_sl_pct * ep:
        return None

    hit = _build_trade_hit(direction, ep, sl, tg, at)
    hit["rvol"] = round(r_tod, 2)
    hit["smc_context"] = summarize_smc_context(work, sweep_idx, idx_pos, direction)
    return hit


def evaluate_smc_eqhl_ob_fvg_at(
    work: pd.DataFrame,
    idx_pos: int,
    rvol_tod_series: pd.Series | None = None,
    vwap_series: pd.Series | None = None,
    atr_series: pd.Series | None = None,
    h1_bias_series: pd.Series | None = None,
    start_time: time = time(9, 45),
    end_time: time = time(14, 30),
    tick_size: float = 0.05,
    allowed_direction: str = "BOTH",
    min_rvol_tod: float = 1.2,
    rr_ratio: float = 2.0,
    min_body_ratio: float = 0.50,
    min_sl_pct: float = 0.0045,
    max_sl_pct: float = 0.012,
    tolerance_pct: float = 0.0012,
    **_unused: Any,
) -> dict[str, Any] | None:
    """Evaluate SMC Equal Highs/Lows (EQH/EQL) Liquidity Sweep + OB/FVG & 1H HTF Rejection."""
    if idx_pos < 25 or idx_pos >= len(work):
        return None
    bar_ts = work.index[idx_pos].to_pydatetime()
    if not (start_time <= bar_ts.time() < end_time):
        return None
    bar_date = bar_ts.date()
    if work.index[idx_pos - 1].date() != bar_date:
        return None

    r_tod_s = rvol_tod_series if rvol_tod_series is not None else compute_rvol_tod_series(work)
    r_tod = float(r_tod_s.iloc[idx_pos])
    if r_tod < min_rvol_tod:
        return None

    vwap_s = vwap_series if vwap_series is not None else compute_multi_session_vwap(work)
    raw_vw = vwap_s.iloc[idx_pos]
    if pd.isna(raw_vw) or float(raw_vw) <= 0:
        return None
    vw = float(raw_vw)

    atr_vals = atr_series if atr_series is not None else compute_atr(work, period=14)
    at = float(atr_vals.iloc[idx_pos])
    if not np.isfinite(at) or at <= 0:
        return None

    h1_s = h1_bias_series if h1_bias_series is not None else _compute_1h_ema_bias_series(work)
    hb = int(h1_s.iloc[idx_pos])

    dates = work.index.date
    day_start = idx_pos
    while day_start > 0 and dates[day_start - 1] == bar_date:
        day_start -= 1
    if idx_pos - day_start < 10:
        return None

    eq = detect_equal_levels(work.iloc[max(day_start, idx_pos - 24) : idx_pos - 1], lookback=22, tolerance_pct=tolerance_pct)
    curr = work.iloc[idx_pos]
    c = float(curr["close"])
    o = float(curr["open"])
    rng = float(curr["high"]) - float(curr["low"])
    if rng <= 0 or abs(c - o) / rng < min_body_ratio:
        return None

    prev = work.iloc[idx_pos - 1]
    prev_l = float(prev["low"])
    prev_h = float(prev["high"])
    prev_c = float(prev["close"])

    direction: str | None = None
    sweep_ext = 0.0
    pool_label = ""
    if allowed_direction in ("BUY", "BOTH") and eq["EQL"] and hb == 1 and c > o and c > vw and c > prev_h:
        eql = min(eq["EQL"])
        if prev_l < eql <= prev_c:
            direction = "BUY"
            sweep_ext = prev_l
            pool_label = f"EQL {eql:.1f}"
    elif allowed_direction in ("SELL", "BOTH") and eq["EQH"] and hb == -1 and c < o and c < vw and c < prev_l:
        eqh = max(eq["EQH"])
        if prev_h > eqh >= prev_c:
            direction = "SELL"
            sweep_ext = prev_h
            pool_label = f"EQH {eqh:.1f}"

    if direction is None:
        return None

    sub = work.iloc[max(0, idx_pos - 6) : idx_pos + 1]
    matched_fvgs = [g for g in detect_fvgs(sub) if g.direction == direction]
    matched_obs = [b for b in detect_order_blocks(sub) if b.direction == direction]
    if not (matched_fvgs or matched_obs):
        return None

    ep = round_to_tick(c, tick_size)
    if ep <= 0:
        return None
    if direction == "BUY":
        sl = round_to_tick(min(sweep_ext - 0.1 * at, ep - min_sl_pct * ep), tick_size)
        rk = ep - sl
        tg = round_to_tick(ep + rr_ratio * rk, tick_size)
    else:
        sl = round_to_tick(max(sweep_ext + 0.1 * at, ep + min_sl_pct * ep), tick_size)
        rk = sl - ep
        tg = round_to_tick(ep - rr_ratio * rk, tick_size)
    if tg <= 0 or rk < 0.002 * ep or rk > max_sl_pct * ep:
        return None

    zone_tag = f"FVG {matched_fvgs[-1].zone_low:.1f}-{matched_fvgs[-1].zone_high:.1f}" if matched_fvgs else f"OB {matched_obs[-1].zone_low:.1f}-{matched_obs[-1].zone_high:.1f}"
    mtf = compute_mtf_bias(work, as_of_idx=idx_pos)
    hit = _build_trade_hit(direction, ep, sl, tg, at)
    hit["rvol"] = round(r_tod, 2)
    hit["smc_context"] = f"SMC {pool_label} Sweep | {zone_tag} | MTF {mtf['label']}"
    return hit


def evaluate_kb_strategy_latest_bar(
    kb_strategy: KBStrategy,
    candles_5m: pd.DataFrame,
    tick_size: float = 0.05,
    preferred_direction: str | None = None,
    source_timeframe: str = "5m",
) -> dict[str, Any] | None:
    """Evaluate a verified knowledge_base.md strategy on the latest closed candle across timeframes."""
    work = normalize_candles_df(candles_5m)
    if len(work) < 2:
        return None
    target_tf = normalize_timeframe_label(getattr(kb_strategy, "timeframe", "5m"))
    if target_tf in ("15m", "30m", "1h") and normalize_timeframe_label(source_timeframe) in ("1m", "5m"):
        latest_src_ts = work.index[-1].to_pydatetime()
        if not is_timeframe_bar_close(latest_src_ts, target_tf, source_timeframe=source_timeframe):
            return None
        work = resample_ohlcv(work, target_tf)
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

    if kb_strategy.rule_kind == "bullish_flag":
        if preferred_direction == "SELL":
            return None
        return evaluate_bullish_flag_at(
            work,
            idx_pos=len(work) - 1,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
        )

    if kb_strategy.rule_kind == "ema_crossover":
        ema5 = work["close"].ewm(span=5, adjust=False).mean()
        ema20 = work["close"].ewm(span=20, adjust=False).mean()
        allowed_dir = preferred_direction or kb_strategy.direction
        return evaluate_ema_crossover_at(
            work,
            idx_pos=len(work) - 1,
            ema5=ema5,
            ema20=ema20,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            allowed_direction=allowed_dir,
        )

    if kb_strategy.rule_kind in ("prb_breakout", "nr7_prb"):
        pdhl = compute_previous_day_hl(work)
        nr7 = compute_nr7_dates(work) if kb_strategy.rule_kind == "nr7_prb" else None
        allowed_dir = preferred_direction or kb_strategy.direction
        return evaluate_prb_breakout_at(
            work,
            idx_pos=len(work) - 1,
            pdhl_by_date=pdhl,
            nr7_dates=nr7,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            allowed_direction=allowed_dir,
        )

    if kb_strategy.rule_kind == "orb_breakout":
        orb_levels = compute_opening_ranges(work)
        allowed_dir = preferred_direction or kb_strategy.direction
        return evaluate_orb_breakout_at(
            work,
            idx_pos=len(work) - 1,
            orb_by_date=orb_levels,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            allowed_direction=allowed_dir,
            **kb_strategy.params,
        )

    if kb_strategy.rule_kind == "rvol_probability":
        orb_levels = compute_opening_ranges(work)
        allowed_dir = preferred_direction or kb_strategy.direction
        return evaluate_rvol_probability_at(
            work,
            idx_pos=len(work) - 1,
            orb_by_date=orb_levels,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            allowed_direction=allowed_dir,
            **kb_strategy.params,
        )

    if kb_strategy.rule_kind == "smc_eqhl_ob_fvg":
        allowed_dir = preferred_direction or kb_strategy.direction
        return evaluate_smc_eqhl_ob_fvg_at(
            work,
            idx_pos=len(work) - 1,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            allowed_direction=allowed_dir,
            **kb_strategy.params,
        )

    if kb_strategy.rule_kind in ("smc_liquidity_sweep", "ict_external_liquidity"):
        pdhl = compute_previous_day_hl(work)
        allowed_dir = preferred_direction or kb_strategy.direction
        return evaluate_smc_sweep_choch_at(
            work,
            idx_pos=len(work) - 1,
            pdhl_by_date=pdhl,
            start_time=kb_strategy.start_time_ist,
            end_time=kb_strategy.end_time_ist,
            tick_size=tick_size,
            allowed_direction=allowed_dir,
            **kb_strategy.params,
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


def _run_bar_evaluator_backtest(
    symbol: str,
    work: pd.DataFrame,
    start_idx: int,
    eval_fn: Any,
    slippage_tax_pct: float,
    one_per_day: bool = False,
) -> list[SimulatedTrade]:
    trades: list[SimulatedTrade] = []
    n = len(work)
    i = start_idx
    last_trade_date: Any = None
    while i < n:
        if one_per_day and work.index[i].date() == last_trade_date:
            i += 1
            continue
        hit = eval_fn(i)
        if hit is None:
            i += 1
            continue
        res = _simulate_forward_exit(symbol, work, i, hit, slippage_tax_pct)
        if res is None:
            break
        trade, exit_idx = res
        trades.append(trade)
        last_trade_date = work.index[i].date()
        i = exit_idx + 1
    return trades


def _backtest_rule_kind_symbol(
    symbol: str,
    df_5m: pd.DataFrame,
    kb_strategy: KBStrategy,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> list[SimulatedTrade]:
    work = normalize_candles_df(df_5m)
    if len(work) < 25:
        return []
    atr_series = compute_atr(work, period=14)
    kind = kb_strategy.rule_kind

    if kind == "bullish_flag":
        return _run_bar_evaluator_backtest(
            symbol,
            work,
            11,
            lambda idx: evaluate_bullish_flag_at(
                work, idx_pos=idx, atr_series=atr_series,
                start_time=kb_strategy.start_time_ist, end_time=kb_strategy.end_time_ist,
            ),
            slippage_tax_pct,
        )
    if kind == "ema_crossover":
        ema5 = work["close"].ewm(span=5, adjust=False).mean()
        ema20 = work["close"].ewm(span=20, adjust=False).mean()
        return _run_bar_evaluator_backtest(
            symbol,
            work,
            20,
            lambda idx: evaluate_ema_crossover_at(
                work, idx_pos=idx, ema5=ema5, ema20=ema20, atr_series=atr_series,
                start_time=kb_strategy.start_time_ist, end_time=kb_strategy.end_time_ist,
                allowed_direction=kb_strategy.direction,
            ),
            slippage_tax_pct,
        )
    if kind in ("prb_breakout", "nr7_prb"):
        pdhl = compute_previous_day_hl(work)
        nr7 = compute_nr7_dates(work) if kind == "nr7_prb" else None
        if not pdhl or (kind == "nr7_prb" and not nr7):
            return []
        return _run_bar_evaluator_backtest(
            symbol,
            work,
            1,
            lambda idx: evaluate_prb_breakout_at(
                work, idx_pos=idx, pdhl_by_date=pdhl, atr_series=atr_series, nr7_dates=nr7,
                start_time=kb_strategy.start_time_ist, end_time=kb_strategy.end_time_ist,
                allowed_direction=kb_strategy.direction,
            ),
            slippage_tax_pct,
        )
    if kind == "orb_breakout":
        orb_levels = compute_opening_ranges(work)
        if not orb_levels:
            return []
        vwap_s = compute_multi_session_vwap(work) if kb_strategy.params.get("require_vwap") else None
        vol_sma = work["volume"].shift(1).rolling(20, min_periods=20).mean() if kb_strategy.params.get("vol_mult", 0.0) > 0 else None
        gap_map = compute_session_open_gaps(work) if kb_strategy.params.get("min_gap_pct", 0.0) > 0 else None
        return _run_bar_evaluator_backtest(
            symbol,
            work,
            1,
            lambda idx: evaluate_orb_breakout_at(
                work,
                idx_pos=idx,
                orb_by_date=orb_levels,
                atr_series=atr_series,
                vwap_series=vwap_s,
                vol_sma_series=vol_sma,
                gap_by_date=gap_map,
                start_time=kb_strategy.start_time_ist,
                end_time=kb_strategy.end_time_ist,
                allowed_direction=kb_strategy.direction,
                **kb_strategy.params,
            ),
            slippage_tax_pct,
            one_per_day=bool(kb_strategy.params.get("one_per_day", False)),
        )
    if kind == "rvol_probability":
        orb_levels = compute_opening_ranges(work)
        if not orb_levels:
            return []
        rvol_tod_s = compute_rvol_tod_series(work)
        vwap_s = compute_multi_session_vwap(work)
        vol_sma = work["volume"].shift(1).rolling(20, min_periods=10).mean()
        ema20_s = work["close"].ewm(span=20, adjust=False).mean()
        st_dir_s = _compute_supertrend_dir(work, period=10, multiplier=3.0)
        gap_map = compute_session_open_gaps(work)
        return _run_bar_evaluator_backtest(
            symbol,
            work,
            21,
            lambda idx: evaluate_rvol_probability_at(
                work,
                idx_pos=idx,
                orb_by_date=orb_levels,
                rvol_tod_series=rvol_tod_s,
                vwap_series=vwap_s,
                vol_sma_series=vol_sma,
                ema20_series=ema20_s,
                st_dir_series=st_dir_s,
                atr_series=atr_series,
                gap_by_date=gap_map,
                start_time=kb_strategy.start_time_ist,
                end_time=kb_strategy.end_time_ist,
                allowed_direction=kb_strategy.direction,
                **kb_strategy.params,
            ),
            slippage_tax_pct,
            one_per_day=bool(kb_strategy.params.get("one_per_day", True)),
        )
    if kind == "smc_eqhl_ob_fvg":
        rvol_tod_s = compute_rvol_tod_series(work)
        vwap_s = compute_multi_session_vwap(work)
        h1_s = _compute_1h_ema_bias_series(work)
        return _run_bar_evaluator_backtest(
            symbol,
            work,
            25,
            lambda idx: evaluate_smc_eqhl_ob_fvg_at(
                work,
                idx_pos=idx,
                rvol_tod_series=rvol_tod_s,
                vwap_series=vwap_s,
                atr_series=atr_series,
                h1_bias_series=h1_s,
                start_time=kb_strategy.start_time_ist,
                end_time=kb_strategy.end_time_ist,
                allowed_direction=kb_strategy.direction,
                **kb_strategy.params,
            ),
            slippage_tax_pct,
            one_per_day=bool(kb_strategy.params.get("one_per_day", True)),
        )
    if kind in ("smc_liquidity_sweep", "ict_external_liquidity"):
        pdhl = compute_previous_day_hl(work)
        if not pdhl:
            return []
        rvol_tod_s = compute_rvol_tod_series(work)
        vwap_s = compute_multi_session_vwap(work)
        cdh_s, cdl_s = compute_cdh_cdl_levels(work) if kb_strategy.params.get("include_cdhl") else (None, None)
        h1_s = _compute_1h_ema_bias_series(work) if kb_strategy.params.get("require_1h_htf") else None
        return _run_bar_evaluator_backtest(
            symbol,
            work,
            6,
            lambda idx: evaluate_smc_sweep_choch_at(
                work,
                idx_pos=idx,
                pdhl_by_date=pdhl,
                rvol_tod_series=rvol_tod_s,
                vwap_series=vwap_s,
                atr_series=atr_series,
                cdh_series=cdh_s,
                cdl_series=cdl_s,
                h1_bias_series=h1_s,
                start_time=kb_strategy.start_time_ist,
                end_time=kb_strategy.end_time_ist,
                allowed_direction=kb_strategy.direction,
                **kb_strategy.params,
            ),
            slippage_tax_pct,
            one_per_day=bool(kb_strategy.params.get("one_per_day", True)),
        )
    return []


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


def _compute_profit_metrics(
    returns_pct: list[float],
) -> tuple[float, float, float]:
    """Return (win_rate_pct, profit_factor, net_pnl_pct) for a list of trade returns."""
    n = len(returns_pct)
    if n == 0:
        return 0.0, 0.0, 0.0
    wins = sum(1 for r in returns_pct if r > 0)
    win_rate = round((wins / n) * 100.0, 2)
    gross_profit = sum(r for r in returns_pct if r > 0)
    gross_loss = abs(sum(r for r in returns_pct if r < 0))
    if gross_loss > 0:
        pf = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        pf = 99.99
    else:
        pf = 0.0
    return win_rate, pf, round(sum(returns_pct), 2)


def evaluate_walk_forward_and_stress(
    trades: list[SimulatedTrade],
    train_ratio: float = 0.70,
) -> tuple[float, float, float, float]:
    """Compute chronological IS (70%) PF, OOS (30%) PF & WR, and 2x-slippage stress PF."""
    if not trades:
        return 0.0, 0.0, 0.0, 0.0
    ordered = sorted(trades, key=lambda t: (t.date_ist, t.entry_time))
    stress_returns = [
        ((t.gross_pnl_per_share - 2.0 * t.cost_per_share) / t.entry_price) * 100.0
        if t.entry_price > 0
        else 0.0
        for t in ordered
    ]
    _, stress_pf, _ = _compute_profit_metrics(stress_returns)

    split_idx = int(len(ordered) * train_ratio)
    if len(ordered) < 10 or split_idx < 5 or (len(ordered) - split_idx) < 3:
        all_wr, all_pf, _ = _compute_profit_metrics([t.net_return_pct for t in ordered])
        return all_pf, all_pf, all_wr, stress_pf

    _, is_pf, _ = _compute_profit_metrics([t.net_return_pct for t in ordered[:split_idx]])
    oos_wr, oos_pf, _ = _compute_profit_metrics([t.net_return_pct for t in ordered[split_idx:]])
    return is_pf, oos_pf, oos_wr, stress_pf


def backtest_kb_strategy(
    kb_strategy: KBStrategy,
    historical_data: dict[str, pd.DataFrame],
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
    min_profit_factor: float = SILENT_MIN_PROFIT_FACTOR,
    min_tuning_profit_factor: float = SILENT_TUNING_MIN_PROFIT_FACTOR,
    min_win_rate_pct: float = SILENT_MIN_WIN_RATE_PCT,
    min_trades: int = SILENT_MIN_TRADES,
    require_walk_forward: bool = False,
    require_stress_pass: bool = False,
    min_stress_pf: float = 1.15,
) -> SilentTestResult:
    """Evaluate a KBStrategy across historical 5m candles and assign 3-tier status."""
    all_trades: list[SimulatedTrade] = []
    tested_symbols: list[str] = []

    target_tf = normalize_timeframe_label(getattr(kb_strategy, "timeframe", "5m"))
    for sym, df_5m in historical_data.items():
        if df_5m is None or df_5m.empty:
            continue
        tested_symbols.append(sym)
        df_run = resample_ohlcv(normalize_candles_df(df_5m), target_tf) if target_tf in ("15m", "30m", "1h") else df_5m
        if kb_strategy.rule_kind == "double_inverted_hammer":
            all_trades.extend(
                _backtest_double_inverted_hammer_symbol(
                    sym, df_run, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "frvp_fakeout":
            all_trades.extend(
                _backtest_frvp_symbol(
                    sym, df_run, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "bos_ote_retracement":
            all_trades.extend(
                _backtest_bos_ote_symbol(
                    sym, df_run, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "byr_momentum_breakout":
            all_trades.extend(
                _backtest_byr_momentum_symbol(
                    sym, df_run, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "first_1h_wick_rejection":
            all_trades.extend(
                _backtest_first_1h_wick_symbol(
                    sym, df_run, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind in ("bullish_flag", "ema_crossover", "prb_breakout", "orb_breakout", "nr7_prb", "rvol_probability", "smc_eqhl_ob_fvg", "smc_liquidity_sweep", "ict_external_liquidity"):
            all_trades.extend(
                _backtest_rule_kind_symbol(
                    sym, df_run, kb_strategy, slippage_tax_pct=slippage_tax_pct
                )
            )
        elif kb_strategy.rule_kind == "json_dsl" and kb_strategy.dsl_dict:
            all_trades.extend(
                backtest_symbol(sym, df_run, kb_strategy.dsl_dict, slippage_tax_pct=slippage_tax_pct)
            )

    total_trades = len(all_trades)
    wins = sum(1 for t in all_trades if t.net_pnl_per_share > 0)
    losses = sum(1 for t in all_trades if t.net_pnl_per_share <= 0)
    win_rate_pct, profit_factor, net_pnl_pct = _compute_profit_metrics(
        [t.net_return_pct for t in all_trades]
    )
    max_dd_pct = _compute_max_drawdown_pct(all_trades)
    is_pf, oos_pf, oos_wr, stress_pf = evaluate_walk_forward_and_stress(all_trades)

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
        wf_ok = (not require_walk_forward) or (is_pf >= min_profit_factor and oos_pf >= min_profit_factor)
        stress_ok = (not require_stress_pass) or (stress_pf >= min_stress_pf)
        if wf_ok and stress_ok:
            new_status = "VERIFIED"
        else:
            if not wf_ok:
                reasons.append(
                    f"walk-forward failed (IS PF={is_pf:.2f}, OOS PF={oos_pf:.2f} < {min_profit_factor:.2f})"
                )
            if not stress_ok:
                reasons.append(
                    f"2x slippage stress failed (stress PF={stress_pf:.2f} < {min_stress_pf:.2f})"
                )
            new_status = "NEEDS_TUNING"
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
        is_profit_factor=is_pf,
        oos_profit_factor=oos_pf,
        oos_win_rate_pct=oos_wr,
        stress_profit_factor=stress_pf,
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
    offline: bool = False,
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

    client = None if offline else (api if api is not None else _get_silent_shoonya_client())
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
    lookback_days: int = 120,
    use_cache: bool = True,
    api: Any = None,
    historical_data: dict[str, pd.DataFrame] | None = None,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
    max_symbols: int = 50,
    offline: bool = False,
    min_trades: int = SILENT_MIN_TRADES,
    require_walk_forward: bool = False,
    require_stress_pass: bool = False,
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
                offline=offline,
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
            min_trades=min_trades,
            require_walk_forward=require_walk_forward,
            require_stress_pass=require_stress_pass,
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
    parser.add_argument("--lookback-days", type=int, default=120, help="Lookback calendar days for 5m history")
    parser.add_argument("--max-symbols", type=int, default=50, help="Number of Nifty 50 symbols to test (30-50)")
    parser.add_argument("--min-trades", type=int, default=SILENT_MIN_TRADES, help="Minimum trades required to verify")
    parser.add_argument("--walk-forward", action="store_true", help="Enforce 70/30 IS/OOS walk-forward PF pass")
    parser.add_argument("--stress-test", action="store_true", help="Enforce 2x slippage/cost stress PF >= 1.15")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached 5m CSVs and fetch fresh from Shoonya")
    parser.add_argument("--offline", action="store_true", help="Only use cached data/historical CSVs (no broker network calls)")
    args = parser.parse_args()

    results = run_silent_tests(
        kb_path=args.kb,
        watchlist_path=args.watchlist,
        rejected_log_path=args.rejected_log,
        cache_dir=args.cache_dir,
        lookback_days=args.lookback_days,
        use_cache=not args.no_cache,
        max_symbols=args.max_symbols,
        offline=args.offline,
        min_trades=args.min_trades,
        require_walk_forward=args.walk_forward,
        require_stress_pass=args.stress_test,
    )
    if not results:
        print("No Status: TESTING strategies evaluated.")
        return

    for res in results:
        print(
            f"[{res.new_status}] {res.strategy_name} | Stocks={len(res.symbols)} | "
            f"Trades={res.total_trades} | WR={res.win_rate_pct:.1f}% | "
            f"PF={res.profit_factor:.2f} | OOS_PF={res.oos_profit_factor:.2f} | "
            f"Stress2x_PF={res.stress_profit_factor:.2f} | MaxDD={res.max_drawdown_pct:.2f}%"
        )


if __name__ == "__main__":
    _main()
