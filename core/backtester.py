"""Knowledge Base Phase B: Shoonya 5-min Historical Backtester & Verification Gate.

Tests structured JSON strategy drafts on Shoonya 5-minute historical NSE equity
data with a 0.08% slippage/tax deduction per trade.

Automatically promotes strategies passing ALL thresholds:
  - Profit Factor >= 1.3
  - Win Rate >= 43.0% (1:2 R:R)
  - Total Trades >= 50
Promoted strategies move to knowledge_base/verified_strategies/ and are logged
in knowledge_base/registry.json. Failed drafts are deleted and logged to
knowledge_base/rejected_log.csv.

Read-only historical simulation only; never places orders.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import IST, MARKET_OPEN_TIME, SIGNAL_CUTOFF_TIME
from core.risk_manager import round_to_tick
from core.shoonya_auth import ShoonyaAuthManager, ShoonyaConfig, resolve_nse_equity_tokens
from core.shoonya_feed import parse_shoonya_tpseries
from core.strategy import compute_atr, compute_ema, compute_session_vwap, normalize_candles_df

logger = logging.getLogger(__name__)

DEFAULT_DRAFTS_DIR = Path("knowledge_base/drafts")
DEFAULT_VERIFIED_DIR = Path("knowledge_base/verified_strategies")
DEFAULT_REGISTRY_PATH = Path("knowledge_base/registry.json")
DEFAULT_REJECTED_LOG_PATH = Path("knowledge_base/rejected_log.csv")
DEFAULT_CACHE_DIR = Path("data/backtest_cache")

# Promotion gate thresholds
MIN_PROFIT_FACTOR = 1.3
MIN_WIN_RATE_PCT = 43.0
MIN_TRADES = 50
DEFAULT_SLIPPAGE_TAX_PCT = 0.0008  # 0.08% total slippage + STT/tax/charges deduction

DEFAULT_NSE_UNIVERSE = (
    "RELIANCE",
    "TCS",
    "INFY",
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "LT",
    "AXISBANK",
    "KOTAKBANK",
    "TATAMOTORS",
    "BHARTIARTL",
    "ITC",
    "BAJFINANCE",
    "SUNPHARMA",
    "MARUTI",
)

REJECTED_CSV_HEADER = [
    "timestamp_ist",
    "strategy_id",
    "strategy_name",
    "source_file",
    "total_trades",
    "win_rate_pct",
    "profit_factor",
    "net_pnl_pct",
    "rejection_reasons",
]


@dataclass(frozen=True)
class SimulatedTrade:
    """Single closed trade produced during 5-minute historical backtest."""

    symbol: str
    direction: str
    date_ist: str
    entry_time: str
    exit_time: str
    entry_price: float
    stop_loss: float
    target_price: float
    exit_price: float
    outcome: str  # "TARGET_HIT", "SL_HIT", "EXPIRED_EOD"
    gross_pnl_per_share: float
    cost_per_share: float
    net_pnl_per_share: float
    net_return_pct: float
    r_multiple: float


@dataclass(frozen=True)
class BacktestReport:
    """Aggregated backtest statistics and promotion outcome for a strategy draft."""

    strategy_id: str
    strategy_name: str
    source_file: str
    symbols_tested: int
    total_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    profit_factor: float
    avg_rr: float
    net_pnl_pct: float
    slippage_tax_pct: float
    passed: bool
    rejection_reasons: list[str]
    destination_path: str | None = None


def _parse_hhmm(raw: str, default: time) -> time:
    try:
        parts = str(raw).strip().split(":")
        return time(int(parts[0]), int(parts[1]))
    except Exception:
        return default


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def _compute_supertrend_dir(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.Series:
    """Return +1.0 for bullish Supertrend and -1.0 for bearish Supertrend."""
    atr = compute_atr(df, period=period)
    hl2 = (df["high"] + df["low"]) / 2.0
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    n = len(df)
    final_upper = upper_basic.to_numpy(dtype=float).copy()
    final_lower = lower_basic.to_numpy(dtype=float).copy()
    closes = df["close"].to_numpy(dtype=float)
    direction = np.full(n, np.nan, dtype=float)

    first_valid = int(np.argmax(~np.isnan(atr.to_numpy(dtype=float)))) if not atr.dropna().empty else n
    if first_valid >= n:
        return pd.Series(direction, index=df.index)

    direction[first_valid] = 1.0
    for i in range(first_valid + 1, n):
        if np.isnan(final_upper[i]) or np.isnan(final_lower[i]):
            continue
        prev_u = final_upper[i - 1]
        prev_l = final_lower[i - 1]
        if not np.isnan(prev_u):
            final_upper[i] = final_upper[i] if (final_upper[i] < prev_u or closes[i - 1] > prev_u) else prev_u
        if not np.isnan(prev_l):
            final_lower[i] = final_lower[i] if (final_lower[i] > prev_l or closes[i - 1] < prev_l) else prev_l

        prev_dir = direction[i - 1] if not np.isnan(direction[i - 1]) else 1.0
        if prev_dir == 1.0 and closes[i] < final_lower[i]:
            direction[i] = -1.0
        elif prev_dir == -1.0 and closes[i] > final_upper[i]:
            direction[i] = 1.0
        else:
            direction[i] = prev_dir

    return pd.Series(direction, index=df.index)


def compute_strategy_indicators(df: pd.DataFrame, strategy: dict[str, Any]) -> pd.DataFrame:
    """Compute all strategy indicators on a normalized IST 5-minute OHLCV DataFrame."""
    work = normalize_candles_df(df)
    if work.empty:
        return work

    work["prev_close"] = work["close"].shift(1)
    work["prev_high"] = work["high"].shift(1)
    work["prev_low"] = work["low"].shift(1)

    dates = pd.Series(work.index.date, index=work.index)
    times = pd.Series(work.index.time, index=work.index)

    # Precompute daily high/low shifted by 1 trading session for PDH/PDL indicators.
    daily_high = work.groupby(dates)["high"].max().shift(1)
    daily_low = work.groupby(dates)["low"].min().shift(1)

    for ind in strategy.get("indicators") or []:
        name = str(ind["name"])
        ind_type = str(ind["type"]).lower()

        if ind_type == "vwap":
            vwap_vals = pd.Series(np.nan, index=work.index, dtype=float)
            for dt_val, grp_idx in work.groupby(dates).groups.items():
                sess = work.loc[grp_idx]
                vwap_vals.loc[grp_idx] = compute_session_vwap(sess)
            work[name] = vwap_vals

        elif ind_type in ("orb_high", "orb_low"):
            minutes = int(ind.get("minutes", 15))
            orb_end_dt = datetime.combine(datetime.today().date(), MARKET_OPEN_TIME) + timedelta(minutes=minutes)
            orb_end_t = orb_end_dt.time()
            orb_vals = pd.Series(np.nan, index=work.index, dtype=float)

            for dt_val, grp_idx in work.groupby(dates).groups.items():
                sess = work.loc[grp_idx]
                sess_times = times.loc[grp_idx]
                orb_bars = sess[(sess_times >= MARKET_OPEN_TIME) & (sess_times < orb_end_t)]
                if orb_bars.empty:
                    continue
                level = float(orb_bars["high"].max()) if ind_type == "orb_high" else float(orb_bars["low"].min())
                post_orb_mask = sess_times >= orb_end_t
                orb_vals.loc[sess.index[post_orb_mask]] = level
            work[name] = orb_vals

        elif ind_type == "ema":
            work[name] = compute_ema(work["close"], period=int(ind.get("period", 20)))

        elif ind_type == "sma":
            period = int(ind.get("period", 20))
            work[name] = work["close"].rolling(period, min_periods=period).mean()

        elif ind_type == "rsi":
            work[name] = _compute_rsi(work["close"], period=int(ind.get("period", 14)))

        elif ind_type == "atr":
            work[name] = compute_atr(work, period=int(ind.get("period", 14)))

        elif ind_type == "sma_volume":
            period = int(ind.get("period", 20))
            work[name] = work["volume"].shift(1).rolling(period, min_periods=period).mean()

        elif ind_type == "prev_day_high":
            work[name] = dates.map(daily_high).astype(float)

        elif ind_type == "prev_day_low":
            work[name] = dates.map(daily_low).astype(float)

        elif ind_type == "supertrend_dir":
            work[name] = _compute_supertrend_dir(
                work,
                period=int(ind.get("period", 10)),
                multiplier=float(ind.get("multiplier", 3.0)),
            )

    return work


def _resolve_operand(row: pd.Series, operand: str | float | int) -> float | None:
    if isinstance(operand, (int, float)):
        return float(operand)
    val = row.get(str(operand))
    if val is None or pd.isna(val):
        return None
    return float(val)


def _check_entry_rules(
    work: pd.DataFrame,
    idx_pos: int,
    entry_rules: list[dict[str, Any]],
) -> bool:
    curr = work.iloc[idx_pos]
    prev = work.iloc[idx_pos - 1] if idx_pos > 0 else None

    for rule in entry_rules:
        op = rule["op"]
        mult = float(rule.get("multiplier", 1.0))

        left_val = _resolve_operand(curr, rule["left"])
        right_raw = _resolve_operand(curr, rule["right"])
        if left_val is None or right_raw is None:
            return False
        right_val = right_raw * mult

        if op == ">":
            if not (left_val > right_val):
                return False
        elif op == ">=":
            if not (left_val >= right_val):
                return False
        elif op == "<":
            if not (left_val < right_val):
                return False
        elif op == "<=":
            if not (left_val <= right_val):
                return False
        elif op == "==":
            if not np.isclose(left_val, right_val):
                return False
        elif op in ("crosses_above", "crosses_below"):
            if prev is None:
                return False
            prev_left = _resolve_operand(prev, rule["left"])
            prev_right_raw = _resolve_operand(prev, rule["right"])
            if prev_left is None or prev_right_raw is None:
                return False
            prev_right = prev_right_raw * mult
            if op == "crosses_above":
                if not (prev_left <= prev_right and left_val > right_val):
                    return False
            else:
                if not (prev_left >= prev_right and left_val < right_val):
                    return False
        else:
            return False

    return True


def _compute_exit_levels(
    bar: pd.Series,
    strategy: dict[str, Any],
    tick_size: float = 0.05,
) -> tuple[float, float, float] | None:
    """Compute (entry_price, stop_loss, target_price) for a triggered signal bar."""
    direction = strategy["direction"]
    sign = 1.0 if direction == "BUY" else -1.0
    entry = round_to_tick(float(bar["close"]), tick_size)
    if entry <= 0:
        return None

    sl_cfg = strategy["stop_loss"]
    sl_type = sl_cfg["type"]
    if sl_type == "atr":
        atr_col = next(
            (i["name"] for i in strategy.get("indicators", []) if i["type"] == "atr"),
            "atr_14",
        )
        atr_val = bar.get(atr_col)
        if atr_val is None or pd.isna(atr_val) or float(atr_val) <= 0:
            return None
        raw_risk = max(tick_size, float(atr_val) * float(sl_cfg.get("multiplier", 1.5)))
        stop_loss = round_to_tick(entry - sign * raw_risk, tick_size)
    elif sl_type == "percent":
        pct = float(sl_cfg.get("percent", 1.0)) / 100.0
        stop_loss = round_to_tick(entry * (1.0 - sign * pct), tick_size)
    elif sl_type in ("orb_low", "orb_high"):
        col = next(
            (i["name"] for i in strategy.get("indicators", []) if i["type"] == sl_type),
            sl_type,
        )
        level = bar.get(col)
        if level is None or pd.isna(level):
            return None
        stop_loss = round_to_tick(float(level), tick_size)
    elif sl_type == "candle_low":
        stop_loss = round_to_tick(float(bar["low"]), tick_size)
    elif sl_type == "candle_high":
        stop_loss = round_to_tick(float(bar["high"]), tick_size)
    else:
        return None

    if direction == "BUY" and (stop_loss <= 0 or stop_loss >= entry):
        return None
    if direction == "SELL" and stop_loss <= entry:
        return None

    risk = round(abs(entry - stop_loss), 2)
    if risk < tick_size:
        return None

    tgt_cfg = strategy["target"]
    tgt_type = tgt_cfg["type"]
    if tgt_type == "rr_ratio":
        ratio = float(tgt_cfg.get("ratio", 2.0))
        target = round_to_tick(entry + sign * ratio * risk, tick_size)
    elif tgt_type == "atr":
        atr_col = next(
            (i["name"] for i in strategy.get("indicators", []) if i["type"] == "atr"),
            "atr_14",
        )
        atr_val = bar.get(atr_col)
        if atr_val is None or pd.isna(atr_val) or float(atr_val) <= 0:
            return None
        target = round_to_tick(entry + sign * float(atr_val) * float(tgt_cfg.get("multiplier", 3.0)), tick_size)
    elif tgt_type == "percent":
        pct = float(tgt_cfg.get("percent", 2.0)) / 100.0
        target = round_to_tick(entry * (1.0 + sign * pct), tick_size)
    else:
        return None

    if direction == "BUY" and target <= entry:
        return None
    if direction == "SELL" and (target <= 0 or target >= entry):
        return None

    return entry, stop_loss, target


def backtest_symbol(
    symbol: str,
    df_5m: pd.DataFrame,
    strategy: dict[str, Any],
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> list[SimulatedTrade]:
    """Execute a strategy dict bar-by-bar over 5-minute historical NSE candles."""
    work = compute_strategy_indicators(df_5m, strategy)
    if work.empty or len(work) < 25:
        return []

    direction = strategy["direction"]
    sign = 1.0 if direction == "BUY" else -1.0
    tw = strategy.get("time_window") or {}
    start_t = _parse_hhmm(tw.get("start_ist", "09:30"), time(9, 30))
    end_t = min(_parse_hhmm(tw.get("end_ist", "15:00"), time(15, 0)), SIGNAL_CUTOFF_TIME)
    max_per_day = int(strategy.get("max_trades_per_stock_per_day", 1))

    trades: list[SimulatedTrade] = []
    trades_by_day: dict[str, int] = {}

    n = len(work)
    i = 1
    while i < n - 1:
        ts = work.index[i].to_pydatetime()
        bar_time = ts.time()
        date_str = ts.strftime("%Y-%m-%d")

        if trades_by_day.get(date_str, 0) >= max_per_day:
            i += 1
            continue

        if not (start_t <= bar_time < end_t):
            i += 1
            continue

        bar = work.iloc[i]
        if not _check_entry_rules(work, i, strategy["entry_rules"]):
            i += 1
            continue

        levels = _compute_exit_levels(bar, strategy)
        if levels is None:
            i += 1
            continue

        entry_px, sl_px, target_px = levels
        risk = round(abs(entry_px - sl_px), 2)

        # Walk forward strictly on subsequent bars of the same trading day.
        exit_idx = None
        exit_px = entry_px
        outcome = "EXPIRED_EOD"

        for j in range(i + 1, n):
            fwd_ts = work.index[j].to_pydatetime()
            fwd_date = fwd_ts.strftime("%Y-%m-%d")
            fwd_bar = work.iloc[j]

            if fwd_date != date_str:
                # Previous bar was the final bar of entry date.
                prev_bar = work.iloc[j - 1]
                exit_idx = j - 1
                exit_px = float(prev_bar["close"])
                outcome = "EXPIRED_EOD"
                break

            high_j = float(fwd_bar["high"])
            low_j = float(fwd_bar["low"])

            if direction == "BUY":
                hit_sl = low_j <= sl_px
                hit_tgt = high_j >= target_px
            else:
                hit_sl = high_j >= sl_px
                hit_tgt = low_j <= target_px

            # Conservative tie-break: SL takes precedence if both hit inside same candle.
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
            break

        exit_ts = work.index[exit_idx].to_pydatetime()
        gross_pnl = round(sign * (exit_px - entry_px), 4)
        cost = round(entry_px * slippage_tax_pct, 4)
        net_pnl = round(gross_pnl - cost, 4)
        net_ret_pct = round((net_pnl / entry_px) * 100.0, 4)
        r_mult = round(net_pnl / risk, 3) if risk > 0 else 0.0

        trades.append(
            SimulatedTrade(
                symbol=symbol,
                direction=direction,
                date_ist=date_str,
                entry_time=ts.isoformat(timespec="minutes"),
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
        )
        trades_by_day[date_str] = trades_by_day.get(date_str, 0) + 1
        i = exit_idx + 1

    return trades


def fetch_shoonya_5m_history(
    symbols: tuple[str, ...] | list[str] = DEFAULT_NSE_UNIVERSE,
    lookback_days: int = 60,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    api: Any = None,
) -> dict[str, pd.DataFrame]:
    """Fetch 5-minute historical NSE equity OHLCV bars via Shoonya TPSeries API."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    result: dict[str, pd.DataFrame] = {}
    missing_symbols: list[str] = []

    for raw_sym in symbols:
        sym = raw_sym.strip().upper().removesuffix("-EQ")
        csv_file = cache_path / f"{sym}_5m.csv"
        if use_cache and csv_file.exists():
            try:
                cached_df = pd.read_csv(csv_file)
                result[sym] = normalize_candles_df(cached_df)
                continue
            except Exception as exc:
                logger.warning("Failed reading cached CSV %s: %s", csv_file, exc)
        missing_symbols.append(sym)

    if not missing_symbols:
        return result

    client = api
    if client is None:
        auth = ShoonyaAuthManager(ShoonyaConfig.from_env())
        client = auth.authenticate(open_browser=True)

    instruments = resolve_nse_equity_tokens(client, missing_symbols)
    end_dt = datetime.now(IST)
    start_dt = end_dt - timedelta(days=lookback_days)

    for meta in instruments.values():
        sym = meta["symbol"]
        token = meta["token"]
        chunks: list[pd.DataFrame] = []
        cursor = start_dt

        # Chunk requests into 20-day slices to avoid broker payload truncation.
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

        if chunks:
            full_df = pd.concat(chunks)
            full_df = full_df[~full_df.index.duplicated(keep="last")].sort_index()
            result[sym] = full_df
            full_df.reset_index().to_csv(cache_path / f"{sym}_5m.csv", index=False)
            logger.info("Fetched & cached %d 5m candles for %s.", len(full_df), sym)
        else:
            result[sym] = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    return result


def evaluate_strategy_metrics(
    strategy: dict[str, Any],
    historical_data: dict[str, pd.DataFrame],
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
    min_profit_factor: float = MIN_PROFIT_FACTOR,
    min_win_rate_pct: float = MIN_WIN_RATE_PCT,
    min_trades: int = MIN_TRADES,
) -> tuple[BacktestReport, list[SimulatedTrade]]:
    """Run strategy backtest across all symbols and evaluate promotion gate criteria."""
    all_trades: list[SimulatedTrade] = []
    symbols_with_data = 0

    for sym, df_5m in historical_data.items():
        if df_5m is None or df_5m.empty:
            continue
        symbols_with_data += 1
        all_trades.extend(
            backtest_symbol(sym, df_5m, strategy, slippage_tax_pct=slippage_tax_pct)
        )

    total_trades = len(all_trades)
    wins = sum(1 for t in all_trades if t.net_pnl_per_share > 0)
    losses = sum(1 for t in all_trades if t.net_pnl_per_share <= 0)
    win_rate_pct = round((wins / total_trades) * 100.0, 2) if total_trades > 0 else 0.0

    gross_profit = sum(t.net_return_pct for t in all_trades if t.net_return_pct > 0)
    gross_loss = abs(sum(t.net_return_pct for t in all_trades if t.net_return_pct < 0))
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 4)
    elif gross_profit > 0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    avg_rr = (
        round(sum(t.r_multiple for t in all_trades) / total_trades, 3)
        if total_trades > 0
        else 0.0
    )
    net_pnl_pct = round(sum(t.net_return_pct for t in all_trades), 2)

    reasons: list[str] = []
    if total_trades < min_trades:
        reasons.append(f"total_trades {total_trades} < {min_trades}")
    if win_rate_pct < min_win_rate_pct:
        reasons.append(f"win_rate {win_rate_pct:.2f}% < {min_win_rate_pct:.1f}%")
    if profit_factor < min_profit_factor:
        reasons.append(f"profit_factor {profit_factor:.2f} < {min_profit_factor:.2f}")

    passed = len(reasons) == 0
    report = BacktestReport(
        strategy_id=str(strategy["strategy_id"]),
        strategy_name=str(strategy["name"]),
        source_file=str(strategy.get("source_file", "")),
        symbols_tested=symbols_with_data,
        total_trades=total_trades,
        wins=wins,
        losses=losses,
        win_rate_pct=win_rate_pct,
        profit_factor=profit_factor,
        avg_rr=avg_rr,
        net_pnl_pct=net_pnl_pct,
        slippage_tax_pct=slippage_tax_pct,
        passed=passed,
        rejection_reasons=reasons,
    )
    return report, all_trades


def _update_registry(
    registry_path: Path,
    strategy: dict[str, Any],
    report: BacktestReport,
    verified_path: Path,
) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    if registry_path.exists():
        try:
            reg = json.loads(registry_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            reg = {"strategies": []}
    else:
        reg = {"strategies": []}

    strategies = [
        s for s in (reg.get("strategies") or []) if s.get("strategy_id") != report.strategy_id
    ]
    verified_at = datetime.now(IST).isoformat(timespec="seconds")
    strategies.append(
        {
            "strategy_id": report.strategy_id,
            "name": report.strategy_name,
            "source_file": report.source_file,
            "verified_path": str(verified_path),
            "direction": strategy["direction"],
            "timeframe": strategy["timeframe"],
            "total_trades": report.total_trades,
            "win_rate_pct": report.win_rate_pct,
            "profit_factor": report.profit_factor,
            "avg_rr": report.avg_rr,
            "net_pnl_pct": report.net_pnl_pct,
            "verified_at_ist": verified_at,
        }
    )

    updated = {
        "updated_at_ist": verified_at,
        "verified_count": len(strategies),
        "strategies": strategies,
    }
    registry_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")


def _append_rejected_log(rejected_log_path: Path, report: BacktestReport) -> None:
    rejected_log_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not rejected_log_path.exists() or rejected_log_path.stat().st_size == 0

    with rejected_log_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if needs_header:
            writer.writerow(REJECTED_CSV_HEADER)
        writer.writerow(
            [
                datetime.now(IST).isoformat(timespec="seconds"),
                report.strategy_id,
                report.strategy_name,
                report.source_file,
                report.total_trades,
                f"{report.win_rate_pct:.2f}",
                f"{report.profit_factor:.4f}",
                f"{report.net_pnl_pct:.2f}",
                "; ".join(report.rejection_reasons),
            ]
        )


def process_draft(
    draft_path: str | Path,
    historical_data: dict[str, pd.DataFrame],
    verified_dir: str | Path = DEFAULT_VERIFIED_DIR,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    rejected_log_path: str | Path = DEFAULT_REJECTED_LOG_PATH,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> BacktestReport:
    """Backtest one draft JSON and either promote to verified_strategies/ or delete + log."""
    src_path = Path(draft_path)
    strategy = json.loads(src_path.read_text(encoding="utf-8"))

    report, _ = evaluate_strategy_metrics(
        strategy=strategy,
        historical_data=historical_data,
        slippage_tax_pct=slippage_tax_pct,
    )

    if report.passed:
        ver_dir = Path(verified_dir)
        ver_dir.mkdir(parents=True, exist_ok=True)
        dest_path = ver_dir / src_path.name

        strategy["backtest"] = asdict(report)
        strategy["verified_at_ist"] = datetime.now(IST).isoformat(timespec="seconds")
        src_path.write_text(json.dumps(strategy, indent=2), encoding="utf-8")
        shutil.move(str(src_path), str(dest_path))

        _update_registry(Path(registry_path), strategy, report, dest_path)
        logger.info(
            "PROMOTED '%s' -> %s (PF=%.2f, WR=%.1f%%, Trades=%d)",
            report.strategy_id,
            dest_path,
            report.profit_factor,
            report.win_rate_pct,
            report.total_trades,
        )
        return BacktestReport(
            **{**asdict(report), "destination_path": str(dest_path)}
        )

    # Rejected: delete draft and record reason in rejected_log.csv
    src_path.unlink(missing_ok=True)
    _append_rejected_log(Path(rejected_log_path), report)
    logger.info(
        "REJECTED '%s' (deleted draft) — %s",
        report.strategy_id,
        "; ".join(report.rejection_reasons),
    )
    return report


def run_backtest_pipeline(
    drafts_dir: str | Path = DEFAULT_DRAFTS_DIR,
    verified_dir: str | Path = DEFAULT_VERIFIED_DIR,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    rejected_log_path: str | Path = DEFAULT_REJECTED_LOG_PATH,
    symbols: tuple[str, ...] | list[str] = DEFAULT_NSE_UNIVERSE,
    lookback_days: int = 60,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    historical_data: dict[str, pd.DataFrame] | None = None,
    slippage_tax_pct: float = DEFAULT_SLIPPAGE_TAX_PCT,
) -> list[BacktestReport]:
    """Backtest all strategy drafts in knowledge_base/drafts/ and route each result."""
    drafts = sorted(
        p
        for p in Path(drafts_dir).glob("*.json")
        if p.is_file() and not p.name.startswith(".")
    )
    if not drafts:
        logger.info("No strategy drafts found in %s.", drafts_dir)
        return []

    data = (
        historical_data
        if historical_data is not None
        else fetch_shoonya_5m_history(
            symbols=symbols,
            lookback_days=lookback_days,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )
    )

    reports: list[BacktestReport] = []
    for draft_path in drafts:
        reports.append(
            process_draft(
                draft_path=draft_path,
                historical_data=data,
                verified_dir=verified_dir,
                registry_path=registry_path,
                rejected_log_path=rejected_log_path,
                slippage_tax_pct=slippage_tax_pct,
            )
        )
    return reports


def _main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Backtest extracted strategy drafts on Shoonya 5-min NSE equity history."
    )
    parser.add_argument(
        "--drafts",
        default=str(DEFAULT_DRAFTS_DIR),
        help="Draft strategy JSON directory (default: knowledge_base/drafts).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=list(DEFAULT_NSE_UNIVERSE),
        help="NSE equity symbols to backtest across.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=60,
        help="Calendar days of Shoonya 5-min history to test (default: 60).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force fresh Shoonya TPSeries fetch instead of using data/backtest_cache/.",
    )
    args = parser.parse_args()

    reports = run_backtest_pipeline(
        drafts_dir=args.drafts,
        symbols=args.symbols,
        lookback_days=args.lookback_days,
        use_cache=not args.no_cache,
    )
    for r in reports:
        status = "VERIFIED" if r.passed else "REJECTED"
        print(
            f"[{status}] {r.strategy_id}: trades={r.total_trades}, "
            f"WR={r.win_rate_pct:.1f}%, PF={r.profit_factor:.2f}, "
            f"NetPnL={r.net_pnl_pct:+.2f}%"
            + (f" -> {r.destination_path}" if r.passed else f" ({'; '.join(r.rejection_reasons)})")
        )


if __name__ == "__main__":
    _main()
