"""Phase 3: Intraday Strategy Engine (9:15 AM – 3:15 PM IST).

Evaluates completed 5-minute NSE equity candles for stocks in data/watchlist_today.json.
Triggers a read-only LONG signal ONLY on strict 4-way confluence:
  1. 15-min Opening Range Breakout (close > 09:15–09:30 ORB high)
  2. Price above session VWAP (close > VWAP)
  3. Volume spike (volume > 1.5x 20-period average volume)
  4. Bullish pre-market bias (sentiment == 'BULLISH' in watchlist_today.json)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from config.settings import IST, Settings
from core.daily_context import compute_daily_context, load_daily_history
from core.universe import get_symbol_sector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WatchlistItem:
    """Pre-market watchlist bias entry loaded from watchlist_today.json."""

    symbol: str
    sentiment: str
    score: float
    confidence: float
    catalyst: str


@dataclass(frozen=True)
class StrategySignal:
    """Confluence-confirmed read-only intraday trade signal."""

    symbol: str
    direction: str  # "BUY"
    timestamp: datetime
    entry_price: float
    orb_high: float
    orb_low: float
    vwap: float
    volume: float
    avg_volume_20: float
    volume_ratio: float
    atr: float
    ema_20: float
    premarket_sentiment: str
    premarket_score: float
    catalyst: str
    setup_type: str = "ORB_BREAKOUT"
    suggested_stop_loss: float | None = None
    suggested_target_price: float | None = None


@dataclass(frozen=True)
class StrategyEvaluation:
    """Detailed evaluation outcome explaining why a symbol triggered or skipped."""

    symbol: str
    triggered: bool
    reason: str
    signal: StrategySignal | None = None
    has_bullish_bias: bool = False
    in_market_window: bool = False
    orb_breakout: bool = False
    above_vwap: bool = False
    volume_confirmed: bool = False


@dataclass(frozen=True)
class MarketRegime:
    """Intraday NIFTY 50 market regime snapshot."""

    bias: str  # "BULLISH", "BEARISH", "CHOP", or "NEUTRAL"
    close: float
    vwap: float
    ema_20: float
    move_from_vwap_pct: float
    intraday_range_pct: float
    avg_daily_range_pct: float


def evaluate_nifty_regime(
    nifty_5m: pd.DataFrame | None,
    market_open: time = time(9, 15),
    chop_after: time = time(11, 0),
) -> MarketRegime | None:
    """Classify current NIFTY 50 session regime (BULLISH, BEARISH, CHOP, NEUTRAL)."""
    if nifty_5m is None or nifty_5m.empty:
        return None
    df = normalize_candles_df(nifty_5m)
    if len(df) < 6:
        return None
    latest_ts = df.index[-1].to_pydatetime()
    sess = df[(df.index.date == latest_ts.date()) & (df.index.time >= market_open)]
    if sess.empty:
        return None

    close = float(sess.iloc[-1]["close"])
    sess_open = float(sess.iloc[0]["open"])
    sess_hi = float(sess["high"].max())
    sess_lo = float(sess["low"].min())
    intraday_range_pct = (sess_hi - sess_lo) / sess_open if sess_open > 0 else 0.0

    # Index feed sometimes reports zero volume on Shoonya; fall back to equal-weight TWAP if cumsum == 0
    if float(sess["volume"].sum()) > 0:
        vwap_val = float(compute_session_vwap(sess).iloc[-1])
    else:
        tp = (sess["high"] + sess["low"] + sess["close"]) / 3.0
        vwap_val = float(tp.expanding().mean().iloc[-1])

    ema_val = float(compute_ema(df["close"], period=20).iloc[-1])
    if np.isnan(vwap_val) or vwap_val <= 0 or np.isnan(ema_val):
        return None

    move_from_vwap_pct = (close - vwap_val) / vwap_val

    prior = df[df.index.date < latest_ts.date()]
    avg_daily_range_pct = 0.0
    if not prior.empty:
        daily_ranges = []
        for _, grp in prior.groupby(prior.index.date):
            op = float(grp.iloc[0]["open"])
            if op > 0:
                daily_ranges.append((float(grp["high"].max()) - float(grp["low"].min())) / op)
        if daily_ranges:
            avg_daily_range_pct = float(sum(daily_ranges[-5:]) / len(daily_ranges[-5:]))

    if latest_ts.time() >= chop_after and avg_daily_range_pct > 0 and intraday_range_pct < 0.45 * avg_daily_range_pct:
        bias = "CHOP"
    elif move_from_vwap_pct <= -0.0012 and close < ema_val:
        bias = "BEARISH"
    elif move_from_vwap_pct >= 0.0012 and close > ema_val:
        bias = "BULLISH"
    else:
        bias = "NEUTRAL"

    return MarketRegime(
        bias=bias,
        close=round(close, 2),
        vwap=round(vwap_val, 2),
        ema_20=round(ema_val, 2),
        move_from_vwap_pct=round(move_from_vwap_pct, 5),
        intraday_range_pct=round(intraday_range_pct, 5),
        avg_daily_range_pct=round(avg_daily_range_pct, 5),
    )


def _momentum_allowed_by_regime(direction: str, regime: MarketRegime | None) -> tuple[bool, str]:
    """Return whether a breakout/trend entry in `direction` aligns with NIFTY regime."""
    if regime is None:
        return True, ""
    if regime.bias == "CHOP":
        return False, f"NIFTY regime CHOP (range {regime.intraday_range_pct * 100:.2f}% < 45% avg); blocking {direction} breakout."
    if direction == "BUY" and regime.bias == "BEARISH":
        return False, f"NIFTY BEARISH ({regime.move_from_vwap_pct * 100:+.2f}% vs VWAP & < EMA20); blocking BUY breakout."
    if direction == "SELL" and regime.bias == "BULLISH":
        return False, f"NIFTY BULLISH ({regime.move_from_vwap_pct * 100:+.2f}% vs VWAP & > EMA20); blocking SELL breakdown."
    return True, ""


def _smc_allowed_by_regime(direction: str, regime: MarketRegime | None) -> tuple[bool, str]:
    """Allow mean-reversion liquidity sweeps unless fighting a runaway NIFTY trend."""
    if regime is None:
        return True, ""
    if direction == "BUY" and regime.bias == "BEARISH" and regime.move_from_vwap_pct <= -0.004:
        return False, f"Severe NIFTY sell-off ({regime.move_from_vwap_pct * 100:+.2f}% vs VWAP); skipping BUY sweep."
    if direction == "SELL" and regime.bias == "BULLISH" and regime.move_from_vwap_pct >= 0.004:
        return False, f"Severe NIFTY rally ({regime.move_from_vwap_pct * 100:+.2f}% vs VWAP); skipping SELL sweep."
    return True, ""


def _parse_watchlist_entries(raw_entries: list[Any]) -> dict[str, WatchlistItem]:
    items: dict[str, WatchlistItem] = {}
    for raw in raw_entries or []:
        if not isinstance(raw, dict):
            continue
        sym = str(raw.get("symbol", "")).strip().upper().removesuffix("-EQ")
        if not sym:
            continue
        items[sym] = WatchlistItem(
            symbol=sym,
            sentiment=str(raw.get("sentiment", "NEUTRAL")).strip().upper(),
            score=float(raw.get("score", 0.0)),
            confidence=float(raw.get("confidence", 0.0)),
            catalyst=str(raw.get("catalyst", "")).strip(),
        )
    return items


def load_watchlist(watchlist_path: str | Path = Path("data/watchlist_today.json")) -> dict[str, WatchlistItem]:
    """Load today's pre-market watchlist keyed by uppercase NSE symbol."""
    path = Path(watchlist_path)
    if not path.exists():
        logger.warning("Watchlist file not found at %s.", path)
        return {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse watchlist JSON %s: %s", path, exc)
        return {}

    return _parse_watchlist_entries(payload.get("watchlist") or [])


def load_reserve_pool(watchlist_path: str | Path = Path("data/watchlist_today.json")) -> list[WatchlistItem]:
    """Load ranked reserve candidates beyond the active watchlist from watchlist_today.json."""
    path = Path(watchlist_path)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return list(_parse_watchlist_entries(payload.get("reserve_pool") or []).values())


def normalize_candles_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return an IST-indexed, chronologically sorted OHLCV DataFrame copy."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    out = df.copy()
    if "timestamp" in out.columns and not isinstance(out.index, pd.DatetimeIndex):
        out["timestamp"] = pd.to_datetime(out["timestamp"])
        out = out.set_index("timestamp")
    elif not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)

    if out.index.tz is None:
        out.index = out.index.tz_localize(IST)
    else:
        out.index = out.index.tz_convert(IST)

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["open", "high", "low", "close", "volume"])
    return out.sort_index()


def compute_session_vwap(session_df: pd.DataFrame) -> pd.Series:
    """Compute intraday session VWAP resetting at market open."""
    typical_price = (session_df["high"] + session_df["low"] + session_df["close"]) / 3.0
    cum_vol = session_df["volume"].cumsum()
    cum_pv = (typical_price * session_df["volume"]).cumsum()
    return cum_pv / cum_vol.replace(0.0, np.nan)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder's Average True Range (ATR)."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_ema(series: pd.Series, period: int = 20) -> pd.Series:
    """Compute Exponential Moving Average."""
    return series.ewm(span=period, min_periods=period, adjust=False).mean()


_KB_RULE_PRIORITY: dict[str, int] = {
    "ict_external_liquidity": 1,
    "smc_eqhl_ob_fvg": 2,
    "smc_liquidity_sweep": 3,
    "double_inverted_hammer": 4,
    "byr_momentum_breakout": 5,
    "orb_breakout": 6,
    "rvol_probability": 7,
}

_SELF_DIRECTIONAL_SMC_RULES: frozenset[str] = frozenset(
    {"smc_liquidity_sweep", "ict_external_liquidity", "smc_eqhl_ob_fvg"}
)


class IntradayStrategy:
    """Evaluates completed 5-minute candles for strict ORB + VWAP + Volume + Bias confluence."""

    def __init__(
        self,
        settings: Settings | None = None,
        watchlist: Mapping[str, WatchlistItem] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._watchlist: dict[str, WatchlistItem] = (
            dict(watchlist)
            if watchlist is not None
            else load_watchlist(self.settings.watchlist_path)
        )
        self._kb_mtime_ns: int | None = None
        self._verified_kb_strategies: list[Any] = []
        self._daily_df_cache: dict[str, pd.DataFrame] = {}

    def refresh_daily_context(self, symbol: str | None = None) -> None:
        """Clear cached daily history so freshly synced Shoonya bars are picked up."""
        if symbol is None:
            self._daily_df_cache.clear()
        else:
            self._daily_df_cache.pop(symbol.strip().upper().removesuffix("-EQ"), None)

    def _check_daily_alignment(
        self,
        sym: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
    ) -> tuple[bool, str, str]:
        """Validate signal against 10Y daily historical trend & major S/R if data exists."""
        if not getattr(self.settings, "use_daily_context", True):
            return True, "", ""
        if sym not in self._daily_df_cache:
            self._daily_df_cache[sym] = load_daily_history(
                sym,
                daily_dir=self.settings.daily_historical_dir,
                kb_dir=self.settings.kb_historical_dir,
                kb_path=self.settings.knowledge_base_path,
            )
        daily_df = self._daily_df_cache[sym]
        if daily_df is None or daily_df.empty:
            return True, "", ""
        ctx = compute_daily_context(daily_df, current_price=entry_price, symbol=sym)
        if ctx is None:
            return True, "", ""
        return ctx.evaluate_signal_alignment(direction, entry_price, stop_loss)

    def _get_verified_kb_strategies(self) -> list[Any]:
        """Load only Status: VERIFIED strategies from knowledge_base.md (never TESTING/REJECTED)."""
        kb_path = self.settings.knowledge_base_path
        if not kb_path.exists():
            self._kb_mtime_ns = None
            self._verified_kb_strategies = []
            return []

        mtime_ns = kb_path.stat().st_mtime_ns
        if mtime_ns != self._kb_mtime_ns:
            from core.silent_tester import load_kb_strategies

            loaded = load_kb_strategies(
                kb_path=kb_path,
                status_filter="VERIFIED",
            )
            loaded.sort(key=lambda s: _KB_RULE_PRIORITY.get(getattr(s, "rule_kind", ""), 10))
            self._verified_kb_strategies = loaded
            self._kb_mtime_ns = mtime_ns
        return self._verified_kb_strategies

    def has_verified_1m_strategies(self) -> bool:
        """Return True if any VERIFIED KB strategy explicitly executes on 1m bars."""
        return any(getattr(s, "timeframe", "5m") == "1m" for s in self._get_verified_kb_strategies())

    def evaluate_1m_symbol(
        self,
        symbol: str,
        candles_1m: pd.DataFrame,
        market_regime: MarketRegime | None = None,
    ) -> StrategyEvaluation | None:
        """Evaluate VERIFIED 1m KB strategies on completed 1-minute WebSocket bars."""
        if not self.has_verified_1m_strategies():
            return None
        sym = symbol.strip().upper().removesuffix("-EQ")
        bias = self._watchlist.get(sym)
        if bias is None or bias.sentiment not in ("BULLISH", "BEARISH"):
            return None
        df = normalize_candles_df(candles_1m)
        if len(df) < 20:
            return None
        latest_close = float(df.iloc[-1]["close"])
        latest_vol = float(df.iloc[-1]["volume"])
        avg_vol = float(df["volume"].iloc[-21:-1].mean())
        vol_ratio = latest_vol / avg_vol if avg_vol > 0 else 0.0
        latest_atr = float(compute_atr(df, period=self.settings.atr_period).iloc[-1])
        latest_ema = float(df["close"].ewm(span=self.settings.ema_period, adjust=False).mean().iloc[-1])
        return self._evaluate_verified_kb(
            sym=sym,
            df=df,
            bias=bias,
            orb_high=latest_close,
            orb_low=latest_close,
            latest_vwap=latest_close,
            latest_volume=latest_vol,
            avg_vol_20=avg_vol,
            volume_ratio=vol_ratio,
            latest_atr=0.0 if np.isnan(latest_atr) else latest_atr,
            latest_ema=latest_close if np.isnan(latest_ema) else latest_ema,
            source_timeframe="1m",
            market_regime=market_regime,
        )

    def _evaluate_verified_kb(
        self,
        sym: str,
        df: pd.DataFrame,
        bias: WatchlistItem,
        orb_high: float,
        orb_low: float,
        latest_vwap: float,
        latest_volume: float,
        avg_vol_20: float,
        volume_ratio: float,
        latest_atr: float,
        latest_ema: float,
        source_timeframe: str = "5m",
        market_regime: MarketRegime | None = None,
    ) -> StrategyEvaluation | None:
        verified_strats = self._get_verified_kb_strategies()
        if not verified_strats:
            return None

        from core.silent_tester import evaluate_kb_strategy_latest_bar

        latest_ts = df.index[-1].to_pydatetime()
        for kb_strat in verified_strats:
            strat_tf = getattr(kb_strat, "timeframe", "5m")
            if source_timeframe == "1m" and strat_tf != "1m":
                continue
            if source_timeframe != "1m" and strat_tf == "1m":
                continue
            is_self_dir_smc = getattr(kb_strat, "rule_kind", "") in _SELF_DIRECTIONAL_SMC_RULES
            if not is_self_dir_smc:
                if bias.sentiment not in ("BULLISH", "BEARISH"):
                    continue
                if bias.sentiment == "BULLISH" and kb_strat.direction not in ("BUY", "BOTH"):
                    continue
                if bias.sentiment == "BEARISH" and kb_strat.direction not in ("SELL", "BOTH"):
                    continue

            pref_dir: str | None = None if is_self_dir_smc else ("BUY" if bias.sentiment == "BULLISH" else "SELL")
            hit = evaluate_kb_strategy_latest_bar(
                kb_strat,
                df,
                tick_size=self.settings.tick_size,
                preferred_direction=pref_dir,
                source_timeframe=source_timeframe,
            )
            if hit is None:
                continue

            if is_self_dir_smc:
                ok_reg, reg_reason = _smc_allowed_by_regime(hit["direction"], market_regime)
            else:
                ok_reg, reg_reason = _momentum_allowed_by_regime(hit["direction"], market_regime)
            if not ok_reg:
                logger.info("Skipped KB rule %s for %s: %s", kb_strat.strategy_id, sym, reg_reason)
                continue

            ok_daily, daily_reason, daily_tag = self._check_daily_alignment(
                sym,
                hit["direction"],
                float(hit["entry_price"]),
                float(hit["stop_loss"]),
            )
            if not ok_daily:
                logger.info("Skipped KB rule %s for %s: %s", kb_strat.strategy_id, sym, daily_reason)
                continue

            setup_tag = f"KB_{kb_strat.strategy_id.upper()[:28]}"
            extras: list[str] = []
            if "probability" in hit:
                extras.append(f"Win Prob: {float(hit['probability']):.1f}%")
            if "smc_context" in hit:
                extras.append(str(hit["smc_context"]))
            if "rvol" in hit and hit["rvol"] is not None:
                extras.append(f"RVOL: {float(hit['rvol']):.2f}x")
            if daily_tag:
                extras.append(daily_tag)
            prob_suffix = f" [{' | '.join(extras)}]" if extras else ""
            signal = StrategySignal(
                symbol=sym,
                direction=hit["direction"],
                timestamp=latest_ts,
                entry_price=float(hit["entry_price"]),
                orb_high=orb_high,
                orb_low=orb_low,
                vwap=round(latest_vwap, 2),
                volume=latest_volume,
                avg_volume_20=round(avg_vol_20, 2),
                volume_ratio=round(volume_ratio, 2),
                atr=round(float(hit.get("atr", latest_atr)), 4),
                ema_20=round(float(hit["entry_price"]) if np.isnan(latest_ema) else latest_ema, 2),
                premarket_sentiment=bias.sentiment,
                premarket_score=bias.score,
                catalyst=f"{bias.catalyst}{prob_suffix}",
                setup_type=setup_tag,
                suggested_stop_loss=float(hit["stop_loss"]),
                suggested_target_price=float(hit["target_price"]),
            )
            return StrategyEvaluation(
                symbol=sym,
                triggered=True,
                reason=f"Triggered {hit['direction']} via verified KB strategy '{kb_strat.name}'{prob_suffix}.",
                signal=signal,
                has_bullish_bias=bias.sentiment == "BULLISH",
                in_market_window=True,
                orb_breakout=False,
                above_vwap=float(hit["entry_price"]) > latest_vwap,
                volume_confirmed=volume_ratio > self.settings.volume_spike_multiplier,
            )

        return None

    @property
    def watchlist(self) -> dict[str, WatchlistItem]:
        return self._watchlist

    def reload_watchlist(self, watchlist_path: str | Path | None = None) -> dict[str, WatchlistItem]:
        """Reload watchlist_today.json from disk."""
        path = Path(watchlist_path) if watchlist_path else self.settings.watchlist_path
        self._watchlist = load_watchlist(path)
        return self._watchlist

    def swap_watchlist_symbol(self, old_symbol: str, new_item: WatchlistItem) -> None:
        """Replace an inactive watchlist stock with a researched reserve candidate."""
        old_key = old_symbol.strip().upper().removesuffix("-EQ")
        self._watchlist.pop(old_key, None)
        self._watchlist[new_item.symbol] = new_item

    def evaluate_symbol(
        self,
        symbol: str,
        candles_5m: pd.DataFrame,
        watchlist_item: WatchlistItem | None = None,
        market_regime: MarketRegime | None = None,
    ) -> StrategyEvaluation:
        """Evaluate completed 5m candles for a single NSE equity symbol."""
        sym = symbol.strip().upper().removesuffix("-EQ")
        if self.settings.exclude_sectors and get_symbol_sector(sym) in self.settings.exclude_sectors:
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason=f"{sym} belongs to excluded sector ({get_symbol_sector(sym)}).",
            )
        bias = watchlist_item or self._watchlist.get(sym)
        if bias is None:
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason=f"{sym} is not in today's watchlist.",
            )

        has_bullish_bias = bias.sentiment == self.settings.required_premarket_sentiment
        has_bearish_bias = bias.sentiment == "BEARISH"
        is_neutral_bias = not (has_bullish_bias or has_bearish_bias)
        direction = "BUY" if has_bullish_bias else ("SELL" if has_bearish_bias else "BUY")

        df = normalize_candles_df(candles_5m)
        min_required = self.settings.volume_lookback + 1
        if len(df) < min_required:
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason=f"Insufficient 5m candles ({len(df)}/{min_required} required).",
                has_bullish_bias=has_bullish_bias,
            )

        latest_ts = df.index[-1].to_pydatetime()
        latest_time = latest_ts.time()
        session_date = latest_ts.date()
        session_df = df[(df.index.date == session_date) & (df.index.time >= self.settings.market_open)]
        latest_close = float(df.iloc[-1]["close"])
        min_px = self.settings.min_stock_price
        max_px = self.settings.max_stock_price
        price_ok = not ((min_px > 0 and latest_close < min_px) or (max_px > 0 and latest_close > max_px))

        if is_neutral_bias:
            if price_ok and (self.settings.market_open <= latest_time < self.settings.signal_cutoff) and not session_df.empty:
                n_vwap = float(compute_session_vwap(session_df).iloc[-1])
                n_atr = float(compute_atr(df, period=self.settings.atr_period).iloc[-1])
                n_ema = float(compute_ema(df["close"], period=self.settings.ema_period).iloc[-1])
                n_avg_vol = float(df["volume"].iloc[-(self.settings.volume_lookback + 1) : -1].mean())
                n_vol = float(df.iloc[-1]["volume"])
                if not np.isnan(n_vwap) and not np.isnan(n_atr) and n_atr > 0 and n_avg_vol > 0:
                    kb_neutral = self._evaluate_verified_kb(
                        sym=sym,
                        df=df,
                        bias=bias,
                        orb_high=float(session_df["high"].max()),
                        orb_low=float(session_df["low"].min()),
                        latest_vwap=n_vwap,
                        latest_volume=n_vol,
                        avg_vol_20=n_avg_vol,
                        volume_ratio=n_vol / n_avg_vol,
                        latest_atr=n_atr,
                        latest_ema=n_ema,
                        market_regime=market_regime,
                    )
                    if kb_neutral is not None:
                        return kb_neutral
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason=f"Pre-market bias is {bias.sentiment} (requires BULLISH or BEARISH).",
                has_bullish_bias=False,
            )

        in_market_window = self.settings.orb_end <= latest_time < self.settings.signal_cutoff
        if not in_market_window:
            if price_ok and (self.settings.market_open <= latest_time < self.settings.signal_cutoff) and not session_df.empty:
                early_vwap = float(compute_session_vwap(session_df).iloc[-1])
                early_atr = float(compute_atr(df, period=self.settings.atr_period).iloc[-1])
                early_ema = float(compute_ema(df["close"], period=self.settings.ema_period).iloc[-1])
                early_avg_vol = float(df["volume"].iloc[-(self.settings.volume_lookback + 1) : -1].mean())
                early_vol = float(df.iloc[-1]["volume"])
                if not np.isnan(early_vwap) and not np.isnan(early_atr) and early_atr > 0 and early_avg_vol > 0:
                    kb_early = self._evaluate_verified_kb(
                        sym=sym,
                        df=df,
                        bias=bias,
                        orb_high=float(session_df["high"].max()),
                        orb_low=float(session_df["low"].min()),
                        latest_vwap=early_vwap,
                        latest_volume=early_vol,
                        avg_vol_20=early_avg_vol,
                        volume_ratio=early_vol / early_avg_vol,
                        latest_atr=early_atr,
                        latest_ema=early_ema,
                        market_regime=market_regime,
                    )
                    if kb_early is not None:
                        return kb_early
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason=f"Candle timestamp {latest_ts.strftime('%H:%M')} IST is outside post-ORB signal window (09:30–15:15).",
                has_bullish_bias=has_bullish_bias,
                in_market_window=False,
            )

        if session_df.empty:
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason="No session candles found for current trading day.",
                has_bullish_bias=has_bullish_bias,
                in_market_window=True,
            )

        orb_df = session_df[
            (session_df.index.time >= self.settings.market_open)
            & (session_df.index.time < self.settings.orb_end)
        ]
        if orb_df.empty:
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason="Missing 15-minute Opening Range candles (09:15–09:30 IST).",
                has_bullish_bias=has_bullish_bias,
                in_market_window=True,
            )

        orb_high = float(orb_df["high"].max())
        orb_low = float(orb_df["low"].min())

        vwap_series = compute_session_vwap(session_df)
        latest_vwap = float(vwap_series.iloc[-1])

        atr_series = compute_atr(df, period=self.settings.atr_period)
        latest_atr = float(atr_series.iloc[-1])

        ema_series = compute_ema(df["close"], period=self.settings.ema_period)
        latest_ema = float(ema_series.iloc[-1])

        prior_volumes = df["volume"].iloc[-(self.settings.volume_lookback + 1) : -1]
        avg_vol_20 = float(prior_volumes.mean())

        latest_bar = df.iloc[-1]
        latest_close = float(latest_bar["close"])
        latest_volume = float(latest_bar["volume"])

        min_px = self.settings.min_stock_price
        max_px = self.settings.max_stock_price
        if (min_px > 0 and latest_close < min_px) or (max_px > 0 and latest_close > max_px):
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason=f"Price ₹{latest_close:.2f} outside configured filter (₹{min_px:.0f}–₹{max_px:.0f}).",
                has_bullish_bias=has_bullish_bias,
                in_market_window=True,
            )

        if np.isnan(latest_vwap) or np.isnan(latest_atr) or latest_atr <= 0 or avg_vol_20 <= 0:
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason="Indicators not ready (zero/NaN VWAP, ATR, or baseline volume).",
                has_bullish_bias=has_bullish_bias,
                in_market_window=True,
            )

        volume_ratio = latest_volume / avg_vol_20
        volume_confirmed = volume_ratio > self.settings.volume_spike_multiplier

        if direction == "BUY":
            orb_break = latest_close > orb_high
            vwap_aligned = latest_close > latest_vwap
        else:
            orb_break = latest_close < orb_low
            vwap_aligned = latest_close < latest_vwap

        setup_type: str | None = None
        orb_regime_block: str = ""
        if not self.settings.pure_smc_only and orb_break and vwap_aligned and volume_confirmed:
            ok_reg, reg_reason = _momentum_allowed_by_regime(direction, market_regime)
            if ok_reg:
                setup_type = "ORB_BREAKOUT" if direction == "BUY" else "ORB_BREAKDOWN"
            else:
                orb_regime_block = reg_reason
                logger.info("ORB signal filtered for %s: %s", sym, reg_reason)

        if setup_type is None:
            # Prefer verified KB/SMC/Price-Action strategies (and run ONLY those in pure_smc_only mode).
            kb_eval = self._evaluate_verified_kb(
                sym=sym,
                df=df,
                bias=bias,
                orb_high=orb_high,
                orb_low=orb_low,
                latest_vwap=latest_vwap,
                latest_volume=latest_volume,
                avg_vol_20=avg_vol_20,
                volume_ratio=volume_ratio,
                latest_atr=latest_atr,
                latest_ema=latest_ema,
                market_regime=market_regime,
            )
            if kb_eval is not None:
                return kb_eval

            if self.settings.pure_smc_only:
                return StrategyEvaluation(
                    symbol=sym,
                    triggered=False,
                    reason="No SMC / Liquidity / Price Action setup triggered.",
                    has_bullish_bias=has_bullish_bias,
                    in_market_window=True,
                    orb_breakout=orb_break,
                    above_vwap=vwap_aligned,
                    volume_confirmed=volume_confirmed,
                )

            if self.settings.strategy_mode == "balanced":
                ok_reg, reg_reason = _momentum_allowed_by_regime(direction, market_regime)
                if not ok_reg:
                    return StrategyEvaluation(
                        symbol=sym,
                        triggered=False,
                        reason=reg_reason,
                        has_bullish_bias=has_bullish_bias,
                        in_market_window=True,
                        orb_breakout=orb_break,
                        above_vwap=vwap_aligned,
                        volume_confirmed=volume_confirmed,
                    )
                balanced_vol_ok = volume_ratio > self.settings.balanced_volume_multiplier
                if direction == "BUY":
                    prev_extreme = float(df.iloc[-2]["high"])
                    ema_aligned = not np.isnan(latest_ema) and latest_close > latest_ema
                    broke_prev = latest_close > prev_extreme
                else:
                    prev_extreme = float(df.iloc[-2]["low"])
                    ema_aligned = not np.isnan(latest_ema) and latest_close < latest_ema
                    broke_prev = latest_close < prev_extreme

                if vwap_aligned and ema_aligned and broke_prev and balanced_vol_ok:
                    setup_type = "VWAP_TREND"

        if setup_type is None:
            failed = []
            if not orb_break:
                op_txt = f"<= ORB high {orb_high:.2f}" if direction == "BUY" else f">= ORB low {orb_low:.2f}"
                failed.append(f"close {latest_close:.2f} {op_txt}")
            if not vwap_aligned:
                op_txt = "<=" if direction == "BUY" else ">="
                failed.append(f"close {latest_close:.2f} {op_txt} VWAP {latest_vwap:.2f}")
            if not volume_confirmed:
                failed.append(f"vol {volume_ratio:.2f}x <= {self.settings.volume_spike_multiplier:.2f}x")
            if orb_regime_block:
                failed.append(orb_regime_block)
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason=f"[{direction}] Confluence not met: " + "; ".join(failed),
                has_bullish_bias=has_bullish_bias,
                in_market_window=True,
                orb_breakout=orb_break,
                above_vwap=vwap_aligned,
                volume_confirmed=volume_confirmed,
            )

        sug_sl: float | None = None
        sug_tgt: float | None = None
        min_noise_floor = latest_close * 0.0055
        raw_atr_sl = latest_atr * self.settings.atr_sl_multiplier
        if setup_type == "VWAP_TREND" or raw_atr_sl < min_noise_floor:
            # Prevent tight midday 1.5*ATR micro-stops (e.g. 0.16%-0.45%) on both ORB and VWAP_TREND.
            min_risk = max(raw_atr_sl, min_noise_floor)
            tick = self.settings.tick_size
            sign = 1.0 if direction == "BUY" else -1.0
            entry_r = round(round(latest_close / tick) * tick, 2)
            sug_sl = round(round((entry_r - sign * min_risk) / tick) * tick, 2)
            sug_tgt = round(round((entry_r + sign * self.settings.risk_reward_ratio * abs(entry_r - sug_sl)) / tick) * tick, 2)
            if sug_tgt <= 0 or sug_sl <= 0:
                sug_sl = None
                sug_tgt = None

        sign_dir = 1.0 if direction == "BUY" else -1.0
        eff_sl = sug_sl if sug_sl is not None else (latest_close - sign_dir * latest_atr * self.settings.atr_sl_multiplier)
        ok_daily, daily_reason, daily_tag = self._check_daily_alignment(
            sym,
            direction,
            latest_close,
            eff_sl,
        )
        if not ok_daily:
            return StrategyEvaluation(
                symbol=sym,
                triggered=False,
                reason=daily_reason,
                has_bullish_bias=has_bullish_bias,
                in_market_window=True,
                orb_breakout=orb_break,
                above_vwap=vwap_aligned,
                volume_confirmed=volume_confirmed,
            )

        catalyst_txt = f"{bias.catalyst} {daily_tag}".strip() if daily_tag else bias.catalyst
        reason_txt = (
            f"Triggered {direction} [{setup_type}] (mode={self.settings.strategy_mode}) {daily_tag}".strip()
            if daily_tag
            else f"Triggered {direction} [{setup_type}] (mode={self.settings.strategy_mode})."
        )

        signal = StrategySignal(
            symbol=sym,
            direction=direction,
            timestamp=latest_ts,
            entry_price=latest_close,
            orb_high=orb_high,
            orb_low=orb_low,
            vwap=round(latest_vwap, 2),
            volume=latest_volume,
            avg_volume_20=round(avg_vol_20, 2),
            volume_ratio=round(volume_ratio, 2),
            atr=round(latest_atr, 4),
            ema_20=round(latest_close if np.isnan(latest_ema) else latest_ema, 2),
            premarket_sentiment=bias.sentiment,
            premarket_score=bias.score,
            catalyst=catalyst_txt,
            setup_type=setup_type,
            suggested_stop_loss=sug_sl,
            suggested_target_price=sug_tgt,
        )
        return StrategyEvaluation(
            symbol=sym,
            triggered=True,
            reason=reason_txt,
            signal=signal,
            has_bullish_bias=has_bullish_bias,
            in_market_window=True,
            orb_breakout=orb_break,
            above_vwap=vwap_aligned,
            volume_confirmed=volume_confirmed,
        )

    def evaluate_candle(self, symbol: str, candles_5m: pd.DataFrame) -> StrategySignal | None:
        """Convenience wrapper returning StrategySignal if triggered, else None."""
        return self.evaluate_symbol(symbol, candles_5m).signal

    def evaluate_watchlist(self, candles_by_symbol: Mapping[str, pd.DataFrame]) -> list[StrategySignal]:
        """Evaluate all watchlist stocks present in candles_by_symbol."""
        signals: list[StrategySignal] = []
        for sym in self._watchlist:
            df = candles_by_symbol.get(sym)
            if df is None or df.empty:
                continue
            signal = self.evaluate_candle(sym, df)
            if signal is not None:
                signals.append(signal)
        return signals
