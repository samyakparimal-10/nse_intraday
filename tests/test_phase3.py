"""Unit tests for Phase 3: Intraday Strategy Engine & Risk Manager."""

from __future__ import annotations

import ast
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from config.settings import IST, Settings
from core.risk_manager import RiskManager, RiskValidationError, round_to_tick
from core.strategy import IntradayStrategy, WatchlistItem, load_watchlist


def _make_5m_bars(
    breakout_close: float = 2530.0,
    breakout_volume: float = 25000.0,
    breakout_time: datetime | None = None,
    orb_high: float = 2515.0,
    prior_day_vwap_spike: float = 0.0,
) -> pd.DataFrame:
    """Build 18 prior-day warmup bars + today's 09:15, 09:20, 09:25 ORB + breakout bar."""
    rows: list[dict] = []

    # 18 prior-day bars (Dec 4, 2026) for ATR(14) + 20-period volume baseline.
    prev_start = datetime(2026, 12, 4, 14, 0, tzinfo=IST)
    for i in range(18):
        ts = prev_start + timedelta(minutes=5 * i)
        base = 2490.0 + prior_day_vwap_spike
        rows.append(
            {
                "timestamp": ts,
                "open": base,
                "high": base + 8.0,
                "low": base - 4.0,
                "close": base + 2.0,
                "volume": 10000.0,
            }
        )

    # Today's 3 ORB bars (Dec 5, 2026: 09:15, 09:20, 09:25).
    today_open = datetime(2026, 12, 5, 9, 15, tzinfo=IST)
    for i in range(3):
        ts = today_open + timedelta(minutes=5 * i)
        rows.append(
            {
                "timestamp": ts,
                "open": 2500.0,
                "high": orb_high if i == 1 else 2510.0,
                "low": 2495.0,
                "close": 2505.0,
                "volume": 10000.0,
            }
        )

    # Breakout bar (defaults to 09:30 IST).
    brk_ts = breakout_time or datetime(2026, 12, 5, 9, 30, tzinfo=IST)
    rows.append(
        {
            "timestamp": brk_ts,
            "open": 2512.0,
            "high": max(breakout_close + 2.0, 2514.0),
            "low": 2510.0,
            "close": breakout_close,
            "volume": breakout_volume,
        }
    )

    df = pd.DataFrame(rows).set_index("timestamp")
    return df


def test_load_watchlist_reads_and_normalizes(tmp_path: Path) -> None:
    wl_file = tmp_path / "watchlist_today.json"
    wl_file.write_text(
        json.dumps(
            {
                "watchlist": [
                    {
                        "symbol": "RELIANCE-EQ",
                        "sentiment": "bullish",
                        "score": 0.92,
                        "confidence": 0.88,
                        "catalyst": "Order win",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_watchlist(wl_file)
    assert "RELIANCE" in loaded
    assert loaded["RELIANCE"].sentiment == "BULLISH"
    assert loaded["RELIANCE"].score == 0.92


def test_strategy_triggers_on_full_4_way_confluence() -> None:
    watchlist = {
        "RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.95, 0.90, "Major order win"),
    }
    strategy = IntradayStrategy(settings=Settings(), watchlist=watchlist)
    df = _make_5m_bars(breakout_close=2530.0, breakout_volume=25000.0)

    ev = strategy.evaluate_symbol("RELIANCE", df)
    assert ev.triggered is True
    assert ev.signal is not None
    assert ev.signal.symbol == "RELIANCE"
    assert ev.signal.direction == "BUY"
    assert ev.signal.orb_high == 2515.0
    assert ev.signal.entry_price == 2530.0
    assert ev.signal.entry_price > ev.signal.vwap
    assert ev.signal.volume_ratio == 2.5
    assert ev.signal.atr > 0


def test_strategy_vwap_resets_daily_ignoring_prior_day_spike() -> None:
    watchlist = {
        "RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.90, 0.85, "Catalyst"),
    }
    strategy = IntradayStrategy(settings=Settings(), watchlist=watchlist)
    # Prior day price was 4000 (+1510 spike), which would make VWAP > 2530 if VWAP failed to reset daily.
    df = _make_5m_bars(breakout_close=2530.0, breakout_volume=20000.0, prior_day_vwap_spike=1510.0)
    ev = strategy.evaluate_symbol("RELIANCE", df)
    assert ev.triggered is True
    assert ev.signal is not None
    assert ev.signal.vwap < 2530.0


def test_strategy_rejects_missing_confluence_conditions() -> None:
    watchlist = {
        "RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.90, 0.85, "Catalyst"),
        "SWIGGY": WatchlistItem("SWIGGY", "BEARISH", 0.85, 0.80, "Weak results"),
    }
    strategy = IntradayStrategy(settings=Settings(), watchlist=watchlist)

    # 1. Not in watchlist
    assert strategy.evaluate_symbol("TCS", _make_5m_bars()).triggered is False

    # 2. Non-bullish pre-market bias
    ev_bear = strategy.evaluate_symbol("SWIGGY", _make_5m_bars())
    assert ev_bear.triggered is False
    assert ev_bear.has_bullish_bias is False

    # 3. Outside market window (>= 15:15 IST)
    late_df = _make_5m_bars(breakout_time=datetime(2026, 12, 5, 15, 15, tzinfo=IST))
    ev_late = strategy.evaluate_symbol("RELIANCE", late_df)
    assert ev_late.triggered is False
    assert ev_late.in_market_window is False

    # 4. Close <= ORB high
    no_orb = _make_5m_bars(breakout_close=2514.0, orb_high=2515.0)
    ev_orb = strategy.evaluate_symbol("RELIANCE", no_orb)
    assert ev_orb.triggered is False
    assert ev_orb.orb_breakout is False

    # 5. Volume <= 1.5x 20-period average (baseline 10000 -> 15000 is 1.5x, not > 1.5x)
    low_vol = _make_5m_bars(breakout_close=2530.0, breakout_volume=15000.0)
    ev_vol = strategy.evaluate_symbol("RELIANCE", low_vol)
    assert ev_vol.triggered is False
    assert ev_vol.volume_confirmed is False

    # 6. Close > ORB high but <= session VWAP (huge prior ORB spike pulls VWAP above breakout close)
    df_vwap = _make_5m_bars(breakout_close=2516.0, breakout_volume=25000.0, orb_high=2515.0)
    # Inflate the 09:20 candle's low/close/volume so session VWAP sits above 2516 while orb_high stays 2515.
    ts_0920 = datetime(2026, 12, 5, 9, 20, tzinfo=IST)
    df_vwap.loc[ts_0920, "low"] = 2514.0
    df_vwap.loc[ts_0920, "close"] = 2515.0
    df_vwap.loc[ts_0920, "volume"] = 500000.0
    # Re-test with close = 2515.5 (> orb_high 2515.0) when ORB high=2515, VWAP ~ 2514.8 -> make ORB low=2514, high=2515, wait:
    # Set 09:15 bar high=2525? No, that raises ORB high. Instead, test close <= VWAP with orb_high=2500 and big 09:15 volume at 2520? Wait:
    # Let's explicitly make a bar where 09:15–09:25 traded around 2520 except orb_high=2515 -> impossible if close<=2520.
    # Instead: 09:15 high=2515, low=2514, close=2515, vol=500000 => typical=2514.67; breakout close=2514.50? No, then close <= orb_high.
    # Actually: if orb_high=2515 and 09:20 had low=2514, high=2515, close=2515, typical=2514.67; breakout bar high=2530, low=2510, close=2515.20 -> typical=(2530+2510+2515.2)/3=2518.4 -> session VWAP > 2515.2!
    df_vwap.loc[datetime(2026, 12, 5, 9, 30, tzinfo=IST), ["open", "high", "low", "close", "volume"]] = [
        2515.0,
        2545.0,
        2514.5,
        2515.2,
        250000.0,
    ]
    ev_vwap = strategy.evaluate_symbol("RELIANCE", df_vwap)
    assert ev_vwap.triggered is False
    assert ev_vwap.orb_breakout is True
    assert ev_vwap.above_vwap is False


def test_strategy_balanced_mode_triggers_vwap_trend_without_orb() -> None:
    watchlist = {"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.90, 0.85, "Catalyst")}
    balanced_settings = Settings(strategy_mode="balanced")
    strategy = IntradayStrategy(settings=balanced_settings, watchlist=watchlist)

    # Close (2514.0) is <= ORB high (2515.0) so strict fails,
    # yet Close > VWAP, > EMA20, > prev_high (2510), and Vol > 1.2x (13000 > 12000).
    df = _make_5m_bars(breakout_close=2514.0, breakout_volume=13000.0, orb_high=2515.0)
    ev = strategy.evaluate_symbol("RELIANCE", df)
    assert ev.triggered is True
    assert ev.signal is not None
    assert ev.signal.setup_type == "VWAP_TREND"


def test_strategy_bearish_triggers_sell_breakdown(tmp_path: Path) -> None:
    watchlist = {"SWIGGY": WatchlistItem("SWIGGY", "BEARISH", 0.90, 0.85, "Weak Q2 results")}
    strategy = IntradayStrategy(settings=Settings(), watchlist=watchlist)
    # Build breakdown below ORB low (2495) and below VWAP with 2.5x volume
    df = _make_5m_bars(breakout_close=2480.0, breakout_volume=25000.0)
    ts_0930 = datetime(2026, 12, 5, 9, 30, tzinfo=IST)
    df.loc[ts_0930, ["open", "high", "low", "close"]] = [2494.0, 2495.0, 2478.0, 2480.0]

    ev = strategy.evaluate_symbol("SWIGGY", df)
    assert ev.triggered is True
    assert ev.signal is not None
    assert ev.signal.direction == "SELL"
    assert ev.signal.setup_type == "ORB_BREAKDOWN"

    rm = RiskManager(dedup_cache_path=tmp_path / "d.json", signals_db_path=tmp_path / "s.db")
    plan = rm.evaluate_and_register(ev.signal)
    assert plan is not None
    assert plan.stop_loss > plan.entry_price > plan.target_price


def test_strategy_respects_min_and_max_stock_price_filter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from dataclasses import replace

    for var in ("MIN_STOCK_PRICE", "MAX_STOCK_PRICE", "MAX_CAPITAL_PER_TRADE", "DAILY_MAX_LOSS_R", "MAX_TRADES_PER_DAY", "MAX_OPEN_TRADES", "MAX_SECTOR_POSITIONS", "PURE_SMC_ONLY"):
        monkeypatch.delenv(var, raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    env_settings = Settings.from_env(env_path=empty_env)
    assert env_settings.min_stock_price == 100.0
    assert env_settings.max_stock_price == 5000.0
    assert env_settings.max_capital_per_trade == 2000.0
    assert env_settings.daily_max_loss_r == 0.0
    assert env_settings.max_trades_per_day == 0
    assert env_settings.pure_smc_only is True

    watchlist = {"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.90, 0.85, "Catalyst")}
    strategy = IntradayStrategy(settings=replace(env_settings, pure_smc_only=False), watchlist=watchlist)
    # 5230.0 exceeds 5000 max_stock_price
    df_high = _make_5m_bars(breakout_close=2530.0, breakout_volume=25000.0) + 2700.0
    df_high["volume"] = _make_5m_bars(breakout_close=2530.0, breakout_volume=25000.0)["volume"]
    ev_too_high = strategy.evaluate_symbol("RELIANCE", df_high)
    assert ev_too_high.triggered is False
    assert "outside configured filter" in ev_too_high.reason

    # 2530.0 fits inside 100–5000
    ev_ok = strategy.evaluate_symbol("RELIANCE", _make_5m_bars(breakout_close=2530.0, breakout_volume=25000.0))
    assert ev_ok.triggered is True


def test_risk_manager_atr_sl_1_to_2_rr_and_dedup(tmp_path: Path) -> None:
    assert round_to_tick(2530.03) == 2530.05
    assert round_to_tick(2530.02) == 2530.0

    dedup_file = tmp_path / "alerted.json"
    db_file = tmp_path / "signals.db"
    rm = RiskManager(dedup_cache_path=dedup_file, signals_db_path=db_file)

    watchlist = {"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.95, 0.90, "Order win")}
    strategy = IntradayStrategy(settings=Settings(), watchlist=watchlist)
    signal = strategy.evaluate_candle("RELIANCE", _make_5m_bars(breakout_close=2530.0, breakout_volume=25000.0))
    assert signal is not None

    plan = rm.evaluate_and_register(signal)
    assert plan is not None
    expected_sl = round_to_tick(plan.entry_price - 1.5 * signal.atr)
    assert plan.stop_loss == expected_sl
    expected_risk = round(plan.entry_price - plan.stop_loss, 2)
    assert plan.risk_per_share == expected_risk
    assert plan.target_price == round_to_tick(plan.entry_price + 2.0 * expected_risk)
    assert plan.risk_reward_ratio == pytest.approx(2.0, abs=0.02)

    # Duplicate alert on same stock & same day must be blocked.
    assert rm.evaluate_and_register(signal) is None
    assert rm.is_duplicate("RELIANCE", "2026-12-05") is True

    # Reloaded RiskManager from disk cache must also block duplicate.
    rm_restarted = RiskManager(dedup_cache_path=dedup_file, signals_db_path=db_file)
    assert rm_restarted.evaluate_and_register(signal) is None

    # Different day should be allowed.
    next_day_signal = strategy.evaluate_candle(
        "RELIANCE",
        _make_5m_bars().rename(index=lambda ts: ts + timedelta(days=1)),
    )
    assert next_day_signal is not None
    assert rm_restarted.evaluate_and_register(next_day_signal) is not None


def test_risk_manager_respects_sqlite_signals_table_and_validates_inputs(tmp_path: Path) -> None:
    db_file = tmp_path / "signals.db"
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE signals (symbol TEXT, date_ist TEXT)")
        conn.execute("INSERT INTO signals (symbol, date_ist) VALUES ('TCS', '2026-12-05')")
        conn.commit()

    rm = RiskManager(dedup_cache_path=tmp_path / "alerted.json", signals_db_path=db_file)
    assert rm.is_duplicate("TCS", "2026-12-05") is True

    with pytest.raises(RiskValidationError):
        rm.calculate_levels(entry_price=0.0, atr=10.0)
    with pytest.raises(RiskValidationError):
        rm.calculate_levels(entry_price=100.0, atr=0.0)


def test_phase3_has_no_order_placement_code() -> None:
    forbidden = {"place_order", "modify_order", "cancel_order", "exit_order", "subscribe_orders"}
    for rel_path in ("config/settings.py", "core/strategy.py", "core/risk_manager.py"):
        source = Path(rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source)
        called_attrs = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert called_attrs.isdisjoint(forbidden), f"Forbidden calls in {rel_path}: {called_attrs & forbidden}"
