"""Unit tests for 10-year daily historical knowledge base & Shoonya daily sync."""

from __future__ import annotations

import ast
import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from config.settings import IST, Settings
from core.daily_context import (
    compute_daily_context,
    load_daily_history,
    parse_kb_daily_datasets,
    parse_shoonya_daily_series,
    sync_daily_history_from_shoonya,
)
from core.shoonya_auth import resolve_nse_equity_tokens
from core.silent_tester import load_kb_strategies
from core.strategy import IntradayStrategy, WatchlistItem
from core.universe import get_symbol_sector, is_liquid_nse_symbol


def _build_5m_orb_breakout_df(entry_price: float = 520.0) -> pd.DataFrame:
    base = datetime(2026, 12, 10, 9, 15, tzinfo=IST)
    rows = []
    # 20 warmup bars from prior session + 3 ORB bars + 1 breakout bar
    prior = datetime(2026, 12, 9, 13, 30, tzinfo=IST)
    for i in range(20):
        ts = prior + timedelta(minutes=5 * i)
        rows.append(
            {
                "timestamp": ts,
                "open": entry_price - 6.0,
                "high": entry_price - 3.0,
                "low": entry_price - 8.0,
                "close": entry_price - 5.0,
                "volume": 10000.0,
            }
        )
    for i in range(3):
        ts = base + timedelta(minutes=5 * i)
        rows.append(
            {
                "timestamp": ts,
                "open": entry_price - 5.0,
                "high": entry_price - 2.0,
                "low": entry_price - 7.0,
                "close": entry_price - 3.0,
                "volume": 12000.0,
            }
        )
    # 09:30 breakout bar
    rows.append(
        {
            "timestamp": base + timedelta(minutes=15),
            "open": entry_price - 3.0,
            "high": entry_price + 1.0,
            "low": entry_price - 3.5,
            "close": entry_price,
            "volume": 35000.0,
        }
    )
    return pd.DataFrame(rows)


def _build_daily_trend_df(uptrend: bool, days: int = 240, end_price: float = 520.0) -> pd.DataFrame:
    start = datetime(2026, 1, 1)
    rows = []
    for i in range(days):
        dt = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        if uptrend:
            px = end_price - (days - 1 - i) * 0.6
        else:
            px = end_price + (days - 1 - i) * 0.6
        rows.append(
            {
                "date": dt,
                "open": round(px - 1.5, 2),
                "high": round(px + 2.5, 2),
                "low": round(px - 2.5, 2),
                "close": round(px, 2),
                "volume": 5_000_000,
            }
        )
    return pd.DataFrame(rows)


def test_knowledge_base_tata_motors_10y_csv_and_preamble_parsing() -> None:
    kb_map = parse_kb_daily_datasets("knowledge_base.md")
    assert "TATAMOTORS" in kb_map
    assert "TMPV" in kb_map
    assert "TMCV" in kb_map

    df_tata = load_daily_history("TATAMOTORS")
    assert len(df_tata) >= 2400
    assert df_tata["date"].iloc[0] == "2016-12-12"
    assert df_tata["date"].iloc[-1] >= "2026-12-10"

    df_tmcv = load_daily_history("TMCV")
    assert len(df_tmcv) >= 260

    # Ensure preamble did not break strategy parsing in knowledge_base.md
    strategies = load_kb_strategies("knowledge_base.md")
    assert len(strategies) >= 13
    assert strategies[0].strategy_id.startswith("strategy_01")

    assert is_liquid_nse_symbol("TMPV")
    assert is_liquid_nse_symbol("TMCV")
    assert get_symbol_sector("TMPV") == "AUTO"

    basket = (
        "HDFCBANK", "ICICIBANK", "AXISBANK", "BAJFINANCE", "HOMEFIRST",
        "BSE", "DIXON", "ADANIPORTS", "CUMMINSIND", "FORTIS",
        "INDGN", "COFORGE", "GAIL", "CROMPTON", "JPL",
    )
    for sym in basket:
        assert sym in kb_map, f"{sym} missing from knowledge_base.md"
        assert is_liquid_nse_symbol(sym), f"{sym} missing from liquid universe"
        df_sym = load_daily_history(sym)
        assert not df_sym.empty, f"{sym} daily history empty"
        assert len(df_sym) >= 20, f"{sym} daily history too short"


def test_shoonya_daily_series_sync_merges_with_10y_kb(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_hist"
    kb_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"date": "2026-12-08", "open": 250.0, "high": 255.0, "low": 249.0, "close": 254.0, "volume": 1000},
            {"date": "2026-12-09", "open": 254.0, "high": 258.0, "low": 252.0, "close": 257.0, "volume": 1200},
        ]
    ).to_csv(kb_dir / "TMPV_1d.csv", index=False)

    api = MagicMock()
    api.get_daily_price_series.return_value = [
        json.dumps({"time": "10-Dec-2026", "into": "257.0", "inth": "262.0", "intl": "255.5", "intc": "260.0", "intv": "2500"}),
        {"time": "11-Dec-2026", "into": "260.0", "inth": "265.0", "intl": "259.0", "intc": "264.0", "intv": "3100"},
    ]

    cache_dir = tmp_path / "data_hist"
    synced = sync_daily_history_from_shoonya(
        api,
        {"NSE|1234": {"exchange": "NSE", "token": "1234", "symbol": "TATAMOTORS", "tsym": "TMPV-EQ"}},
        cache_dir=cache_dir,
        kb_dir=kb_dir,
        kb_path=tmp_path / "missing_kb.md",
    )
    assert "TATAMOTORS" in synced
    merged = synced["TATAMOTORS"]
    assert list(merged["date"]) == ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]
    assert float(merged.iloc[-1]["close"]) == 264.0
    assert (cache_dir / "TATAMOTORS_1d.csv").exists()

    parsed = parse_shoonya_daily_series(api.get_daily_price_series.return_value)
    assert len(parsed) == 2


def test_daily_context_blocks_downtrend_buy_and_enriches_uptrend_buy(tmp_path: Path) -> None:
    daily_dir = tmp_path / "daily"
    daily_dir.mkdir(parents=True)

    # 1. Downtrend blocks BUY
    _build_daily_trend_df(uptrend=False, end_price=518.0).to_csv(daily_dir / "TMPV_1d.csv", index=False)
    settings = Settings(
        daily_historical_dir=daily_dir,
        kb_historical_dir=tmp_path / "empty_kb",
        knowledge_base_path=tmp_path / "empty_kb.md",
        pure_smc_only=False,
        strategy_mode="strict",
        min_stock_price=0.0,
        max_stock_price=5000.0,
        use_daily_context=True,
    )
    wl = {"TATAMOTORS": WatchlistItem("TATAMOTORS", "BULLISH", 0.9, 0.9, "Auto sales beat")}
    strat = IntradayStrategy(settings=settings, watchlist=wl)
    candles = _build_5m_orb_breakout_df(entry_price=520.0)

    blocked = strat.evaluate_symbol("TATAMOTORS", candles)
    assert not blocked.triggered
    assert "DOWNTREND" in blocked.reason

    # 2. Uptrend too close below 52W resistance blocks trap BUY
    _build_daily_trend_df(uptrend=True, end_price=518.0).to_csv(daily_dir / "TMPV_1d.csv", index=False)
    strat.refresh_daily_context("TATAMOTORS")
    trap_blocked = strat.evaluate_symbol("TATAMOTORS", candles)
    assert not trap_blocked.triggered
    assert "resistance" in trap_blocked.reason.lower()

    # 3. Uptrend breaking cleanly above 52W high allows BUY and attaches [10Y Daily: ...] tag
    _build_daily_trend_df(uptrend=True, end_price=512.0).to_csv(daily_dir / "TMPV_1d.csv", index=False)
    strat.refresh_daily_context("TATAMOTORS")
    allowed = strat.evaluate_symbol("TATAMOTORS", candles)
    assert allowed.triggered
    assert allowed.signal is not None
    assert "[10Y Daily: UPTREND" in allowed.signal.catalyst

    # 4. Direct compute_daily_context check
    ctx = compute_daily_context(_build_daily_trend_df(uptrend=True, end_price=512.0), current_price=520.0, symbol="TATAMOTORS")
    assert ctx is not None
    assert ctx.trend_regime == "UPTREND"


def test_resolve_nse_equity_tokens_tatamotors_falls_back_to_tmpv_and_readonly() -> None:
    api = MagicMock()
    api.searchscrip.side_effect = [
        {"stat": "Ok", "values": []},  # TATAMOTORS-EQ
        {"stat": "Ok", "values": []},  # TATAMOTORS
        {"stat": "Ok", "values": [{"exch": "NSE", "token": "3456", "tsym": "TMPV-EQ"}]},  # TMPV-EQ
    ]
    res = resolve_nse_equity_tokens(api, ["TATAMOTORS"])
    assert res == {
        "NSE|3456": {
            "exchange": "NSE",
            "token": "3456",
            "symbol": "TATAMOTORS",
            "tsym": "TMPV-EQ",
        }
    }

    source = Path("core/daily_context.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    forbidden = {"place_order", "modify_order", "cancel_order", "exit_order", "subscribe_orders"}
    assert called_attrs.isdisjoint(forbidden)
