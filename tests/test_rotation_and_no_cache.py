"""Tests for fresh premarket research (no cache) and 1-hour no-signal stock rotation."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from config.settings import IST, Settings
from core.premarket_ai import NewsItem, StockMention, rank_watchlist, run_premarket_pipeline
from core.shoonya_feed import FeedType, ShoonyaWebSocketFeed
from core.strategy import WatchlistItem, load_reserve_pool
from main import TradingBotOrchestrator


def test_rank_watchlist_excludes_previous_and_pipeline_saves_reserve_pool(tmp_path: Path, monkeypatch) -> None:
    mentions = [
        StockMention(f"STOCK{i}", "BULLISH", 0.95 - i * 0.01, f"Catalyst {i}", ["ET"])
        for i in range(6)
    ]

    # Excluding STOCK0 & STOCK1 shifts to a completely new set of stocks
    fresh = rank_watchlist(mentions, top_n=2, exclude_symbols={"STOCK0", "STOCK1"})
    assert [w.symbol for w in fresh] == ["STOCK2", "STOCK3"]

    cfg_path = tmp_path / "sources.json"
    cfg_path.write_text(json.dumps({"settings": {"top_n": 2}, "rss_feeds": [], "youtube_channels": []}), encoding="utf-8")
    out_path = tmp_path / "watchlist_today.json"

    monkeypatch.setattr(
        "core.premarket_ai.fetch_rss_headlines",
        lambda *a, **k: [NewsItem("ET", "Title", "Summary", datetime.now(IST), "https://x")],
    )
    monkeypatch.setattr("core.premarket_ai.fetch_youtube_transcripts", lambda *a, **k: [])
    monkeypatch.setattr(
        "core.premarket_ai.analyze_batches",
        lambda *a, **k: (mentions, "groq", "mock-model"),
    )

    res = run_premarket_pipeline(sources_path=cfg_path, output_path=out_path, top_n=2)
    assert len(res["watchlist"]) == 2
    assert len(res["reserve_pool"]) == 4
    reserve = load_reserve_pool(out_path)
    assert [r.symbol for r in reserve] == ["STOCK2", "STOCK3", "STOCK4", "STOCK5"]


def test_run_premarket_fetches_fresh_by_default_without_cache_reuse(tmp_path: Path, monkeypatch) -> None:
    wl_path = tmp_path / "watchlist_today.json"
    today_str = datetime(2026, 12, 8, 10, 0, tzinfo=IST).strftime("%Y-%m-%d")
    wl_path.write_text(
        json.dumps({"date_ist": today_str, "watchlist": [{"symbol": "OLDSTOCK", "sentiment": "BULLISH"}]}),
        encoding="utf-8",
    )

    calls: list[dict] = []

    def _fake_pipeline(**kwargs):
        calls.append(kwargs)
        wl_path.write_text(
            json.dumps({"date_ist": today_str, "watchlist": [{"symbol": "NEWSTOCK", "sentiment": "BULLISH", "score": 0.9, "confidence": 0.85, "catalyst": "Fresh news"}], "reserve_pool": []}),
            encoding="utf-8",
        )
        return {"date_ist": today_str, "watchlist": [{"symbol": "NEWSTOCK", "sentiment": "BULLISH", "score": 0.9, "catalyst": "Fresh news"}], "reserve_pool": []}

    monkeypatch.setattr("main.run_premarket_pipeline", _fake_pipeline)
    settings = Settings(
        watchlist_path=wl_path,
        signals_db_path=tmp_path / "s.db",
        dedup_cache_path=tmp_path / "d.json",
    )
    bot = TradingBotOrchestrator(settings=settings, headless=True, notifier=MagicMock())
    res = bot.run_premarket(now_ist=datetime(2026, 12, 8, 10, 0, tzinfo=IST))
    assert len(calls) == 1
    assert "NEWSTOCK" in bot.strategy.watchlist
    assert "OLDSTOCK" not in bot.strategy.watchlist
    assert res["watchlist"][0]["symbol"] == "NEWSTOCK"


def test_rotate_stale_stocks_after_one_hour_replaces_via_reserve_and_skips_signaled(
    tmp_path: Path, monkeypatch
) -> None:
    wl_path = tmp_path / "watchlist_today.json"
    wl_path.write_text(
        json.dumps(
            {
                "date_ist": "2026-12-08",
                "watchlist": [
                    {"symbol": "STALE_CO", "sentiment": "BULLISH", "score": 0.9, "confidence": 0.85, "catalyst": "Old"},
                    {"symbol": "ACTIVE_SIG", "sentiment": "BULLISH", "score": 0.9, "confidence": 0.85, "catalyst": "Alerted"},
                ],
                "reserve_pool": [
                    {"symbol": "HIGH_PX", "sentiment": "BULLISH", "score": 0.85, "confidence": 0.8, "catalyst": "Expensive"},
                    {"symbol": "FRESH_CO", "sentiment": "BEARISH", "score": 0.82, "confidence": 0.8, "catalyst": "Fresh Bearish"},
                ],
            }
        ),
        encoding="utf-8",
    )

    notifier = MagicMock()
    settings = Settings(
        watchlist_path=wl_path,
        signals_db_path=tmp_path / "s.db",
        dedup_cache_path=tmp_path / "d.json",
        min_stock_price=0.0,
        max_stock_price=2000.0,
        stock_stale_minutes=60,
    )
    bot = TradingBotOrchestrator(settings=settings, headless=True, notifier=notifier)
    bot._reserve_pool = load_reserve_pool(wl_path)

    fake_api = MagicMock()
    bot._api = fake_api
    inst_map = {
        "NSE|101": {"exchange": "NSE", "token": "101", "symbol": "STALE_CO", "tsym": "STALE_CO-EQ"},
        "NSE|102": {"exchange": "NSE", "token": "102", "symbol": "ACTIVE_SIG", "tsym": "ACTIVE_SIG-EQ"},
    }
    feed = ShoonyaWebSocketFeed(api=fake_api, instruments=inst_map)
    feed._connected_event.set()
    bot._feed = feed
    bot._active_instruments = dict(inst_map)

    base_t = datetime(2026, 12, 8, 9, 30, tzinfo=IST)
    df_stale = pd.DataFrame([{"open": 800.0, "high": 805.0, "low": 795.0, "close": 802.0, "volume": 1000.0}], index=[base_t])
    df_active = pd.DataFrame([{"open": 500.0, "high": 505.0, "low": 495.0, "close": 502.0, "volume": 1000.0}], index=[base_t])
    bot._candles_5m = {"STALE_CO": df_stale, "ACTIVE_SIG": df_active}
    bot._watch_started_at = {"STALE_CO": base_t, "ACTIVE_SIG": base_t}

    # ACTIVE_SIG already had a signal today -> must NOT be replaced even after 65m
    bot.risk_manager._alerted_by_date["2026-12-08"] = {"ACTIVE_SIG"}

    def _fake_resolve(_api, syms):
        out = {}
        for s in syms:
            tok = "201" if s == "HIGH_PX" else "202"
            out[f"NSE|{tok}"] = {"exchange": "NSE", "token": tok, "symbol": s, "tsym": f"{s}-EQ"}
        return out

    def _fake_seed(_api, insts):
        out = {}
        for meta in insts.values():
            sym = meta["symbol"]
            px = 3500.0 if sym == "HIGH_PX" else 950.0
            out[sym] = pd.DataFrame([{"open": px, "high": px + 5, "low": px - 5, "close": px, "volume": 2000.0}], index=[base_t + timedelta(minutes=60)])
        return out

    monkeypatch.setattr("main.resolve_nse_equity_tokens", _fake_resolve)
    monkeypatch.setattr("main.seed_historical_5m_candles", _fake_seed)

    # Before 60 minutes (10:15 IST) -> no rotation
    assert bot.rotate_stale_stocks(now_ist=base_t + timedelta(minutes=45)) == []

    # After 65 minutes (10:35 IST) -> STALE_CO replaced with FRESH_CO (skipping HIGH_PX > 2000)
    swaps = bot.rotate_stale_stocks(now_ist=base_t + timedelta(minutes=65))
    assert swaps == [("STALE_CO", "FRESH_CO")]
    assert "FRESH_CO" in bot.strategy.watchlist
    assert "STALE_CO" not in bot.strategy.watchlist
    assert "ACTIVE_SIG" in bot.strategy.watchlist
    fake_api.unsubscribe.assert_called_once_with(["NSE|101"], feed_type=FeedType.TOUCHLINE)
    fake_api.subscribe.assert_called_once_with(["NSE|202"], feed_type=FeedType.TOUCHLINE)
    assert any("AUTO STOCK ROTATION" in call.args[0] for call in notifier.send_message.call_args_list)
