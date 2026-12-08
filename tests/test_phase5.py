"""Unit tests for Phase 5: main.py orchestrator & deployment configuration."""

from __future__ import annotations

import ast
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from config.settings import IST, Settings
from core.shoonya_feed import Candle
from main import (
    TradingBotOrchestrator,
    is_trading_day,
    parse_shoonya_tpseries,
    run_local_simulation,
    seed_historical_5m_candles,
)


def test_parse_shoonya_tpseries_sorts_and_deduplicates() -> None:
    rows = [
        {
            "time": "05-12-2026 09:20:00",
            "into": "2505.0",
            "inth": "2512.0",
            "intl": "2501.0",
            "intc": "2510.0",
            "intv": "12000",
        },
        {
            "time": "05-12-2026 09:15:00",
            "into": "2500.0",
            "inth": "2508.0",
            "intl": "2498.0",
            "intc": "2505.0",
            "intv": "10000",
        },
    ]
    df = parse_shoonya_tpseries(rows)
    assert len(df) == 2
    assert list(df["close"]) == [2505.0, 2510.0]
    assert df.index[0].tzinfo is not None


def test_seed_historical_5m_candles_uses_tpseries() -> None:
    api = MagicMock()
    api.get_time_price_series.return_value = [
        {
            "time": "05-12-2026 09:15:00",
            "into": "100.0",
            "inth": "102.0",
            "intl": "99.0",
            "intc": "101.0",
            "intv": "5000",
        }
    ]
    instruments = {"NSE|2885": {"exchange": "NSE", "token": "2885", "symbol": "RELIANCE", "tsym": "RELIANCE-EQ"}}
    seeded = seed_historical_5m_candles(api, instruments)
    assert "RELIANCE" in seeded
    assert len(seeded["RELIANCE"]) == 1
    api.get_time_price_series.assert_called_once()


def test_is_trading_day() -> None:
    friday = datetime(2026, 12, 4, 9, 15, tzinfo=IST)
    saturday = datetime(2026, 12, 5, 9, 15, tzinfo=IST)
    assert is_trading_day(friday) is True
    assert is_trading_day(saturday) is False


def test_orchestrator_end_to_end_candle_to_telegram_and_eod(tmp_path: Path) -> None:
    wl_path = tmp_path / "watchlist_today.json"
    wl_path.write_text(
        json.dumps(
            {
                "date_ist": "2026-12-05",
                "watchlist": [
                    {
                        "rank": 1,
                        "symbol": "RELIANCE",
                        "sentiment": "BULLISH",
                        "score": 0.95,
                        "confidence": 0.9,
                        "catalyst": "Major order win",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    settings = Settings(
        watchlist_path=wl_path,
        signals_db_path=tmp_path / "signals.db",
        dedup_cache_path=tmp_path / "alerted.json",
    )
    notifier = MagicMock()
    bot = TradingBotOrchestrator(settings=settings, headless=True, notifier=notifier)

    # Seed 21 prior bars (18 prior day + 3 ORB)
    base_rows = []
    for i in range(18):
        base_rows.append(
            {
                "timestamp": datetime(2026, 12, 4, 14, 0, tzinfo=IST) + pd.Timedelta(minutes=5 * i),
                "open": 2490.0,
                "high": 2498.0,
                "low": 2486.0,
                "close": 2492.0,
                "volume": 10000.0,
            }
        )
    for i in range(3):
        base_rows.append(
            {
                "timestamp": datetime(2026, 12, 5, 9, 15, tzinfo=IST) + pd.Timedelta(minutes=5 * i),
                "open": 2500.0,
                "high": 2515.0 if i == 1 else 2510.0,
                "low": 2495.0,
                "close": 2505.0,
                "volume": 10000.0,
            }
        )
    bot._candles_5m["RELIANCE"] = pd.DataFrame(base_rows).set_index("timestamp")

    # 5m breakout bar triggers signal + trade card
    bot.handle_closed_candle(
        Candle(
            instrument="NSE|2885",
            exchange="NSE",
            token="2885",
            symbol="RELIANCE",
            timeframe="5m",
            timestamp=datetime(2026, 12, 5, 9, 30, tzinfo=IST),
            open=2512.0,
            high=2532.0,
            low=2510.0,
            close=2530.0,
            volume=25000.0,
            tick_count=40,
        )
    )
    notifier.send_trade_card.assert_called_once()

    # 1m candle hits target -> outcome alert
    open_sigs = bot.tracker.get_open_signals("2026-12-05")
    assert len(open_sigs) == 1
    target_px = open_sigs[0].target_price
    bot.handle_closed_candle(
        Candle(
            instrument="NSE|2885",
            exchange="NSE",
            token="2885",
            symbol="RELIANCE",
            timeframe="1m",
            timestamp=datetime(2026, 12, 5, 9, 36, tzinfo=IST),
            open=2530.0,
            high=target_px + 1.0,
            low=2529.0,
            close=target_px,
            volume=4000.0,
            tick_count=10,
        )
    )
    notifier.send_outcome_alert.assert_called_once()

    bot.send_eod_report("2026-12-05")
    notifier.send_eod_scorecard.assert_called_once()

    pulse = bot.build_market_pulse()
    assert pulse is not None
    assert "RELIANCE" in pulse
    assert "ORB:" in pulse

    levels = bot.build_startup_levels()
    assert len(levels) == 1
    assert levels[0]["symbol"] == "RELIANCE"
    assert levels[0]["direction"] == "BUY"
    assert levels[0]["target"] > levels[0]["entry"] > levels[0]["stop_loss"]

    # Reusing existing watchlist for today still pushes analyzed recommendations to Telegram
    bot.run_premarket(force=False, now_ist=datetime(2026, 12, 5, 9, 10, tzinfo=IST))
    assert notifier.send_message.called
    sent_text = notifier.send_message.call_args.args[0]
    assert "ANALYZED NSE STOCK RECOMMENDATIONS" in sent_text
    assert "RELIANCE" in sent_text


def test_filter_instruments_by_price_range(tmp_path: Path) -> None:
    settings = Settings(
        watchlist_path=tmp_path / "wl.json",
        signals_db_path=tmp_path / "s.db",
        dedup_cache_path=tmp_path / "d.json",
        min_stock_price=0.0,
        max_stock_price=2000.0,
    )
    bot = TradingBotOrchestrator(settings=settings, headless=True, notifier=MagicMock())
    instruments = {
        "NSE|1": {"exchange": "NSE", "token": "1", "symbol": "CHEAP", "tsym": "CHEAP-EQ"},
        "NSE|2": {"exchange": "NSE", "token": "2", "symbol": "MID", "tsym": "MID-EQ"},
        "NSE|3": {"exchange": "NSE", "token": "3", "symbol": "EXPENSIVE", "tsym": "EXPENSIVE-EQ"},
    }
    ts = [datetime(2026, 12, 7, 9, 15, tzinfo=IST)]
    seeded = {
        "CHEAP": pd.DataFrame([{"open": 400.0, "high": 405.0, "low": 398.0, "close": 402.0, "volume": 1000.0}], index=ts),
        "MID": pd.DataFrame([{"open": 1700.0, "high": 1710.0, "low": 1695.0, "close": 1705.0, "volume": 1000.0}], index=ts),
        "EXPENSIVE": pd.DataFrame([{"open": 3500.0, "high": 3520.0, "low": 3490.0, "close": 3510.0, "volume": 1000.0}], index=ts),
    }
    kept_inst, kept_seeded = bot._filter_instruments_by_price(instruments, seeded)
    assert list(kept_inst.keys()) == ["NSE|1", "NSE|2"]
    assert list(kept_seeded.keys()) == ["CHEAP", "MID"]


def test_local_simulation_and_deploy_files() -> None:
    res = run_local_simulation(send_telegram=False)
    assert res["total_signals"] == 1
    assert res["target_hits"] == 1
    assert res["win_rate_pct"] == 100.0

    service_text = Path("deploy/nse-bot.service").read_text(encoding="utf-8")
    assert "main.py --headless" in service_text
    assert "Asia/Kolkata" in service_text
    assert Path("deploy/Procfile").read_text(encoding="utf-8").strip() == "worker: python main.py --headless"


def test_main_has_no_order_placement_or_quote_polling() -> None:
    forbidden = {"place_order", "modify_order", "cancel_order", "exit_order", "subscribe_orders", "get_quotes"}
    source = Path("main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert called_attrs.isdisjoint(forbidden), f"Forbidden calls in main.py: {called_attrs & forbidden}"
