"""Unit tests for knowledge_base research pipeline (rule_extractor + backtester)."""

from __future__ import annotations

import ast
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from config.settings import IST
from core.backtester import (
    DEFAULT_SLIPPAGE_TAX_PCT,
    backtest_symbol,
    fetch_shoonya_5m_history,
    run_backtest_pipeline,
)
from core.rule_extractor import (
    RuleExtractionError,
    normalize_and_validate_strategy,
    process_inbox,
    read_transcript_file,
)


def _build_multi_day_5m_data(num_days: int = 60, winning: bool = True) -> pd.DataFrame:
    """Create multi-day 5m NSE bars with deterministic ORB+VWAP+Volume breakout setups."""
    rows: list[dict] = []
    start_day = datetime(2026, 9, 1, 9, 15, tzinfo=IST)

    day_offset = 0
    trading_days_built = 0
    while trading_days_built < num_days:
        day_dt = start_day + timedelta(days=day_offset)
        day_offset += 1
        if day_dt.weekday() >= 5:
            continue
        trading_days_built += 1

        # Build 09:15 to 10:15 (12 bars per day: 3 ORB + breakout + follow-through)
        for bar_idx in range(12):
            ts = day_dt + timedelta(minutes=5 * bar_idx)
            if bar_idx < 3:
                # 15m Opening Range: 995 - 1005
                rows.append(
                    {
                        "timestamp": ts,
                        "open": 1000.0,
                        "high": 1005.0,
                        "low": 995.0,
                        "close": 1002.0,
                        "volume": 10000.0,
                    }
                )
            elif bar_idx == 3:
                # 09:30 breakout bar: closes above ORB high (1005) & VWAP with > 1.5x vol
                rows.append(
                    {
                        "timestamp": ts,
                        "open": 1004.0,
                        "high": 1012.0,
                        "low": 1002.0,
                        "close": 1010.0,
                        "volume": 30000.0,
                    }
                )
            elif bar_idx == 4:
                if winning:
                    # 50% days hit Target (+15..+25), 50% days flat/mildly positive or small SL
                    # Make 60% of days clean 1:2 RR winners and 40% SL hits
                    hit_target = (trading_days_built % 5) in (1, 2, 3)
                    if hit_target:
                        rows.append(
                            {
                                "timestamp": ts,
                                "open": 1010.0,
                                "high": 1060.0,
                                "low": 1009.0,
                                "close": 1055.0,
                                "volume": 15000.0,
                            }
                        )
                    else:
                        rows.append(
                            {
                                "timestamp": ts,
                                "open": 1010.0,
                                "high": 1011.0,
                                "low": 980.0,
                                "close": 985.0,
                                "volume": 15000.0,
                            }
                        )
                else:
                    # Losing strategy: 80% SL hits
                    hit_target = (trading_days_built % 5) == 1
                    if hit_target:
                        rows.append(
                            {
                                "timestamp": ts,
                                "open": 1010.0,
                                "high": 1060.0,
                                "low": 1009.0,
                                "close": 1055.0,
                                "volume": 15000.0,
                            }
                        )
                    else:
                        rows.append(
                            {
                                "timestamp": ts,
                                "open": 1010.0,
                                "high": 1011.0,
                                "low": 970.0,
                                "close": 975.0,
                                "volume": 15000.0,
                            }
                        )
            else:
                rows.append(
                    {
                        "timestamp": ts,
                        "open": 1005.0,
                        "high": 1007.0,
                        "low": 1003.0,
                        "close": 1005.0,
                        "volume": 10000.0,
                    }
                )

    return pd.DataFrame(rows).set_index("timestamp")


def test_knowledge_base_initial_files_exist() -> None:
    assert Path("knowledge_base/inbox").is_dir()
    assert Path("knowledge_base/verified_strategies").is_dir()
    reg = json.loads(Path("knowledge_base/registry.json").read_text(encoding="utf-8"))
    assert reg["verified_count"] == 0
    assert reg["strategies"] == []
    csv_lines = Path("knowledge_base/rejected_log.csv").read_text(encoding="utf-8").splitlines()
    assert csv_lines[0].startswith("timestamp_ist,strategy_id,")


def test_read_transcript_formats(tmp_path: Path) -> None:
    vtt = tmp_path / "sample.vtt"
    vtt.write_text(
        "WEBVTT\n\n1\n00:00:01.000 --> 00:00:04.000\nBuy above 15m ORB high with VWAP.\n",
        encoding="utf-8",
    )
    title, text = read_transcript_file(vtt)
    assert title == "sample"
    assert text == "Buy above 15m ORB high with VWAP."

    js = tmp_path / "video.json"
    js.write_text(json.dumps({"title": "ORB Setup", "transcript": "Enter above VWAP"}), encoding="utf-8")
    title2, text2 = read_transcript_file(js)
    assert title2 == "ORB Setup"
    assert text2 == "Enter above VWAP"


def test_normalize_and_validate_strategy_infers_and_rejects() -> None:
    strat = normalize_and_validate_strategy(
        {
            "name": "ORB VWAP Momentum",
            "direction": "buy",
            "entry_rules": [
                {"left": "close", "op": ">", "right": "orb_high"},
                {"left": "close", "op": ">", "right": "vwap"},
                {"left": "volume", "op": ">", "right": "vol_avg_20", "multiplier": 1.5},
            ],
            "stop_loss": {"type": "atr", "multiplier": 1.5},
            "target": {"type": "rr_ratio", "ratio": 2.0},
        },
        source_file="yt_1.txt",
    )
    assert strat["market"] == "NSE"
    assert strat["timeframe"] == "5m"
    assert {i["name"] for i in strat["indicators"]} >= {"orb_high", "vwap", "vol_avg_20", "atr_14"}

    with pytest.raises(RuleExtractionError):
        normalize_and_validate_strategy({"name": "Bad", "entry_rules": []}, source_file="x.txt")


def test_process_inbox_calls_gemini_and_writes_draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inbox = tmp_path / "inbox"
    drafts = tmp_path / "drafts"
    inbox.mkdir()
    (inbox / "yt_orb.txt").write_text(
        "Wait for 15 minute opening range breakout above VWAP with 1.5x volume. SL 1.5 ATR, Target 1:2 RR.",
        encoding="utf-8",
    )

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKey")
    monkeypatch.setattr(
        "core.rule_extractor._call_gemini",
        lambda **kwargs: {
            "strategies": [
                {
                    "strategy_id": "orb_vwap_15m",
                    "name": "15m ORB VWAP",
                    "direction": "BUY",
                    "entry_rules": [
                        {"left": "close", "op": ">", "right": "orb_high"},
                        {"left": "close", "op": ">", "right": "vwap"},
                    ],
                    "stop_loss": {"type": "atr", "multiplier": 1.5},
                    "target": {"type": "rr_ratio", "ratio": 2.0},
                }
            ]
        },
    )

    written = process_inbox(inbox_dir=inbox, drafts_dir=drafts)
    assert len(written) == 1
    assert written[0].name == "orb_vwap_15m.json"
    saved = json.loads(written[0].read_text(encoding="utf-8"))
    assert saved["source_file"] == "yt_orb.txt"


def test_backtest_deducts_008_percent_slippage_and_tax() -> None:
    df = _build_multi_day_5m_data(num_days=5, winning=True)
    strategy = normalize_and_validate_strategy(
        {
            "strategy_id": "orb_vwap_test",
            "name": "ORB VWAP Test",
            "direction": "BUY",
            "entry_rules": [
                {"left": "close", "op": ">", "right": "orb_high"},
                {"left": "close", "op": ">", "right": "vwap"},
                {"left": "volume", "op": ">", "right": "vol_avg_20", "multiplier": 1.5},
            ],
            "stop_loss": {"type": "atr", "multiplier": 1.5},
            "target": {"type": "rr_ratio", "ratio": 2.0},
        },
        source_file="test.txt",
    )
    trades = backtest_symbol("RELIANCE", df, strategy, slippage_tax_pct=DEFAULT_SLIPPAGE_TAX_PCT)
    assert len(trades) >= 1
    t = trades[0]
    assert t.cost_per_share == pytest.approx(t.entry_price * 0.0008, abs=1e-4)
    assert t.net_pnl_per_share == pytest.approx(t.gross_pnl_per_share - t.cost_per_share, abs=1e-4)


def test_backtest_pipeline_promotes_passing_and_deletes_rejected(tmp_path: Path) -> None:
    drafts = tmp_path / "drafts"
    verified = tmp_path / "verified_strategies"
    registry = tmp_path / "registry.json"
    rejected_csv = tmp_path / "rejected_log.csv"
    drafts.mkdir()

    base_rules = [
        {"left": "close", "op": ">", "right": "orb_high"},
        {"left": "close", "op": ">", "right": "vwap"},
        {"left": "volume", "op": ">", "right": "vol_avg_20", "multiplier": 1.5},
    ]

    good_strat = normalize_and_validate_strategy(
        {
            "strategy_id": "good_orb",
            "name": "Good ORB",
            "direction": "BUY",
            "entry_rules": base_rules,
            "stop_loss": {"type": "atr", "multiplier": 1.5},
            "target": {"type": "rr_ratio", "ratio": 2.0},
        },
        source_file="good.txt",
    )
    # Bad strategy requires impossible RSI > 99 -> 0 trades (< 50) -> rejected
    bad_strat = normalize_and_validate_strategy(
        {
            "strategy_id": "bad_rsi",
            "name": "Bad RSI",
            "direction": "BUY",
            "entry_rules": [{"left": "rsi_14", "op": ">", "right": 99.0}],
            "stop_loss": {"type": "atr", "multiplier": 1.5},
            "target": {"type": "rr_ratio", "ratio": 2.0},
        },
        source_file="bad.txt",
    )

    good_draft = drafts / "good_orb.json"
    bad_draft = drafts / "bad_rsi.json"
    good_draft.write_text(json.dumps(good_strat), encoding="utf-8")
    bad_draft.write_text(json.dumps(bad_strat), encoding="utf-8")

    # 60 trading days across 2 symbols -> ~114 trades for good_orb
    win_df = _build_multi_day_5m_data(num_days=60, winning=True)
    reports = run_backtest_pipeline(
        drafts_dir=drafts,
        verified_dir=verified,
        registry_path=registry,
        rejected_log_path=rejected_csv,
        historical_data={"RELIANCE": win_df, "TCS": win_df},
    )

    by_id = {r.strategy_id: r for r in reports}
    assert by_id["good_orb"].passed is True
    assert by_id["good_orb"].total_trades >= 50
    assert by_id["good_orb"].win_rate_pct >= 43.0
    assert by_id["good_orb"].profit_factor >= 1.3
    assert (verified / "good_orb.json").exists()
    assert not good_draft.exists()

    assert by_id["bad_rsi"].passed is False
    assert not bad_draft.exists()
    assert not (verified / "bad_rsi.json").exists()

    reg_data = json.loads(registry.read_text(encoding="utf-8"))
    assert reg_data["verified_count"] == 1
    assert reg_data["strategies"][0]["strategy_id"] == "good_orb"

    with rejected_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["strategy_id"] == "bad_rsi"
    assert "total_trades" in rows[0]["rejection_reasons"]


def test_backtester_rejects_poor_win_rate_and_profit_factor(tmp_path: Path) -> None:
    drafts = tmp_path / "drafts"
    verified = tmp_path / "verified_strategies"
    registry = tmp_path / "registry.json"
    rejected_csv = tmp_path / "rejected_log.csv"
    drafts.mkdir()

    strat = normalize_and_validate_strategy(
        {
            "strategy_id": "losing_orb",
            "name": "Losing ORB",
            "direction": "BUY",
            "entry_rules": [
                {"left": "close", "op": ">", "right": "orb_high"},
                {"left": "volume", "op": ">", "right": "vol_avg_20", "multiplier": 1.5},
            ],
            "stop_loss": {"type": "atr", "multiplier": 1.5},
            "target": {"type": "rr_ratio", "ratio": 2.0},
        },
        source_file="lose.txt",
    )
    (drafts / "losing_orb.json").write_text(json.dumps(strat), encoding="utf-8")

    lose_df = _build_multi_day_5m_data(num_days=65, winning=False)
    reports = run_backtest_pipeline(
        drafts_dir=drafts,
        verified_dir=verified,
        registry_path=registry,
        rejected_log_path=rejected_csv,
        historical_data={"RELIANCE": lose_df},
    )
    assert len(reports) == 1
    assert reports[0].passed is False
    assert reports[0].total_trades >= 50
    assert reports[0].win_rate_pct < 43.0
    assert reports[0].profit_factor < 1.3
    assert not (drafts / "losing_orb.json").exists()
    assert rejected_csv.exists()


def test_fetch_shoonya_5m_history_caches_tpseries(tmp_path: Path) -> None:
    api = MagicMock()
    api.searchscrip.return_value = {
        "stat": "Ok",
        "values": [{"exch": "NSE", "token": "2885", "tsym": "RELIANCE-EQ"}],
    }
    api.get_time_price_series.return_value = [
        {
            "time": "04-12-2026 09:15:00",
            "into": "2500.0",
            "inth": "2510.0",
            "intl": "2495.0",
            "intc": "2505.0",
            "intv": "10000",
        }
    ]
    data = fetch_shoonya_5m_history(
        symbols=["RELIANCE"],
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        use_cache=False,
        api=api,
    )
    assert "RELIANCE" in data
    assert len(data["RELIANCE"]) == 1
    assert (tmp_path / "cache" / "RELIANCE_5m.csv").exists()


def test_knowledge_base_modules_are_read_only_and_no_local_llm() -> None:
    forbidden = {"place_order", "modify_order", "cancel_order", "exit_order", "subscribe_orders"}
    for rel_path in ("core/rule_extractor.py", "core/backtester.py"):
        source = Path(rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source)
        called_attrs = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert called_attrs.isdisjoint(forbidden), f"Forbidden calls in {rel_path}: {called_attrs & forbidden}"
        assert "ollama" not in source.lower()
