"""Unit tests for Phase 4: SQLite Trueness Tracker & Telegram Notifier."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

from config.settings import IST
from core.notifier import (
    TelegramConfig,
    TelegramNotifier,
    format_eod_scorecard,
    format_levels_overview,
    format_outcome_alert,
    format_trade_card,
)
from core.risk_manager import RiskManager, TradePlan
from core.tracker import (
    STATUS_EXPIRED,
    STATUS_OPEN,
    STATUS_SL_HIT,
    STATUS_TARGET_HIT,
    SignalTracker,
)


def _sample_plan(
    symbol: str = "RELIANCE",
    entry: float = 2500.0,
    sl: float = 2485.0,
    target: float = 2530.0,
    minute_offset: int = 0,
    catalyst: str = "Q3 profit > expected & strong orderbook",
) -> TradePlan:
    ts = datetime(2026, 12, 5, 9, 35, tzinfo=IST) + timedelta(minutes=minute_offset)
    risk = round(entry - sl, 2)
    reward = round(target - entry, 2)
    return TradePlan(
        symbol=symbol,
        direction="BUY",
        date_ist=ts.strftime("%Y-%m-%d"),
        timestamp=ts,
        entry_price=entry,
        stop_loss=sl,
        target_price=target,
        risk_per_share=risk,
        reward_per_share=reward,
        risk_reward_ratio=round(reward / risk, 2),
        atr=10.0,
        vwap=2492.0,
        orb_high=2495.0,
        volume_ratio=2.2,
        premarket_score=0.92,
        catalyst=catalyst,
    )


def test_tracker_logs_open_and_blocks_duplicate(tmp_path: Path) -> None:
    db_path = tmp_path / "signals.db"
    tracker = SignalTracker(db_path=db_path, simulated_risk_per_trade=1500.0)
    plan = _sample_plan()

    logged = tracker.log_signal(plan)
    assert logged is not None
    assert logged.status == STATUS_OPEN
    assert logged.simulated_qty == 100  # 1500 // 15

    # Duplicate insert on same symbol + date must return None
    assert tracker.log_signal(plan) is None
    assert len(tracker.get_open_signals("2026-12-05")) == 1

    # RiskManager inspecting the same SQLite DB must recognize the duplicate
    rm = RiskManager(dedup_cache_path=tmp_path / "dedup.json", signals_db_path=db_path)
    assert rm.is_duplicate("RELIANCE", "2026-12-05") is True


def test_tracker_target_hit_sl_hit_and_conservative_tiebreak(tmp_path: Path) -> None:
    tracker = SignalTracker(db_path=tmp_path / "signals.db", simulated_risk_per_trade=1500.0)

    # 1. RELIANCE hits target after entry bar
    p1 = _sample_plan("RELIANCE", entry=2500.0, sl=2485.0, target=2530.0)
    tracker.log_signal(p1)

    # Candle at or before entry timestamp must be ignored
    assert tracker.on_candle("RELIANCE", high=2550.0, low=2400.0, close=2540.0, timestamp=p1.timestamp) == []

    # Subsequent candle hits target
    t_hit = p1.timestamp + timedelta(minutes=5)
    res1 = tracker.on_candle("RELIANCE", high=2531.0, low=2498.0, close=2528.0, timestamp=t_hit)
    assert len(res1) == 1
    assert res1[0].status == STATUS_TARGET_HIT
    assert res1[0].exit_price == 2530.0
    assert res1[0].r_multiple == 2.0
    assert res1[0].simulated_pnl == 3000.0

    # 2. TCS hits both SL and Target in same candle -> conservative SL_HIT wins
    p2 = _sample_plan("TCS", entry=4000.0, sl=3985.0, target=4030.0)
    tracker.log_signal(p2)
    res2 = tracker.on_candle(
        "TCS",
        high=4040.0,
        low=3980.0,
        close=4020.0,
        timestamp=p2.timestamp + timedelta(minutes=5),
    )
    assert len(res2) == 1
    assert res2[0].status == STATUS_SL_HIT
    assert res2[0].exit_price == 3985.0
    assert res2[0].r_multiple == -1.0
    assert res2[0].simulated_pnl == -1500.0


def test_tracker_expires_at_1515_and_generates_eod_report(tmp_path: Path) -> None:
    tracker = SignalTracker(db_path=tmp_path / "signals.db", simulated_risk_per_trade=1500.0)

    p1 = _sample_plan("RELIANCE", entry=2500.0, sl=2485.0, target=2530.0)
    p2 = _sample_plan("TCS", entry=4000.0, sl=3985.0, target=4030.0)
    p3 = _sample_plan("INFY", entry=1800.0, sl=1785.0, target=1830.0)
    tracker.log_signal(p1)
    tracker.log_signal(p2)
    tracker.log_signal(p3)

    tracker.on_candle("RELIANCE", high=2532.0, low=2499.0, close=2530.0, timestamp=p1.timestamp + timedelta(minutes=5))
    tracker.on_candle("TCS", high=4005.0, low=3984.0, close=3986.0, timestamp=p2.timestamp + timedelta(minutes=5))
    # Update INFY last price before expiry without hitting SL/Target
    tracker.on_tick("INFY", price=1815.0, timestamp=datetime(2026, 12, 5, 14, 30, tzinfo=IST))

    expired = tracker.expire_open_signals(
        date_ist="2026-12-05",
        now=datetime(2026, 12, 5, 15, 15, tzinfo=IST),
    )
    assert len(expired) == 1
    assert expired[0].symbol == "INFY"
    assert expired[0].status == STATUS_EXPIRED
    assert expired[0].exit_price == 1815.0
    assert expired[0].r_multiple == 1.0
    assert expired[0].simulated_pnl == 1500.0

    report = tracker.generate_daily_report("2026-12-05")
    assert report.total_signals == 3
    assert report.target_hits == 1
    assert report.sl_hits == 1
    assert report.expired == 1
    assert report.still_open == 0
    assert report.win_rate_pct == 50.0
    assert report.avg_rr == 0.67  # (2.0 + -1.0 + 1.0) / 3
    assert report.simulated_pnl == 3000.0  # 3000 - 1500 + 1500


def test_notifier_formats_and_sends_cards_and_eod_scorecard(
    tmp_path: Path, monkeypatch
) -> None:
    tracker = SignalTracker(db_path=tmp_path / "signals.db", simulated_risk_per_trade=1500.0)
    plan = _sample_plan()
    sig = tracker.log_signal(plan)
    assert sig is not None

    card_html = format_trade_card(plan, signal_id=sig.id)
    assert "RELIANCE" in card_html
    assert "Q3 profit &gt; expected &amp; strong orderbook" in card_html
    assert "Read-only alert" in card_html

    leveraged_card = format_trade_card(
        _sample_plan("TECHM", entry=1750.0, sl=1735.0, target=1780.0),
        max_capital=2000.0,
        leverage=5.0,
    )
    assert "5 share(s)" in leveraged_card

    tracker_5x = SignalTracker(db_path=tmp_path / "signals_5x.db")
    sig_5x = tracker_5x.log_signal(_sample_plan("TECHM", entry=1000.0, sl=990.0, target=1020.0))
    assert sig_5x is not None
    assert sig_5x.simulated_qty == 10

    res = tracker.on_candle("RELIANCE", high=2535.0, low=2499.0, close=2530.0, timestamp=plan.timestamp + timedelta(minutes=5))
    outcome_html = format_outcome_alert(res[0])
    assert "TARGET_HIT" in outcome_html
    assert "+2.00R" in outcome_html

    report = tracker.generate_daily_report("2026-12-05")
    eod_html = format_eod_scorecard(report)
    assert "NSE INTRADAY EOD SCORECARD" in eod_html
    assert "Win Rate:</b> 100.0%" in eod_html

    session = MagicMock()
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"ok": True, "result": {"message_id": 42}}
    session.post.return_value = ok_resp

    notifier = TelegramNotifier(config=TelegramConfig("bot_secret", "12345"), session=session)
    assert notifier.send_trade_card(plan, signal_id=sig.id) is True
    assert notifier.send_outcome_alert(res[0]) is True
    assert notifier.send_eod_scorecard(report) is True
    assert notifier.send_levels_overview(
        [
            {
                "symbol": "RELIANCE",
                "ltp": 2505.0,
                "orb_high": 2515.0,
                "vwap": 2500.0,
                "entry": 2515.05,
                "stop_loss": 2500.05,
                "target": 2545.05,
            }
        ],
        mode="balanced",
    ) is True
    assert "No directional" in format_levels_overview([], mode="balanced")
    assert session.post.call_count == 4

    # Network failure must return False gracefully without raising or exposing token
    session.post.side_effect = RuntimeError("Connection timeout")
    assert notifier.send_message("test") is False

    # Missing env vars disables notifier safely
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    disabled = TelegramNotifier.from_env(env_path=tmp_path / "missing.env")
    assert disabled.enabled is False
    assert disabled.send_trade_card(plan) is False


def test_phase4_has_no_order_placement_code() -> None:
    forbidden = {"place_order", "modify_order", "cancel_order", "exit_order", "subscribe_orders"}
    for rel_path in ("core/tracker.py", "core/notifier.py"):
        source = Path(rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source)
        called_attrs = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert called_attrs.isdisjoint(forbidden), f"Forbidden calls in {rel_path}: {called_attrs & forbidden}"
