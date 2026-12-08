"""Unit tests for core/exporter.py and dashboard.py."""

from __future__ import annotations

import csv
import io
import json
import threading
from datetime import datetime, timedelta
from pathlib import Path

import requests

from config.settings import IST, Settings
from core.exporter import compute_daily_summaries, export_all_reports, load_all_signals
from core.risk_manager import TradePlan
from core.tracker import SignalTracker
from dashboard import build_dashboard_payload, create_server


def _seed_sample_db(db_path: Path) -> None:
    tracker = SignalTracker(db_path=db_path, simulated_risk_per_trade=1000.0)
    ts1 = datetime(2026, 12, 7, 9, 35, tzinfo=IST)
    p1 = TradePlan(
        symbol="TECHM",
        direction="BUY",
        date_ist="2026-12-07",
        timestamp=ts1,
        entry_price=1600.0,
        stop_loss=1580.0,
        target_price=1640.0,
        risk_per_share=20.0,
        reward_per_share=40.0,
        risk_reward_ratio=2.0,
        atr=13.3,
        vwap=1595.0,
        orb_high=1598.0,
        volume_ratio=2.1,
        premarket_score=0.95,
        catalyst="IT rally",
        setup_type="ORB_BREAKOUT",
    )
    tracker.log_signal(p1)
    tracker.on_candle("TECHM", high=1642.0, low=1599.0, close=1640.0, timestamp=ts1 + timedelta(minutes=10))


def test_exporter_writes_daily_and_trades_csv(tmp_path: Path) -> None:
    db_path = tmp_path / "signals.db"
    _seed_sample_db(db_path)

    reports = export_all_reports(db_path=db_path, reports_dir=tmp_path / "reports")
    assert reports["daily_pnl"].exists()
    assert reports["trades_history"].exists()

    signals = load_all_signals(db_path=db_path)
    assert len(signals) == 1
    assert signals[0]["qty"] == 50
    assert signals[0]["net_pnl"] == 2000.0

    daily = compute_daily_summaries(signals)
    assert len(daily) == 1
    assert daily[0]["win_rate_pct"] == 100.0
    assert daily[0]["daily_pnl"] == 2000.0

    csv_text = reports["trades_history"].read_text(encoding="utf-8-sig")
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed) == 1
    assert parsed[0]["symbol"] == "TECHM"
    assert parsed[0]["status"] == "TARGET_HIT"


def test_dashboard_http_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "signals.db"
    _seed_sample_db(db_path)
    wl_path = tmp_path / "watchlist_today.json"
    wl_path.write_text(
        json.dumps(
            {
                "date_ist": "2026-12-07",
                "provider": "groq",
                "watchlist": [{"rank": 1, "symbol": "TECHM", "sentiment": "BULLISH", "score": 0.95, "catalyst": "IT rally", "sources": ["ET"]}],
            }
        ),
        encoding="utf-8",
    )

    settings = Settings(
        watchlist_path=wl_path,
        signals_db_path=db_path,
        dedup_cache_path=tmp_path / "dedup.json",
        max_capital_per_trade=2000.0,
    )

    payload = build_dashboard_payload(settings=settings)
    assert len(payload["signals"]) == 1
    assert payload["watchlist"]["items"][0]["symbol"] == "TECHM"

    from dashboard import make_handler

    handler_cls = make_handler(settings=settings, html_path=Path("web/dashboard.html"))

    def _invoke(method: str, req_path: str) -> tuple[int, dict[str, str], bytes]:
        out = io.BytesIO()
        headers_sent: dict[str, str] = {}
        status_holder: list[int] = []

        handler = handler_cls.__new__(handler_cls)
        handler.path = req_path
        handler.wfile = out
        handler.send_response = lambda code, msg=None: status_holder.append(int(code))
        handler.send_header = lambda k, v: headers_sent.__setitem__(k, v)
        handler.end_headers = lambda: None
        if method == "GET":
            handler.do_GET()
        else:
            handler.do_POST()
        return status_holder[0], headers_sent, out.getvalue()

    st, _, body = _invoke("GET", "/")
    assert st == 200
    assert b"NSE Intraday AI" in body

    st, _, body = _invoke("GET", "/api/dashboard")
    assert st == 200
    assert json.loads(body.decode("utf-8"))["daily_summaries"][0]["target_hits"] == 1

    st, hdrs, body = _invoke("GET", "/api/export/daily.csv")
    assert st == 200
    assert "daily_pnl.csv" in hdrs["Content-Disposition"]
    assert "daily_pnl" in body.decode("utf-8-sig")

    st, hdrs, body = _invoke("GET", "/api/export/trades.csv")
    assert st == 200
    assert "trades_history.csv" in hdrs["Content-Disposition"]
    assert "TECHM" in body.decode("utf-8-sig")
