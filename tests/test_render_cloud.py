"""Tests for Render cloud dashboard controls, PIN auth, Shoonya web OAuth, and DB persistence."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from config.settings import IST, Settings
from core.db import SignalDatabase, is_postgres_url
from core.risk_manager import TradePlan
from core.tracker import SignalTracker
from dashboard import BotController, build_dashboard_payload, make_handler


def test_db_sqlite_and_kv_state_plus_postgres_detection(tmp_path: Path) -> None:
    assert is_postgres_url("postgresql://u:p@host/db?sslmode=require") is True
    assert is_postgres_url("postgres://u:p@host/db") is True
    assert is_postgres_url("") is False

    db_path = tmp_path / "signals.db"
    db = SignalDatabase(db_path=db_path)
    db.init_schema()
    db.save_kv("shoonya_token", json.dumps({"date_ist": "2026-12-08", "access_token": "tok"}))
    assert json.loads(db.load_kv("shoonya_token") or "{}")["access_token"] == "tok"
    db.delete_kv("shoonya_token")
    assert db.load_kv("shoonya_token") is None

    tracker = SignalTracker(db_path=db_path)
    plan = TradePlan(
        symbol="SBIN",
        direction="BUY",
        date_ist="2026-12-08",
        timestamp=datetime(2026, 12, 8, 10, 0, tzinfo=IST),
        entry_price=800.0,
        stop_loss=792.0,
        target_price=816.0,
        risk_per_share=8.0,
        reward_per_share=16.0,
        risk_reward_ratio=2.0,
        atr=5.0,
        vwap=798.0,
        orb_high=799.0,
        volume_ratio=2.0,
        premarket_score=0.9,
        catalyst="PSU bank rally",
    )
    sig = tracker.log_signal(plan)
    assert sig is not None
    assert sig.simulated_qty == 12  # (2000 * 5) // 800 = 12


def test_dashboard_pin_auth_health_bot_controls_and_shoonya_oauth(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(
        watchlist_path=tmp_path / "wl.json",
        signals_db_path=tmp_path / "s.db",
        dedup_cache_path=tmp_path / "d.json",
        knowledge_base_path=tmp_path / "kb.md",
        dashboard_pin="4321",
        keepalive_url="https://example.onrender.com",
    )
    (tmp_path / "kb.md").write_text(
        "## Strategy 04: 9:20 AM BYR Momentum Breakout\n- **Status:** `VERIFIED`\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "dashboard._shoonya_auth_snapshot",
        lambda: {
            "configured": True,
            "authenticated": False,
            "login_url": "https://api.shoonya.com/OAuthlogin/authorize/oauth?client_id=test",
            "uid_masked": "FA***1",
            "token_date_ist": "",
            "token_preview": "",
        },
    )

    ctrl = BotController(settings=settings)
    handler_cls = make_handler(
        settings=settings,
        html_path=Path("web/dashboard.html"),
        controller=ctrl,
    )

    def _invoke(
        method: str,
        req_path: str,
        headers: dict[str, str] | None = None,
        json_body: dict | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        out = io.BytesIO()
        headers_sent: dict[str, str] = {}
        status_holder: list[int] = []
        raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
        hdrs = dict(headers or {})
        if json_body is not None:
            hdrs["Content-Length"] = str(len(raw_body))

        handler = handler_cls.__new__(handler_cls)
        handler.path = req_path
        handler.headers = hdrs
        handler.rfile = io.BytesIO(raw_body)
        handler.wfile = out
        handler.send_response = lambda code, msg=None: status_holder.append(int(code))
        handler.send_header = lambda k, v: headers_sent.__setitem__(k, v)
        handler.end_headers = lambda: None
        if method == "GET":
            handler.do_GET()
        else:
            handler.do_POST()
        return status_holder[0], headers_sent, out.getvalue()

    # /health is always public for Render & UptimeRobot
    st, _, body = _invoke("GET", "/health")
    assert st == 200
    assert json.loads(body)["status"] == "ok"

    # /api/dashboard requires PIN
    st, _, _ = _invoke("GET", "/api/dashboard")
    assert st == 401

    st, _, body = _invoke("GET", "/api/dashboard", headers={"X-Dashboard-Pin": "4321"})
    assert st == 200
    payload = json.loads(body)
    assert payload["config"]["pin_required"] is True
    assert payload["knowledge_base"]["verified"][0]["status"] == "VERIFIED"

    # Starting bot while Shoonya unauthenticated gives clear 400 prompt
    st, _, body = _invoke(
        "POST",
        "/api/bot/start",
        headers={"X-Dashboard-Pin": "4321"},
        json_body={"mode": "balanced"},
    )
    assert st == 400
    assert "Shoonya" in json.loads(body)["message"]

    # Web Shoonya OAuth POST + GET /shoonya/callback both work cleanly
    fake_mgr = MagicMock()
    fake_mgr.login_with_auth_code.return_value = SimpleNamespace(date_ist="2026-12-08")
    monkeypatch.setattr("dashboard.ShoonyaConfig.from_env", lambda: SimpleNamespace())
    monkeypatch.setattr("dashboard.ShoonyaAuthManager", lambda cfg: fake_mgr)

    st, _, body = _invoke(
        "POST",
        "/api/auth/shoonya",
        headers={"X-Dashboard-Pin": "4321"},
        json_body={"code": "http://127.0.0.1:8080/callback?code=AUTH123"},
    )
    assert st == 200
    assert json.loads(body)["ok"] is True

    st, hdrs, _ = _invoke("GET", "/shoonya/callback?code=AUTH456")
    assert st == 302
    assert hdrs["Location"] == "/?shoonya=ok"

    # Start & Stop bot via controller API when Shoonya is authenticated
    monkeypatch.setattr(
        "dashboard._shoonya_auth_snapshot",
        lambda: {"configured": True, "authenticated": True, "login_url": "https://x", "uid_masked": "U"},
    )
    fake_bot = MagicMock()
    fake_bot.strategy.watchlist = {"RELIANCE": object()}
    fake_bot.run_once_now.side_effect = lambda **kw: fake_bot.stop_wait.wait(0.2)
    fake_bot.stop_wait = MagicMock()
    monkeypatch.setattr("main.TradingBotOrchestrator", lambda **kw: fake_bot)

    st, _, body = _invoke(
        "POST",
        "/api/bot/start",
        headers={"X-Dashboard-Pin": "4321"},
        json_body={"mode": "balanced"},
    )
    assert st == 200
    assert json.loads(body)["ok"] is True

    st, _, body = _invoke("POST", "/api/bot/stop", headers={"X-Dashboard-Pin": "4321"})
    assert st == 200
    assert json.loads(body)["ok"] is True

    # Outbound IP endpoint requires PIN and returns clean single IPv4 for Shoonya portal
    st, _, _ = _invoke("GET", "/api/server-ip")
    assert st == 401

    monkeypatch.setattr("dashboard._fetch_server_public_ip", lambda timeout=2.5: "74.220.60.45")
    st, _, body = _invoke("GET", "/api/server-ip", headers={"X-Dashboard-Pin": "4321"})
    assert st == 200
    ip_payload = json.loads(body)
    assert ip_payload["ok"] is True
    assert ip_payload["ip"] == "74.220.60.45"

    # Bot Logs endpoint requires PIN and streams sanitized ring-buffer records
    st, _, _ = _invoke("GET", "/api/logs")
    assert st == 401

    import logging
    import dashboard

    dashboard.install_dashboard_log_handler()
    test_logger = logging.getLogger("test.bot.runner")
    test_logger.info("5m check RELIANCE code=SECRET999")
    test_logger.warning("Shoonya websocket reconnecting")

    st, _, body = _invoke("GET", "/api/logs?level=WARNING", headers={"X-Dashboard-Pin": "4321"})
    assert st == 200
    logs_payload = json.loads(body)
    assert logs_payload["latest_seq"] >= 2
    warn_msgs = [row["message"] for row in logs_payload["logs"]]
    assert any("Shoonya websocket reconnecting" in m for m in warn_msgs)
    assert all("RELIANCE" not in m for m in warn_msgs)

    st, _, body = _invoke("GET", "/api/logs?level=ALL", headers={"X-Dashboard-Pin": "4321"})
    assert st == 200
    all_msgs = [row["message"] for row in json.loads(body)["logs"]]
    assert any("5m check RELIANCE code=***" in m for m in all_msgs)
    assert all("SECRET999" not in m for m in all_msgs)

    ctrl.stop()


def test_fetch_server_public_ip_validates_ipv4(monkeypatch: pytest.MonkeyPatch) -> None:
    import dashboard

    bad_resp = SimpleNamespace(ok=True, text="<html>not an ip</html>")
    good_resp = SimpleNamespace(ok=True, text="74.220.60.99\n")
    calls = iter([bad_resp, good_resp])
    monkeypatch.setattr(dashboard.requests, "get", lambda url, timeout=2.5: next(calls))

    assert dashboard._fetch_server_public_ip() == "74.220.60.99"


def test_dashboard_log_buffer_redaction_and_since_seq() -> None:
    import logging
    import dashboard

    buf = dashboard.DashboardLogBuffer(maxlen=5)
    rec1 = logging.LogRecord(
        "main",
        logging.INFO,
        __file__,
        10,
        "Connected postgres://user:superpass@db.example.com/nse bot12345:ABCDEFGHIJKLMN",
        (),
        None,
    )
    rec2 = logging.LogRecord("main", logging.ERROR, __file__, 11, "Fatal Bearer tok123", (), None)
    buf.emit(rec1)
    buf.emit(rec2)

    entries, latest = buf.snapshot(limit=10, since_seq=0, min_level="ALL")
    assert latest == 2
    assert len(entries) == 2
    assert "superpass" not in entries[0]["message"]
    assert "ABCDEFGHIJKLMN" not in entries[0]["message"]
    assert "tok123" not in entries[1]["message"]

    newer, _ = buf.snapshot(limit=10, since_seq=entries[0]["seq"], min_level="ALL")
    assert len(newer) == 1
    assert newer[0]["level"] == "ERROR"
