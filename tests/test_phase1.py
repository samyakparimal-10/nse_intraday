"""Unit tests for Phase 1: Shoonya OAuth 2.0 auth manager & WebSocket candle feed."""

from __future__ import annotations

import ast
import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.shoonya_auth import (
    IST,
    ShoonyaAuthError,
    ShoonyaAuthManager,
    ShoonyaConfig,
    extract_auth_code,
    mask_token,
    resolve_nse_equity_tokens,
)
from core.shoonya_feed import (
    Candle,
    CandleAggregator,
    ShoonyaWebSocketFeed,
    floor_to_timeframe,
)


def test_extract_auth_code_variants() -> None:
    assert extract_auth_code("abc123") == "abc123"
    assert extract_auth_code("http://127.0.0.1:8080/?code=xyz789&state=1") == "xyz789"
    assert extract_auth_code("https://localhost/callback?code=tok_42") == "tok_42"
    assert extract_auth_code("?code=only_query") == "only_query"

    with pytest.raises(ShoonyaAuthError):
        extract_auth_code("   ")
    with pytest.raises(ShoonyaAuthError):
        extract_auth_code("https://localhost/callback?error=access_denied")


def test_config_from_env_strips_trailing_slash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOONYA_UID", "FA1001")
    monkeypatch.setenv("SHOONYA_API_KEY", "KEY1001")
    monkeypatch.setenv("SHOONYA_SECRET_KEY", "SEC1001")
    monkeypatch.setenv("SHOONYA_HOST", "https://api.shoonya.com/NorenWClientAPI/")
    monkeypatch.setenv("SHOONYA_TOKEN_CACHE", str(tmp_path / "tok.json"))

    cfg = ShoonyaConfig.from_env()
    assert cfg.host == "https://api.shoonya.com/NorenWClientAPI"
    assert cfg.token_cache_path == tmp_path / "tok.json"


def test_config_from_env_missing_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in (
        "SHOONYA_UID",
        "SHOONYA_API_KEY",
        "SHOONYA_CLIENT_ID",
        "SHOONYA_SECRET_KEY",
        "SHOONYA_SECRET_CODE",
    ):
        monkeypatch.delenv(var, raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(ShoonyaAuthError):
        ShoonyaConfig.from_env(env_path=empty_env)


def test_config_accepts_client_id_and_secret_code_aliases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in ("SHOONYA_API_KEY", "SHOONYA_SECRET_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SHOONYA_UID", "FA1001")
    monkeypatch.setenv("SHOONYA_CLIENT_ID", "CLIENT_123")
    monkeypatch.setenv("SHOONYA_SECRET_CODE", "SECRET_XYZ")
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    cfg = ShoonyaConfig.from_env(env_path=empty_env)
    assert cfg.api_key == "CLIENT_123"
    assert cfg.secret_key == "SECRET_XYZ"


def test_auth_login_caches_and_reuses_daily_token(tmp_path: Path) -> None:
    cache_path = tmp_path / "shoonya_token.json"
    cfg = ShoonyaConfig(
        uid="FA1001",
        api_key="KEY1001",
        secret_key="SEC1001",
        token_cache_path=cache_path,
    )
    mgr = ShoonyaAuthManager(cfg)
    mgr.api = MagicMock()
    mgr.api.getAccessToken.return_value = ("access_secret_token_1234", "FA1001", "ref_1", "FA1001")
    mgr.api.get_limits.return_value = {"stat": "Ok"}

    mgr.authenticate(auth_code="https://localhost/?code=auth999", open_browser=False)

    assert cache_path.exists()
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cached["uid"] == "FA1001"
    assert cached["access_token"] == "access_secret_token_1234"
    mgr.api.injectOAuthHeader.assert_called_with("access_secret_token_1234", "FA1001", "FA1001")
    mgr.api.set_credentials.assert_called_with("access_secret_token_1234", "FA1001", "FA1001")

    # Second call should reuse cached token without calling getAccessToken again.
    mgr2 = ShoonyaAuthManager(cfg)
    mgr2.api = MagicMock()
    mgr2.api.get_limits.return_value = {"stat": "Ok"}
    mgr2.authenticate(open_browser=False)

    mgr2.api.getAccessToken.assert_not_called()
    mgr2.api.injectOAuthHeader.assert_called_with("access_secret_token_1234", "FA1001", "FA1001")
    mgr2.api.set_credentials.assert_called_with("access_secret_token_1234", "FA1001", "FA1001")
    assert mask_token("access_secret_token_1234") == "acce...1234"


def test_resolve_nse_equity_tokens_filters_eq_only() -> None:
    api = MagicMock()
    api.searchscrip.return_value = {
        "stat": "Ok",
        "values": [
            {"exch": "NSE", "token": "2885", "tsym": "RELIANCE-EQ"},
            {"exch": "NFO", "token": "99999", "tsym": "RELIANCE26DECFUT"},
        ],
    }

    res = resolve_nse_equity_tokens(api, ["RELIANCE"])
    assert res == {
        "NSE|2885": {
            "exchange": "NSE",
            "token": "2885",
            "symbol": "RELIANCE",
            "tsym": "RELIANCE-EQ",
        }
    }


def test_candle_aggregator_builds_1m_and_5m_ohlcv() -> None:
    closed_events: list[Candle] = []
    agg = CandleAggregator(timeframes=("1m", "5m"), on_candle_close=closed_events.append)

    t0 = datetime(2026, 12, 5, 9, 15, 5, tzinfo=IST)
    t1 = datetime(2026, 12, 5, 9, 15, 45, tzinfo=IST)
    t2 = datetime(2026, 12, 5, 9, 16, 10, tzinfo=IST)
    t3 = datetime(2026, 12, 5, 9, 20, 1, tzinfo=IST)

    assert floor_to_timeframe(t1, 5) == datetime(2026, 12, 5, 9, 15, 0, tzinfo=IST)

    agg.update("NSE|2885", "NSE", "2885", "RELIANCE", 2500.0, 100.0, t0)
    agg.update("NSE|2885", "NSE", "2885", "RELIANCE", 2510.0, 50.0, t1)
    # Out-of-order stale tick before 09:15 should not break anything; tick at 09:16 closes 09:15 1m bar.
    closed_at_t2 = agg.update("NSE|2885", "NSE", "2885", "RELIANCE", 2495.0, 200.0, t2)
    assert len(closed_at_t2) == 1
    c_1m = closed_at_t2[0]
    assert c_1m.timeframe == "1m"
    assert c_1m.timestamp == datetime(2026, 12, 5, 9, 15, 0, tzinfo=IST)
    assert (c_1m.open, c_1m.high, c_1m.low, c_1m.close, c_1m.volume, c_1m.tick_count) == (
        2500.0,
        2510.0,
        2500.0,
        2510.0,
        150.0,
        2,
    )

    # Tick at 09:20 closes both the 09:16 1m bar and the 09:15 5m bar.
    closed_at_t3 = agg.update("NSE|2885", "NSE", "2885", "RELIANCE", 2520.0, 75.0, t3)
    assert {c.timeframe for c in closed_at_t3} == {"1m", "5m"}
    bar_5m = next(c for c in closed_at_t3 if c.timeframe == "5m")
    assert bar_5m.open == 2500.0
    assert bar_5m.high == 2510.0
    assert bar_5m.low == 2495.0
    assert bar_5m.close == 2495.0
    assert bar_5m.volume == 350.0
    assert bar_5m.tick_count == 3

    df_1m = agg.get_candles_df("NSE|2885", timeframe="1m")
    assert len(df_1m) == 2
    assert list(df_1m["close"]) == [2510.0, 2495.0]


def test_candle_aggregator_flush_completed() -> None:
    agg = CandleAggregator(timeframes=("1m",))
    t0 = datetime(2026, 12, 5, 9, 15, 10, tzinfo=IST)
    agg.update("NSE|2885", "NSE", "2885", "RELIANCE", 2500.0, 10.0, t0)

    # Before 09:16:01.5 nothing flushes
    assert agg.flush_completed(now=datetime(2026, 12, 5, 9, 16, 0, tzinfo=IST), grace_seconds=1.5) == []

    # After grace period, bar closes
    flushed = agg.flush_completed(now=datetime(2026, 12, 5, 9, 16, 2, tzinfo=IST), grace_seconds=1.5)
    assert len(flushed) == 1
    assert flushed[0].close == 2500.0


def test_websocket_feed_tk_snapshot_and_tf_deltas() -> None:
    api = MagicMock()
    instruments = {
        "NSE|2885": {"exchange": "NSE", "token": "2885", "symbol": "RELIANCE", "tsym": "RELIANCE-EQ"}
    }
    closed: list[Candle] = []
    feed = ShoonyaWebSocketFeed(api=api, instruments=instruments, on_candle_close=closed.append)

    # Socket open should subscribe with Touchline
    feed._on_socket_open()
    api.subscribe.assert_called_once()

    base_ts = int(datetime(2026, 12, 5, 10, 0, 10, tzinfo=IST).timestamp())
    # Initial tk snapshot carries 1,000,000 prior day volume; must NOT enter 1m candle volume.
    feed._handle_message({"t": "tk", "e": "NSE", "tk": "2885", "lp": "2500.0", "v": "1000000", "ft": str(base_ts)})
    # Live tf deltas within 10:00 bucket
    feed._handle_message({"t": "tf", "e": "NSE", "tk": "2885", "lp": "2502.0", "v": "1000120", "ft": str(base_ts + 5)})
    # Partial tf delta with only lp change (v unchanged / omitted)
    feed._handle_message({"t": "tf", "e": "NSE", "tk": "2885", "lp": "2501.0", "ft": str(base_ts + 20)})
    # Next minute tick triggers 10:00 candle close
    next_min_ts = int(datetime(2026, 12, 5, 10, 1, 2, tzinfo=IST).timestamp())
    feed._handle_message({"t": "tf", "e": "NSE", "tk": "2885", "lp": "2505.0", "v": "1000200", "ft": str(next_min_ts)})

    assert len(closed) == 1
    c = closed[0]
    assert c.symbol == "RELIANCE"
    assert c.open == 2502.0
    assert c.high == 2502.0
    assert c.low == 2501.0
    assert c.close == 2501.0
    assert c.volume == 120.0
    assert c.tick_count == 2

    # Non-NSE message must be ignored
    feed._handle_message({"t": "tf", "e": "NFO", "tk": "9999", "lp": "100.0", "v": "500", "ft": str(next_min_ts)})
    assert len(feed.aggregator.get_candles("NFO|9999", "1m", include_active=True)) == 0


def test_websocket_feed_start_sets_certifi_ca_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import certifi

    monkeypatch.delenv("WEBSOCKET_CLIENT_CA_BUNDLE", raising=False)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)

    api = MagicMock()
    feed = ShoonyaWebSocketFeed(
        api=api,
        instruments={"NSE|2885": {"exchange": "NSE", "token": "2885", "symbol": "RELIANCE", "tsym": "RELIANCE-EQ"}},
    )
    feed.start(connect_timeout=0.05)
    feed.stop()

    assert os.environ.get("WEBSOCKET_CLIENT_CA_BUNDLE") == certifi.where()
    assert os.environ.get("SSL_CERT_FILE") == certifi.where()


def test_no_order_placement_or_quote_polling_in_phase1() -> None:
    forbidden = {
        "place_order",
        "modify_order",
        "cancel_order",
        "exit_order",
        "subscribe_orders",
        "get_quotes",
    }
    for rel_path in ("core/shoonya_auth.py", "core/shoonya_feed.py"):
        source = Path(rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source)
        called_attrs = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert called_attrs.isdisjoint(forbidden), f"Forbidden calls found in {rel_path}: {called_attrs & forbidden}"
