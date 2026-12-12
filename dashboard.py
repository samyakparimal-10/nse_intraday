"""Web Dashboard, Bot Control Plane & CSV Server for NSE Intraday AI Helper.

Works identically both locally (`http://127.0.0.1:8000`) and as a single Render
Free Web Service (`0.0.0.0:$PORT`) with:
  - Live Start / Stop switch managing TradingBotOrchestrator in a background thread
  - Phone-friendly Shoonya daily OAuth login (`GET /shoonya/callback` + `POST /api/auth/shoonya`)
  - Optional PIN lock (`DASHBOARD_PIN` env var) for public deployments
  - Market-hours Render keep-alive ping on `/health` (Mon–Fri 08:40–15:35 IST)
  - Optional PostgreSQL (`DATABASE_URL`) persistence for P&L & Shoonya tokens
"""

from __future__ import annotations

import argparse
import csv
import hmac
import json
import logging
import os
import re
import threading
import webbrowser
from collections import deque
from dataclasses import replace
from datetime import datetime, time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests

from config.settings import IST, Settings
from core.daily_context import compute_daily_context, load_daily_history, parse_kb_daily_datasets
from core.db import SignalDatabase, is_postgres_url, resolve_database_url
from core.exporter import (
    DAILY_CSV_COLUMNS,
    TRADES_CSV_COLUMNS,
    compute_daily_summaries,
    export_all_reports,
    load_all_signals,
    render_csv_bytes,
)
from core.shoonya_auth import ShoonyaAuthManager, ShoonyaConfig, mask_token
from core.silent_tester import load_kb_strategies

logger = logging.getLogger(__name__)

DEFAULT_HTML_PATH = Path("web/dashboard.html")
DEFAULT_KB_MD_PATH = Path("knowledge_base.md")
DEFAULT_KB_REGISTRY = Path("knowledge_base/registry.json")
DEFAULT_KB_REJECTED = Path("rejected_log.csv")
DEFAULT_KB_LEGACY_REJECTED = Path("knowledge_base/rejected_log.csv")
DEFAULT_KB_INBOX = Path("knowledge_base/inbox")

KEEPALIVE_START_TIME = time(8, 40)
KEEPALIVE_STOP_TIME = time(15, 35)
KEEPALIVE_INTERVAL_SECONDS = 240.0

_LOG_REDACT_PATTERNS = (
    (re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:)([^@\s]+)(@)"), r"\1***\3"),
    (re.compile(r"((?:code|token|jKey|apikey|api_key|password|pin)=)([^&\s'\"]+)", re.IGNORECASE), r"\1***"),
    (re.compile(r"(bot\d+:)([A-Za-z0-9_-]{12,})"), r"\1***"),
    (re.compile(r"(Bearer\s+)([A-Za-z0-9._-]+)", re.IGNORECASE), r"\1***"),
)


def _sanitize_log_message(message: str) -> str:
    """Mask URLs credentials, OAuth codes, and bot tokens before exposing logs in UI."""
    cleaned = message
    for pattern, repl in _LOG_REDACT_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


class DashboardLogBuffer(logging.Handler):
    """Thread-safe bounded in-memory ring buffer capturing recent bot & server logs."""

    def __init__(self, maxlen: int = 400) -> None:
        super().__init__(level=logging.INFO)
        self._lock = threading.Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._seq = 0

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if record.exc_info and not msg.endswith("\n"):
                exc_text = self.formatException(record.exc_info)
                msg = f"{msg}\n{exc_text}" if msg else exc_text
            sanitized = _sanitize_log_message(msg)
            time_ist = datetime.fromtimestamp(record.created, tz=IST).strftime("%H:%M:%S")
            with self._lock:
                self._seq += 1
                self._entries.append(
                    {
                        "seq": self._seq,
                        "time_ist": time_ist,
                        "level": record.levelname,
                        "logger": record.name,
                        "message": sanitized,
                    }
                )
        except Exception:
            self.handleError(record)

    def snapshot(
        self,
        limit: int = 200,
        since_seq: int = 0,
        min_level: str = "ALL",
    ) -> tuple[list[dict[str, Any]], int]:
        """Return buffered entries filtered by minimum severity and monotonic sequence."""
        capped = max(1, min(limit, 400))
        level_upper = (min_level or "ALL").upper()
        min_rank = 0
        if level_upper == "WARNING":
            min_rank = logging.WARNING
        elif level_upper == "ERROR":
            min_rank = logging.ERROR

        with self._lock:
            latest_seq = self._seq
            items = list(self._entries)

        if since_seq > 0:
            items = [e for e in items if e["seq"] > since_seq]
        if min_rank > 0:
            items = [e for e in items if getattr(logging, e["level"], logging.INFO) >= min_rank]
        if len(items) > capped:
            items = items[-capped:]
        return items, latest_seq


_DASHBOARD_LOG_BUFFER = DashboardLogBuffer(maxlen=400)


def install_dashboard_log_handler() -> DashboardLogBuffer:
    """Attach the shared DashboardLogBuffer once to the root logger."""
    root = logging.getLogger()
    if _DASHBOARD_LOG_BUFFER not in root.handlers:
        root.addHandler(_DASHBOARD_LOG_BUFFER)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    return _DASHBOARD_LOG_BUFFER


def _shoonya_auth_snapshot() -> dict[str, Any]:
    """Inspect Shoonya daily OAuth readiness safely without blocking or network calls."""
    snapshot: dict[str, Any] = {
        "configured": False,
        "authenticated": False,
        "login_url": "",
        "uid_masked": "",
        "token_date_ist": "",
        "token_preview": "",
    }
    try:
        cfg = ShoonyaConfig.from_env()
        mgr = ShoonyaAuthManager(cfg)
        snapshot["configured"] = True
        snapshot["login_url"] = mgr.get_oauth_login_url()
        snapshot["uid_masked"] = mask_token(cfg.uid)
        cached = mgr._load_cached_token()
        if cached is not None:
            snapshot["authenticated"] = True
            snapshot["token_date_ist"] = cached.date_ist
            snapshot["token_preview"] = mask_token(cached.access_token)
    except Exception as exc:
        logger.debug("Shoonya snapshot unavailable: %s", exc)
    return snapshot


def _fetch_server_public_ip(timeout: float = 2.5) -> str:
    """Resolve this server's current outbound IPv4 address for Shoonya IP allowlisting."""
    for url in ("https://api.ipify.org", "https://ipv4.icanhazip.com"):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.ok:
                candidate = resp.text.strip()
                parts = candidate.split(".")
                if len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts):
                    return candidate
        except Exception as exc:
            logger.debug("Outbound IP lookup failed via %s: %s", url, exc)
    return ""


class BotController:
    """Thread-safe lifecycle controller for TradingBotOrchestrator + keep-alive ping."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.base_settings = settings or Settings.from_env()
        self._lock = threading.RLock()
        self._bot: Any = None
        self._thread: threading.Thread | None = None
        self._started_at_ist: str = ""
        self._mode: str = self.base_settings.strategy_mode
        self._last_error: str = ""

        self._keepalive_stop = threading.Event()
        self._keepalive_thread: threading.Thread | None = None
        self._last_keepalive_ist: str = ""
        self._keepalive_count: int = 0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self, mode: str = "balanced", exclude_previous: bool = False) -> tuple[bool, str]:
        """Start the live trading orchestrator in a background thread."""
        clean_mode = mode if mode in ("strict", "balanced", "pure_smc") else "balanced"
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True, "Bot is already running."

            auth_info = _shoonya_auth_snapshot()
            if not auth_info["configured"]:
                return False, "Missing Shoonya API keys in environment."
            if not auth_info["authenticated"] and not os.getenv("SHOONYA_AUTH_CODE", "").strip():
                return (
                    False,
                    "Shoonya daily login required. Click 'Shoonya Login', authorize in browser, and paste the code.",
                )

            from main import TradingBotOrchestrator

            if clean_mode == "pure_smc":
                run_settings = replace(self.base_settings, strategy_mode="balanced", pure_smc_only=True)
            elif clean_mode == "balanced":
                run_settings = replace(self.base_settings, strategy_mode="balanced", pure_smc_only=False)
            else:
                run_settings = replace(self.base_settings, strategy_mode="strict")
            bot = TradingBotOrchestrator(settings=run_settings, headless=True)
            self._bot = bot
            self._mode = clean_mode
            self._last_error = ""
            self._started_at_ist = datetime.now(IST).isoformat(timespec="seconds")

            def _runner() -> None:
                try:
                    bot.run_once_now(force_premarket=True, exclude_previous=exclude_previous)
                except Exception as exc:
                    logger.exception("Background bot runner stopped with error: %s", exc)
                    with self._lock:
                        self._last_error = str(exc)

            self._thread = threading.Thread(
                target=_runner,
                name="bot-orchestrator",
                daemon=True,
            )
            self._thread.start()
            self._ensure_keepalive_thread()
            return True, f"Bot started in {clean_mode} mode."

    def stop(self) -> tuple[bool, str]:
        """Signal the active bot thread to stop cleanly."""
        with self._lock:
            bot = self._bot
            running = self._thread is not None and self._thread.is_alive()
            if bot is not None:
                bot.request_stop()
            self._keepalive_stop.set()
            return True, ("Bot stop requested." if running else "Bot is already stopped.")

    def _ensure_keepalive_thread(self) -> None:
        keep_url = (self.base_settings.keepalive_url or "").strip().rstrip("/")
        if not keep_url:
            return
        if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
            return

        self._keepalive_stop.clear()

        def _ping_loop() -> None:
            from main import is_trading_day

            health_url = f"{keep_url}/health"
            logger.info("Render market-hours keep-alive started -> %s", health_url)
            while not self._keepalive_stop.wait(KEEPALIVE_INTERVAL_SECONDS):
                if not self.is_running:
                    break
                now_ist = datetime.now(IST)
                if not is_trading_day(now_ist):
                    continue
                if not (KEEPALIVE_START_TIME <= now_ist.time() < KEEPALIVE_STOP_TIME):
                    continue
                try:
                    requests.get(health_url, timeout=10)
                    with self._lock:
                        self._last_keepalive_ist = now_ist.isoformat(timespec="seconds")
                        self._keepalive_count += 1
                except Exception as exc:
                    logger.debug("Keep-alive ping error: %s", exc)

        self._keepalive_thread = threading.Thread(
            target=_ping_loop,
            name="render-keepalive",
            daemon=True,
        )
        self._keepalive_thread.start()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            active_syms: list[str] = []
            if running and self._bot is not None:
                try:
                    active_syms = sorted(self._bot.strategy.watchlist.keys())
                except Exception:
                    active_syms = []
            return {
                "running": running,
                "mode": self._mode,
                "started_at_ist": self._started_at_ist if running else "",
                "last_error": self._last_error,
                "active_symbols": active_syms,
                "database_backend": "postgresql" if is_postgres_url(self.base_settings.database_url) else "sqlite",
                "keepalive_url": self.base_settings.keepalive_url,
                "keepalive_active": self._keepalive_thread is not None and self._keepalive_thread.is_alive(),
                "last_keepalive_ist": self._last_keepalive_ist,
                "keepalive_count": self._keepalive_count,
            }


def _restore_watchlist_from_db(cfg: Settings) -> dict[str, Any] | None:
    """Restore cached watchlist_today JSON from PostgreSQL if ephemeral local file is absent."""
    if not is_postgres_url(cfg.database_url):
        return None
    try:
        db = SignalDatabase(db_path=cfg.signals_db_path, database_url=cfg.database_url)
        blob = db.load_kv("watchlist_today")
        if not blob:
            return None
        parsed = json.loads(blob)
        cfg.watchlist_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.watchlist_path.write_text(blob, encoding="utf-8")
        return parsed
    except Exception as exc:
        logger.debug("Could not restore watchlist from Postgres: %s", exc)
        return None


def _list_daily_symbols(cfg: Settings) -> list[str]:
    """Discover all symbols with daily historical CSVs across KB and local cache."""
    syms: list[str] = []
    seen: set[str] = set()
    kb_map = parse_kb_daily_datasets(cfg.knowledge_base_path)
    for sym in kb_map:
        if sym == "TATAMOTORS":
            continue
        if sym not in seen:
            seen.add(sym)
            syms.append(sym)
    for folder in (cfg.daily_historical_dir, cfg.kb_historical_dir):
        if folder.exists():
            for csv_file in sorted(folder.glob("*_1d.csv")):
                sym = csv_file.stem.removesuffix("_1d").upper()
                if sym and sym not in seen:
                    seen.add(sym)
                    syms.append(sym)
    return syms


def build_market_overview(cfg: Settings) -> list[dict[str, Any]]:
    """Build daily trend, 52W range, and S/R summary for all loaded historical stocks."""
    overview: list[dict[str, Any]] = []
    for sym in _list_daily_symbols(cfg):
        try:
            df = load_daily_history(
                sym,
                daily_dir=cfg.daily_historical_dir,
                kb_dir=cfg.kb_historical_dir,
                kb_path=cfg.knowledge_base_path,
            )
            if df.empty or len(df) < 2:
                continue
            last_close = float(df["close"].iloc[-1])
            prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else last_close
            day_chg = ((last_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
            ctx = compute_daily_context(df, current_price=last_close, symbol=sym)
            display_sym = "TATAMOTORS (TMPV)" if sym == "TMPV" else sym
            overview.append(
                {
                    "symbol": sym,
                    "display_symbol": display_sym,
                    "bars_count": len(df),
                    "start_date": str(df["date"].iloc[0]),
                    "end_date": str(df["date"].iloc[-1]),
                    "last_close": round(last_close, 2),
                    "day_chg_pct": round(day_chg, 2),
                    "ema_20": ctx.ema_20 if ctx else round(last_close, 2),
                    "ema_50": ctx.ema_50 if ctx else round(last_close, 2),
                    "ema_200": ctx.ema_200 if ctx else round(last_close, 2),
                    "high_52w": ctx.high_52w if ctx else round(float(df["high"].max()), 2),
                    "low_52w": ctx.low_52w if ctx else round(float(df["low"].min()), 2),
                    "nearest_support": ctx.nearest_support if ctx else None,
                    "nearest_resistance": ctx.nearest_resistance if ctx else None,
                    "trend_regime": ctx.trend_regime if ctx else "SIDEWAYS",
                }
            )
        except Exception as exc:
            logger.debug("Market overview skipped %s: %s", sym, exc)
    return overview


def build_stock_chart_payload(symbol: str, range_key: str, cfg: Settings) -> dict[str, Any]:
    """Return price + EMA20/EMA200 series for the requested historical range."""
    sym = (symbol or "HDFCBANK").strip().upper().removesuffix("-EQ")
    df = load_daily_history(
        sym,
        daily_dir=cfg.daily_historical_dir,
        kb_dir=cfg.kb_historical_dir,
        kb_path=cfg.knowledge_base_path,
    )
    if df.empty:
        return {"symbol": sym, "range": range_key, "points": [], "context": None}

    work = df.copy()
    work["ema20"] = work["close"].ewm(span=20, adjust=False).mean()
    work["ema200"] = work["close"].ewm(span=200, adjust=False).mean()

    range_bars = {
        "1M": 22,
        "6M": 126,
        "1Y": 252,
        "5Y": 1260,
        "10Y": len(work),
    }.get((range_key or "1Y").upper(), 252)
    sliced = work.tail(max(10, range_bars)).reset_index(drop=True)
    step = max(1, len(sliced) // 220)
    idx_list = list(range(0, len(sliced), step))
    if idx_list and idx_list[-1] != len(sliced) - 1:
        idx_list.append(len(sliced) - 1)
    sampled = sliced.iloc[idx_list]

    ctx = compute_daily_context(work, current_price=float(work["close"].iloc[-1]), symbol=sym)
    last_close = float(work["close"].iloc[-1])
    prev_close = float(work["close"].iloc[-2]) if len(work) >= 2 else last_close
    day_chg = ((last_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    return {
        "symbol": sym,
        "display_symbol": "TATAMOTORS (TMPV)" if sym in ("TMPV", "TATAMOTORS") else sym,
        "range": (range_key or "1Y").upper(),
        "last_close": round(last_close, 2),
        "day_chg_pct": round(day_chg, 2),
        "points": [
            {
                "date": str(r["date"]),
                "close": round(float(r["close"]), 2),
                "ema20": round(float(r["ema20"]), 2),
                "ema200": round(float(r["ema200"]), 2),
                "volume": int(r["volume"]),
            }
            for _, r in sampled.iterrows()
        ],
        "context": {
            "trend_regime": ctx.trend_regime,
            "ema_20": ctx.ema_20,
            "ema_50": ctx.ema_50,
            "ema_200": ctx.ema_200,
            "high_52w": ctx.high_52w,
            "low_52w": ctx.low_52w,
            "nearest_support": ctx.nearest_support,
            "nearest_resistance": ctx.nearest_resistance,
            "bars_count": ctx.bars_count,
            "start_date": ctx.start_date,
            "end_date": ctx.end_date,
        }
        if ctx
        else None,
    }


def build_dashboard_payload(
    settings: Settings | None = None,
    kb_registry_path: Path = DEFAULT_KB_REGISTRY,
    kb_rejected_path: Path = DEFAULT_KB_REJECTED,
    kb_inbox_dir: Path = DEFAULT_KB_INBOX,
    kb_md_path: Path = DEFAULT_KB_MD_PATH,
    controller: BotController | None = None,
) -> dict[str, Any]:
    """Assemble live JSON payload for the web dashboard."""
    cfg = settings or Settings.from_env()
    db_url = resolve_database_url(settings=cfg)
    signals = load_all_signals(db_path=cfg.signals_db_path, database_url=db_url)
    daily_summaries = compute_daily_summaries(signals)

    watchlist_data: dict[str, Any] = {"date_ist": "", "provider": "", "items": [], "reserve_count": 0}
    raw_wl: dict[str, Any] | None = None
    if cfg.watchlist_path.exists():
        try:
            raw_wl = json.loads(cfg.watchlist_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not parse watchlist JSON: %s", exc)
    else:
        raw_wl = _restore_watchlist_from_db(cfg)

    if isinstance(raw_wl, dict):
        watchlist_data = {
            "date_ist": raw_wl.get("date_ist", ""),
            "provider": raw_wl.get("provider", ""),
            "model": raw_wl.get("model", ""),
            "items": raw_wl.get("watchlist", []),
            "reserve_count": len(raw_wl.get("reserve_pool") or []),
        }

    verified: list[dict[str, Any]] = []
    md_path = cfg.knowledge_base_path if hasattr(cfg, "knowledge_base_path") else kb_md_path
    if md_path.exists():
        for kb_s in load_kb_strategies(kb_path=md_path):
            if kb_s.status in ("VERIFIED", "NEEDS_TUNING", "TESTING"):
                verified.append(
                    {
                        "strategy_id": kb_s.strategy_id,
                        "name": kb_s.name,
                        "status": kb_s.status,
                        "direction": kb_s.direction,
                        "timeframe": "5m",
                    }
                )
    if kb_registry_path.exists():
        try:
            reg = json.loads(kb_registry_path.read_text(encoding="utf-8"))
            seen = {v["strategy_id"] for v in verified}
            for item in reg.get("strategies", []):
                if item.get("strategy_id") not in seen:
                    verified.append({**item, "status": "VERIFIED"})
        except Exception:
            pass

    rejected: list[dict[str, Any]] = []
    for rej_file in (kb_rejected_path, DEFAULT_KB_LEGACY_REJECTED):
        if rej_file.exists():
            try:
                with rej_file.open(encoding="utf-8") as fh:
                    rejected.extend(list(csv.DictReader(fh)))
            except Exception:
                pass

    inbox_count = 0
    if kb_inbox_dir.exists():
        inbox_count = sum(
            1 for p in kb_inbox_dir.iterdir() if p.is_file() and not p.name.startswith(".")
        )

    return {
        "generated_at_ist": datetime.now(IST).isoformat(timespec="seconds"),
        "config": {
            "capital_per_trade": cfg.max_capital_per_trade,
            "intraday_leverage": cfg.intraday_leverage,
            "buying_power": round(cfg.max_capital_per_trade * cfg.intraday_leverage, 2),
            "max_stock_price": cfg.max_stock_price,
            "pin_required": bool(cfg.dashboard_pin),
        },
        "bot": controller.get_status() if controller is not None else {
            "running": False,
            "mode": cfg.strategy_mode,
            "started_at_ist": "",
            "last_error": "",
            "active_symbols": [],
            "database_backend": "postgresql" if is_postgres_url(cfg.database_url) else "sqlite",
            "keepalive_url": cfg.keepalive_url,
            "keepalive_active": False,
            "last_keepalive_ist": "",
            "keepalive_count": 0,
        },
        "shoonya_auth": _shoonya_auth_snapshot(),
        "signals": signals,
        "daily_summaries": daily_summaries,
        "watchlist": watchlist_data,
        "market_overview": build_market_overview(cfg),
        "knowledge_base": {
            "verified": verified,
            "rejected": rejected,
            "inbox_count": inbox_count,
        },
    }


def make_handler(
    settings: Settings,
    html_path: Path = DEFAULT_HTML_PATH,
    kb_registry_path: Path = DEFAULT_KB_REGISTRY,
    kb_rejected_path: Path = DEFAULT_KB_REJECTED,
    kb_inbox_dir: Path = DEFAULT_KB_INBOX,
    controller: BotController | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to configured data paths & bot controller."""
    bot_ctrl = controller or BotController(settings=settings)

    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            self._send_bytes(
                json.dumps(payload).encode("utf-8"),
                "application/json; charset=utf-8",
                status=status,
            )

        def _read_json_body(self) -> dict[str, Any]:
            headers = getattr(self, "headers", None)
            if not headers:
                return {}
            try:
                length = int(headers.get("Content-Length", "0") or "0")
            except (TypeError, ValueError):
                length = 0
            if length <= 0 or not hasattr(self, "rfile") or self.rfile is None:
                return {}
            raw = self.rfile.read(min(length, 65536))
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        def _check_pin(self) -> bool:
            expected = settings.dashboard_pin
            if not expected:
                return True
            headers = getattr(self, "headers", None) or {}
            provided = str(headers.get("X-Dashboard-Pin", "")).strip()
            if not provided:
                qs = parse_qs(urlparse(self.path).query)
                provided = (qs.get("pin") or [""])[0].strip()
            if provided and hmac.compare_digest(provided, expected):
                return True
            self._send_json(
                {"error": "Valid Dashboard PIN required.", "pin_required": True},
                status=HTTPStatus.UNAUTHORIZED,
            )
            return False

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "bot_running": bot_ctrl.is_running,
                        "time_ist": datetime.now(IST).isoformat(timespec="seconds"),
                    }
                )
                return

            if path == "/shoonya/callback":
                qs = parse_qs(parsed.query)
                code = (qs.get("code") or [""])[0].strip()
                if not code:
                    self._send_bytes(b"Missing OAuth code parameter.", "text/plain; charset=utf-8", HTTPStatus.BAD_REQUEST)
                    return
                try:
                    mgr = ShoonyaAuthManager(ShoonyaConfig.from_env())
                    mgr.login_with_auth_code(code)
                    self._send_bytes(
                        b"Redirecting back to dashboard...",
                        "text/plain; charset=utf-8",
                        status=HTTPStatus.FOUND,
                        extra_headers={"Location": "/?shoonya=ok"},
                    )
                except Exception as exc:
                    self._send_bytes(
                        f"Shoonya OAuth login failed: {exc}".encode("utf-8"),
                        "text/plain; charset=utf-8",
                        status=HTTPStatus.BAD_REQUEST,
                    )
                return

            if path == "/" or path == "/index.html":
                if not html_path.exists():
                    self._send_bytes(b"Dashboard HTML missing.", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/bot/status":
                if not self._check_pin():
                    return
                self._send_json(
                    {
                        "bot": bot_ctrl.get_status(),
                        "shoonya_auth": _shoonya_auth_snapshot(),
                    }
                )
                return

            if path == "/api/server-ip":
                if not self._check_pin():
                    return
                ip = _fetch_server_public_ip()
                self._send_json(
                    {
                        "ip": ip,
                        "ok": bool(ip),
                        "time_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
                    }
                )
                return

            if path == "/api/logs":
                if not self._check_pin():
                    return
                qs = parse_qs(urlparse(self.path).query)
                try:
                    limit = int(qs.get("limit", ["200"])[0])
                except ValueError:
                    limit = 200
                try:
                    since = int(qs.get("since", ["0"])[0])
                except ValueError:
                    since = 0
                level = qs.get("level", ["ALL"])[0]
                entries, latest_seq = _DASHBOARD_LOG_BUFFER.snapshot(
                    limit=limit,
                    since_seq=since,
                    min_level=level,
                )
                self._send_json(
                    {
                        "logs": entries,
                        "latest_seq": latest_seq,
                        "bot": bot_ctrl.get_status(),
                        "shoonya_auth": _shoonya_auth_snapshot(),
                    }
                )
                return

            if path == "/api/dashboard":
                if not self._check_pin():
                    return
                payload = build_dashboard_payload(
                    settings=settings,
                    kb_registry_path=kb_registry_path,
                    kb_rejected_path=kb_rejected_path,
                    kb_inbox_dir=kb_inbox_dir,
                    controller=bot_ctrl,
                )
                self._send_json(payload)
                return

            if path == "/api/stock-chart":
                if not self._check_pin():
                    return
                qs = parse_qs(urlparse(self.path).query)
                sym = (qs.get("symbol") or ["HDFCBANK"])[0]
                rng = (qs.get("range") or ["1Y"])[0]
                self._send_json(build_stock_chart_payload(sym, rng, settings))
                return

            if path == "/api/export/daily.csv":
                if not self._check_pin():
                    return
                db_url = resolve_database_url(settings=settings)
                signals = load_all_signals(db_path=settings.signals_db_path, database_url=db_url)
                daily = compute_daily_summaries(signals)
                csv_bytes = render_csv_bytes(daily, DAILY_CSV_COLUMNS)
                self._send_bytes(
                    csv_bytes,
                    "text/csv; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="daily_pnl.csv"'},
                )
                return

            if path == "/api/export/trades.csv":
                if not self._check_pin():
                    return
                db_url = resolve_database_url(settings=settings)
                signals = load_all_signals(db_path=settings.signals_db_path, database_url=db_url)
                csv_bytes = render_csv_bytes(signals, TRADES_CSV_COLUMNS)
                self._send_bytes(
                    csv_bytes,
                    "text/csv; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="trades_history.csv"'},
                )
                return

            self._send_bytes(b"Not Found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path

            if path == "/api/export/refresh":
                if not self._check_pin():
                    return
                db_url = resolve_database_url(settings=settings)
                paths = export_all_reports(db_path=settings.signals_db_path, database_url=db_url)
                self._send_json({k: str(v) for k, v in paths.items()})
                return

            if path == "/api/auth/shoonya":
                if not self._check_pin():
                    return
                body = self._read_json_body()
                raw_code = str(body.get("code", "")).strip()
                if not raw_code:
                    self._send_json({"error": "Paste Shoonya auth code or redirect URL."}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    mgr = ShoonyaAuthManager(ShoonyaConfig.from_env())
                    rec = mgr.login_with_auth_code(raw_code)
                    self._send_json(
                        {
                            "ok": True,
                            "message": f"Shoonya connected for {rec.date_ist}.",
                            "shoonya_auth": _shoonya_auth_snapshot(),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/bot/start":
                if not self._check_pin():
                    return
                body = self._read_json_body()
                mode = str(body.get("mode", "balanced"))
                exclude_prev = bool(body.get("exclude_previous", False))
                ok, msg = bot_ctrl.start(mode=mode, exclude_previous=exclude_prev)
                self._send_json(
                    {"ok": ok, "message": msg, "bot": bot_ctrl.get_status()},
                    status=HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                )
                return

            if path == "/api/bot/stop":
                if not self._check_pin():
                    return
                ok, msg = bot_ctrl.stop()
                self._send_json({"ok": ok, "message": msg, "bot": bot_ctrl.get_status()})
                return

            if path == "/api/watchlist/refresh":
                if not self._check_pin():
                    return
                try:
                    from core.premarket_ai import run_premarket_pipeline

                    result = run_premarket_pipeline(
                        sources_path=settings.sources_path,
                        output_path=settings.watchlist_path,
                        liquid_only=settings.liquid_universe_only,
                        exclude_sectors=settings.exclude_sectors,
                    )
                    if settings.database_url and settings.watchlist_path.exists():
                        db = SignalDatabase(
                            db_path=settings.signals_db_path,
                            database_url=settings.database_url,
                        )
                        db.init_schema()
                        db.save_kv("watchlist_today", settings.watchlist_path.read_text(encoding="utf-8"))
                    self._send_json({"ok": True, "count": len(result.get("watchlist", [])), "result": result})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_bytes(b"Not Found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("HTTP %s", format % args)

    return DashboardHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    settings: Settings | None = None,
    html_path: Path = DEFAULT_HTML_PATH,
    controller: BotController | None = None,
) -> ThreadingHTTPServer:
    install_dashboard_log_handler()
    cfg = settings or Settings.from_env()
    ctrl = controller or BotController(settings=cfg)
    handler = make_handler(settings=cfg, html_path=html_path, controller=ctrl)
    return ThreadingHTTPServer((host, port), handler)


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    install_dashboard_log_handler()

    env_port = os.getenv("PORT")
    default_port = int(env_port) if env_port else 8000
    default_host = "0.0.0.0" if (env_port or os.getenv("RENDER")) else "127.0.0.1"

    parser = argparse.ArgumentParser(description="Start the NSE Intraday AI Web Dashboard.")
    parser.add_argument("--host", default=default_host, help=f"Bind host (default: {default_host}).")
    parser.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port}).")
    parser.add_argument("--open", action="store_true", help="Open the dashboard in your default browser.")
    args = parser.parse_args()

    settings = Settings.from_env()
    export_all_reports(db_path=settings.signals_db_path, database_url=settings.database_url)

    controller = BotController(settings=settings)
    server = create_server(host=args.host, port=args.port, settings=settings, controller=controller)
    url = f"http://{args.host}:{args.port}"
    print(f"NSE Intraday AI Dashboard running at {url} (Ctrl+C to stop)")
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        controller.stop()
        server.server_close()


if __name__ == "__main__":
    _main()
