"""Local Web Dashboard & Excel/CSV Server for NSE Intraday AI Helper.

Serves a Bento-style trading desk dashboard at http://127.0.0.1:8000 reading
live data from data/signals.db, data/watchlist_today.json, and knowledge_base/,
with 1-click Excel-compatible CSV exports.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from config.settings import IST, Settings
from core.exporter import (
    DAILY_CSV_COLUMNS,
    TRADES_CSV_COLUMNS,
    compute_daily_summaries,
    export_all_reports,
    load_all_signals,
    render_csv_bytes,
)

logger = logging.getLogger(__name__)

DEFAULT_HTML_PATH = Path("web/dashboard.html")
DEFAULT_KB_REGISTRY = Path("knowledge_base/registry.json")
DEFAULT_KB_REJECTED = Path("knowledge_base/rejected_log.csv")
DEFAULT_KB_INBOX = Path("knowledge_base/inbox")


def build_dashboard_payload(
    settings: Settings | None = None,
    kb_registry_path: Path = DEFAULT_KB_REGISTRY,
    kb_rejected_path: Path = DEFAULT_KB_REJECTED,
    kb_inbox_dir: Path = DEFAULT_KB_INBOX,
) -> dict[str, Any]:
    """Assemble live JSON payload for the web dashboard."""
    cfg = settings or Settings.from_env()
    signals = load_all_signals(db_path=cfg.signals_db_path)
    daily_summaries = compute_daily_summaries(signals)

    watchlist_data: dict[str, Any] = {"date_ist": "", "provider": "", "items": []}
    if cfg.watchlist_path.exists():
        try:
            raw_wl = json.loads(cfg.watchlist_path.read_text(encoding="utf-8"))
            watchlist_data = {
                "date_ist": raw_wl.get("date_ist", ""),
                "provider": raw_wl.get("provider", ""),
                "model": raw_wl.get("model", ""),
                "items": raw_wl.get("watchlist", []),
            }
        except Exception as exc:
            logger.warning("Could not parse watchlist JSON: %s", exc)

    verified: list[dict[str, Any]] = []
    if kb_registry_path.exists():
        try:
            reg = json.loads(kb_registry_path.read_text(encoding="utf-8"))
            verified = reg.get("strategies", [])
        except Exception:
            verified = []

    rejected: list[dict[str, Any]] = []
    if kb_rejected_path.exists():
        try:
            with kb_rejected_path.open(encoding="utf-8") as fh:
                rejected = list(csv.DictReader(fh))
        except Exception:
            rejected = []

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
        },
        "signals": signals,
        "daily_summaries": daily_summaries,
        "watchlist": watchlist_data,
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
) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to configured data paths."""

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

        def do_GET(self) -> None:
            path = urlparse(self.path).path

            if path == "/" or path == "/index.html":
                if not html_path.exists():
                    self._send_bytes(b"Dashboard HTML missing.", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/dashboard":
                payload = build_dashboard_payload(
                    settings=settings,
                    kb_registry_path=kb_registry_path,
                    kb_rejected_path=kb_rejected_path,
                    kb_inbox_dir=kb_inbox_dir,
                )
                self._send_bytes(
                    json.dumps(payload).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if path == "/api/export/daily.csv":
                signals = load_all_signals(db_path=settings.signals_db_path)
                daily = compute_daily_summaries(signals)
                csv_bytes = render_csv_bytes(daily, DAILY_CSV_COLUMNS)
                self._send_bytes(
                    csv_bytes,
                    "text/csv; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="daily_pnl.csv"'},
                )
                return

            if path == "/api/export/trades.csv":
                signals = load_all_signals(db_path=settings.signals_db_path)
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
                paths = export_all_reports(db_path=settings.signals_db_path)
                self._send_bytes(
                    json.dumps({k: str(v) for k, v in paths.items()}).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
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
) -> ThreadingHTTPServer:
    cfg = settings or Settings.from_env()
    handler = make_handler(settings=cfg, html_path=html_path)
    return ThreadingHTTPServer((host, port), handler)


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Start the NSE Intraday AI Web Dashboard.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--open", action="store_true", help="Open the dashboard in your default browser.")
    args = parser.parse_args()

    settings = Settings.from_env()
    export_all_reports(db_path=settings.signals_db_path)

    server = create_server(host=args.host, port=args.port, settings=settings)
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
        server.server_close()


if __name__ == "__main__":
    _main()
