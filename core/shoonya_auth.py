"""Shoonya OAuth 2.0 authentication & daily access token manager.

Read-only market-data authentication wrapper around NorenRestApiOAuth.
Never places, modifies, or executes orders.
"""

from __future__ import annotations

import json
import logging
import os
import webbrowser
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from NorenRestApiPy.NorenApi import NorenApi

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")

DEFAULT_OAUTH_URL = "https://api.shoonya.com/OAuthlogin/authorize/oauth"
DEFAULT_HOST = "https://api.shoonya.com/NorenWClientAPI"
DEFAULT_WS_URL = "wss://api.shoonya.com/NorenWSAPI/"
DEFAULT_TOKEN_CACHE = "data/shoonya_token.json"

NSE_SYMBOL_ALIASES: dict[str, str] = {
    "BAJAJAUTO": "BAJAJ-AUTO",
    "WELSPUNCORP": "WELCORP",
    "DIVLABS": "DIVISLAB",
    "M&M": "M&M",
}


class ShoonyaAuthError(RuntimeError):
    """Raised when Shoonya OAuth configuration or login fails."""


@dataclass(frozen=True)
class ShoonyaConfig:
    """Configuration for Shoonya OAuth 2.0 authentication."""

    uid: str
    api_key: str
    secret_key: str
    oauth_url: str = DEFAULT_OAUTH_URL
    host: str = DEFAULT_HOST
    ws_url: str = DEFAULT_WS_URL
    token_cache_path: Path = Path(DEFAULT_TOKEN_CACHE)

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "ShoonyaConfig":
        """Load Shoonya configuration from environment / .env file."""
        load_dotenv(dotenv_path=env_path, override=False)

        uid = os.getenv("SHOONYA_UID", "").strip()
        api_key = (
            os.getenv("SHOONYA_CLIENT_ID") or os.getenv("SHOONYA_API_KEY") or ""
        ).strip()
        secret_key = (
            os.getenv("SHOONYA_SECRET_CODE") or os.getenv("SHOONYA_SECRET_KEY") or ""
        ).strip()

        missing = [
            name
            for name, val in (
                ("SHOONYA_UID", uid),
                ("SHOONYA_API_KEY (or SHOONYA_CLIENT_ID)", api_key),
                ("SHOONYA_SECRET_KEY (or SHOONYA_SECRET_CODE)", secret_key),
            )
            if not val
        ]
        if missing:
            raise ShoonyaAuthError(
                f"Missing required environment variable(s): {', '.join(missing)}. "
                "Populate them in .env (see .env.example)."
            )

        # Strip trailing slash from host because NorenApi concatenates '/Route' directly.
        host = os.getenv("SHOONYA_HOST", DEFAULT_HOST).strip().rstrip("/")
        oauth_url = os.getenv("SHOONYA_OAUTH_URL", DEFAULT_OAUTH_URL).strip()
        ws_url = os.getenv("SHOONYA_WS_URL", DEFAULT_WS_URL).strip()
        cache_path = Path(os.getenv("SHOONYA_TOKEN_CACHE", DEFAULT_TOKEN_CACHE).strip())

        return cls(
            uid=uid,
            api_key=api_key,
            secret_key=secret_key,
            oauth_url=oauth_url,
            host=host,
            ws_url=ws_url,
            token_cache_path=cache_path,
        )


@dataclass
class TokenRecord:
    """Persisted daily OAuth session metadata."""

    date_ist: str
    uid: str
    account_id: str
    access_token: str
    refresh_token: str
    created_at_ist: str


def extract_auth_code(raw_input: str) -> str:
    """Extract the OAuth authorization code from a raw code or pasted redirect URL."""
    text = raw_input.strip()
    if not text:
        raise ShoonyaAuthError("Authorization code input was empty.")

    if text.startswith(("http://", "https://")):
        parsed = urlparse(text)
        params = parse_qs(parsed.query)
        codes = params.get("code")
        if codes and codes[0].strip():
            return codes[0].strip()
        raise ShoonyaAuthError(
            "No 'code' query parameter found in the pasted redirect URL."
        )

    if "code=" in text:
        params = parse_qs(text.lstrip("?"))
        codes = params.get("code")
        if codes and codes[0].strip():
            return codes[0].strip()

    return text


def mask_token(token: str) -> str:
    """Return a safely masked token preview for logs."""
    if len(token) <= 8:
        return "****"
    return f"{token[:4]}...{token[-4:]}"


class ShoonyaAuthManager:
    """Manages Shoonya OAuth 2.0 login, daily token caching, and read-only session setup."""

    def __init__(self, config: ShoonyaConfig) -> None:
        self.config = config
        self.api = NorenApi(host=config.host, websocket=config.ws_url)

    @staticmethod
    def _today_ist() -> str:
        return datetime.now(IST).strftime("%Y-%m-%d")

    def get_oauth_login_url(self) -> str:
        """Build the Shoonya OAuth 2.0 browser authorization URL."""
        return self.api.getOAuthURL(self.config.oauth_url, self.config.api_key)

    def _apply_session(self, access_token: str, uid: str, account_id: str) -> None:
        """Apply token to both REST headers and WebSocket credentials.

        NorenApi.injectOAuthHeader() sets HTTP headers but does not populate
        __access_token used by the WebSocket auth frame, whereas
        set_credentials() sets __access_token but not __OAuthHeaders.
        Calling both ensures REST lookups and WebSocket streaming both work.
        """
        self.api.injectOAuthHeader(access_token, uid, account_id)
        self.api.set_credentials(access_token, uid, account_id)

    def _kv_store(self) -> Any | None:
        """Return SignalDatabase backed by DATABASE_URL when using default token cache."""
        db_url = os.getenv("DATABASE_URL", "").strip()
        if not db_url:
            return None
        if self.config.token_cache_path != Path(DEFAULT_TOKEN_CACHE):
            return None
        from core.db import SignalDatabase

        db = SignalDatabase(db_path=self.config.token_cache_path.parent / "signals.db", database_url=db_url)
        db.init_schema()
        return db

    def _load_cached_token(self) -> TokenRecord | None:
        path = self.config.token_cache_path
        raw: dict | None = None
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Ignoring unreadable token cache at %s: %s", path, exc)
                raw = None
        elif (kv := self._kv_store()) is not None:
            try:
                blob = kv.load_kv("shoonya_token")
                if blob:
                    raw = json.loads(blob)
            except Exception as exc:
                logger.warning("Ignoring unreadable remote token cache: %s", exc)

        if not raw:
            return None

        try:
            record = TokenRecord(**raw)
        except Exception as exc:
            logger.warning("Invalid cached token payload: %s", exc)
            return None

        if record.date_ist != self._today_ist():
            logger.info("Cached token is from %s (stale); re-authentication required.", record.date_ist)
            return None

        if record.uid != self.config.uid:
            logger.info("Cached token belongs to a different UID; re-authentication required.")
            return None

        if not record.access_token:
            return None

        return record

    def _save_cached_token(self, record: TokenRecord) -> None:
        path = self.config.token_cache_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(record), indent=2)
        path.write_text(payload, encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        if (kv := self._kv_store()) is not None:
            try:
                kv.save_kv("shoonya_token", payload)
            except Exception as exc:
                logger.warning("Failed persisting token to DATABASE_URL: %s", exc)

    def clear_cached_token(self) -> None:
        """Remove cached daily token if present."""
        if self.config.token_cache_path.exists():
            self.config.token_cache_path.unlink()
        if (kv := self._kv_store()) is not None:
            try:
                kv.delete_kv("shoonya_token")
            except Exception as exc:
                logger.warning("Failed clearing remote token: %s", exc)

    def validate_session(self) -> bool:
        """Verify the active session with a lightweight read-only REST call."""
        try:
            resp = self.api.get_limits()
        except Exception as exc:
            logger.warning("Session validation request failed: %s", exc)
            return False

        return isinstance(resp, dict) and resp.get("stat") == "Ok"

    def login_with_auth_code(self, raw_auth_code: str) -> TokenRecord:
        """Exchange an OAuth authorization code for a daily access token."""
        auth_code = extract_auth_code(raw_auth_code)

        # Capture NorenRestApiPy debug logs so Shoonya's exact emsg surfaces on failure.
        noren_logger = logging.getLogger("NorenRestApiPy.NorenApi")
        captured_logs: list[str] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured_logs.append(record.getMessage())

        handler = _CaptureHandler(level=logging.DEBUG)
        prev_level = noren_logger.level
        noren_logger.setLevel(logging.DEBUG)
        noren_logger.addHandler(handler)
        try:
            result = self.api.getAccessToken(
                auth_code,
                self.config.secret_key,
                self.config.api_key,
                self.config.uid,
            )
        finally:
            noren_logger.removeHandler(handler)
            noren_logger.setLevel(prev_level)

        if not result or len(result) < 4:
            broker_reply = next(
                (msg for msg in reversed(captured_logs) if "Error occured:" in msg or "Response:" in msg),
                "",
            )
            detail = f" Broker response: {broker_reply}" if broker_reply else ""
            uid_hint = (
                " Note: SHOONYA_UID should normally be your bare User ID (without '_U'), "
                "while SHOONYA_API_KEY is your Client ID (with '_U')."
                if self.config.uid.endswith("_U")
                else ""
            )
            raise ShoonyaAuthError(
                "Shoonya OAuth token exchange failed. Check your auth code, "
                f"SHOONYA_UID, SHOONYA_API_KEY, SHOONYA_SECRET_KEY, and IP whitelist.{detail}{uid_hint}"
            )

        access_token, user_id, refresh_token, account_id = result
        self._apply_session(access_token, user_id, account_id)

        record = TokenRecord(
            date_ist=self._today_ist(),
            uid=user_id,
            account_id=account_id,
            access_token=access_token,
            refresh_token=refresh_token or "",
            created_at_ist=datetime.now(IST).isoformat(timespec="seconds"),
        )
        self._save_cached_token(record)
        logger.info(
            "Shoonya OAuth login succeeded for %s (token %s).",
            user_id,
            mask_token(access_token),
        )
        return record

    def authenticate(
        self,
        auth_code: str | None = None,
        open_browser: bool = True,
        force_refresh: bool = False,
    ) -> NorenApi:
        """Return an authenticated NorenApi client using cached or fresh OAuth token."""
        if not force_refresh:
            cached = self._load_cached_token()
            if cached is not None:
                self._apply_session(cached.access_token, cached.uid, cached.account_id)
                if self.validate_session():
                    logger.info(
                        "Reused cached daily Shoonya session for %s (%s).",
                        cached.uid,
                        mask_token(cached.access_token),
                    )
                    return self.api
                logger.info("Cached Shoonya token failed validation; refreshing OAuth login.")
                self.clear_cached_token()

        code_to_use = auth_code or os.getenv("SHOONYA_AUTH_CODE", "").strip()
        if not code_to_use:
            login_url = self.get_oauth_login_url()
            print("\n=== Shoonya OAuth 2.0 Login ===")
            print(f"Open this URL in your browser and authorize:\n{login_url}\n")
            if open_browser:
                try:
                    webbrowser.open(login_url)
                except Exception:
                    pass
            code_to_use = input(
                "Paste the 'code' value (or full redirect URL) here: "
            ).strip()

        self.login_with_auth_code(code_to_use)
        return self.api


def resolve_nse_equity_tokens(
    api: NorenApi,
    symbols: Iterable[str],
) -> dict[str, dict[str, str]]:
    """Resolve NSE equity symbols (e.g., RELIANCE) to instrument metadata.

    Strictly selects NSE Cash Equity (-EQ) scrips—no indices, no F&O.
    Returns a mapping keyed by 'NSE|<token>' -> {'exchange': 'NSE', 'token': ..., 'symbol': ..., 'tsym': ...}.
    """
    resolved: dict[str, dict[str, str]] = {}
    for raw_symbol in symbols:
        sym = raw_symbol.strip().upper().removesuffix("-EQ")
        if not sym:
            continue
        lookup_sym = NSE_SYMBOL_ALIASES.get(sym, sym)

        target_tsym = f"{lookup_sym}-EQ"
        resp = api.searchscrip(exchange="NSE", searchtext=target_tsym)
        values = (resp or {}).get("values") or []
        if not values:
            resp = api.searchscrip(exchange="NSE", searchtext=lookup_sym)
            values = (resp or {}).get("values") or []

        match = None
        for item in values:
            if item.get("exch") == "NSE" and item.get("tsym", "").upper() == target_tsym:
                match = item
                break

        if match is None:
            for item in values:
                if item.get("exch") == "NSE" and item.get("tsym", "").upper().endswith("-EQ"):
                    match = item
                    break

        if match is None and lookup_sym == "TATAMOTORS":
            # Post-demerger fallback: legacy TATAMOTORS renamed to TMPV on NSE.
            for alt_sym in ("TMPV", "TMCV"):
                alt_target = f"{alt_sym}-EQ"
                resp = api.searchscrip(exchange="NSE", searchtext=alt_target)
                alt_vals = (resp or {}).get("values") or []
                for item in alt_vals:
                    if item.get("exch") == "NSE" and item.get("tsym", "").upper() == alt_target:
                        match = item
                        break
                if match is not None:
                    break

        if match is None:
            logger.warning("Could not resolve NSE equity token for symbol '%s'.", sym)
            continue

        token = str(match["token"])
        instrument_key = f"NSE|{token}"
        resolved[instrument_key] = {
            "exchange": "NSE",
            "token": token,
            "symbol": sym,
            "tsym": str(match["tsym"]),
        }

    return resolved


def resolve_nifty50_token(api: NorenApi) -> dict[str, str] | None:
    """Resolve NIFTY 50 NSE index token for live intraday regime filtering."""
    try:
        resp = api.searchscrip(exchange="NSE", searchtext="Nifty 50")
    except Exception as exc:
        logger.warning("NIFTY 50 token lookup failed: %s", exc)
        return None
    values = (resp or {}).get("values") or []
    for item in values:
        if item.get("exch") != "NSE":
            continue
        tsym_up = str(item.get("tsym", "")).strip().upper()
        tok = str(item.get("token", "")).strip()
        if tsym_up in ("NIFTY 50", "NIFTY50", "NIFTY") or tok == "26000":
            return {
                "exchange": "NSE",
                "token": tok,
                "symbol": "NIFTY50",
                "tsym": str(item.get("tsym", "Nifty 50")),
            }
    return None


def _main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Test Shoonya OAuth 2.0 login and daily token caching."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached daily token and force a fresh OAuth login.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print OAuth URL without launching the system browser.",
    )
    parser.add_argument(
        "--resolve",
        nargs="*",
        default=["RELIANCE", "TCS", "INFY"],
        help="Optional NSE equity symbols to resolve via searchscrip after login.",
    )
    args = parser.parse_args()

    config = ShoonyaConfig.from_env()
    manager = ShoonyaAuthManager(config)
    api = manager.authenticate(open_browser=not args.no_browser, force_refresh=args.force)

    valid = manager.validate_session()
    print(f"Session valid: {valid}")
    if args.resolve:
        instruments = resolve_nse_equity_tokens(api, args.resolve)
        print("Resolved NSE Equities:")
        for key, meta in instruments.items():
            print(f"  {meta['tsym']} -> {key}")


if __name__ == "__main__":
    _main()
