"""Shoonya OAuth 2.0 WebSocket live tick streamer & 1m/5m OHLCV candle builder.

Uses Shoonya's WebSocket touchline stream ONLY—never polls REST quotes and
never includes order-placement logic.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

import certifi
import pandas as pd
from NorenRestApiPy.NorenApi import FeedType, NorenApi

from core.shoonya_auth import ShoonyaAuthManager, ShoonyaConfig, resolve_nse_equity_tokens

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")

TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
}


@dataclass(frozen=True)
class Candle:
    """Completed or in-progress OHLCV bar in IST."""

    instrument: str
    exchange: str
    token: str
    symbol: str
    timeframe: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    tick_count: int

    def to_dict(self) -> dict:
        return {
            "instrument": self.instrument,
            "exchange": self.exchange,
            "token": self.token,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "timestamp": self.timestamp,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "tick_count": self.tick_count,
        }


@dataclass
class _ActiveBar:
    instrument: str
    exchange: str
    token: str
    symbol: str
    timeframe: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    tick_count: int

    def to_candle(self) -> Candle:
        return Candle(
            instrument=self.instrument,
            exchange=self.exchange,
            token=self.token,
            symbol=self.symbol,
            timeframe=self.timeframe,
            timestamp=self.timestamp,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            tick_count=self.tick_count,
        )


def _safe_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_feed_time(raw_ft: object) -> datetime:
    """Convert Shoonya 'ft' epoch seconds to timezone-aware IST datetime."""
    if raw_ft is not None and raw_ft != "":
        try:
            epoch_sec = float(raw_ft)
            if epoch_sec > 0:
                return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).astimezone(IST)
        except (TypeError, ValueError, OSError):
            pass
    return datetime.now(IST)


def floor_to_timeframe(ts: datetime, minutes: int) -> datetime:
    """Floor an IST datetime to the start of its N-minute candle bucket."""
    ts_ist = ts.astimezone(IST) if ts.tzinfo else ts.replace(tzinfo=IST)
    floored_minute = (ts_ist.minute // minutes) * minutes
    return ts_ist.replace(minute=floored_minute, second=0, microsecond=0)


def parse_shoonya_tpseries(rows: list[dict] | None) -> pd.DataFrame:
    """Convert Shoonya get_time_price_series() output into an IST-indexed OHLCV DataFrame."""
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    parsed: list[dict] = []
    for row in rows:
        raw_time = row.get("time")
        if not raw_time:
            continue
        try:
            ts = datetime.strptime(str(raw_time).strip(), "%d-%m-%Y %H:%M:%S").replace(tzinfo=IST)
            parsed.append(
                {
                    "timestamp": ts,
                    "open": float(row["into"]),
                    "high": float(row["inth"]),
                    "low": float(row["intl"]),
                    "close": float(row["intc"]),
                    "volume": float(row.get("intv") or row.get("v") or 0.0),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue

    if not parsed:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame(parsed).set_index("timestamp")
    return df[~df.index.duplicated(keep="last")].sort_index()


class CandleAggregator:
    """Thread-safe 1m and 5m OHLCV candle builder from live price/volume ticks."""

    def __init__(
        self,
        timeframes: tuple[str, ...] = ("1m", "5m"),
        max_history: int = 500,
        on_candle_close: Callable[[Candle], None] | None = None,
    ) -> None:
        for tf in timeframes:
            if tf not in TIMEFRAME_MINUTES:
                raise ValueError(f"Unsupported timeframe '{tf}'. Expected one of {tuple(TIMEFRAME_MINUTES)}.")
        self.timeframes = timeframes
        self.max_history = max_history
        self.on_candle_close = on_candle_close

        self._lock = threading.RLock()
        self._active: dict[tuple[str, str], _ActiveBar] = {}
        self._history: dict[tuple[str, str], list[Candle]] = defaultdict(list)

    def update(
        self,
        instrument: str,
        exchange: str,
        token: str,
        symbol: str,
        price: float,
        volume_delta: float,
        timestamp: datetime,
    ) -> list[Candle]:
        """Incorporate a trade tick and return any candles closed by bucket rollover."""
        if price <= 0:
            return []

        vol = max(0.0, volume_delta)
        closed: list[Candle] = []

        with self._lock:
            for tf in self.timeframes:
                minutes = TIMEFRAME_MINUTES[tf]
                bucket = floor_to_timeframe(timestamp, minutes)
                key = (instrument, tf)
                bar = self._active.get(key)

                if bar is None:
                    self._active[key] = _ActiveBar(
                        instrument=instrument,
                        exchange=exchange,
                        token=token,
                        symbol=symbol,
                        timeframe=tf,
                        timestamp=bucket,
                        open=price,
                        high=price,
                        low=price,
                        close=price,
                        volume=vol,
                        tick_count=1,
                    )
                    continue

                if bucket < bar.timestamp:
                    # Ignore out-of-order stale ticks belonging to an already closed bar.
                    continue

                if bucket > bar.timestamp:
                    finished = bar.to_candle()
                    self._append_history(key, finished)
                    closed.append(finished)
                    self._active[key] = _ActiveBar(
                        instrument=instrument,
                        exchange=exchange,
                        token=token,
                        symbol=symbol,
                        timeframe=tf,
                        timestamp=bucket,
                        open=price,
                        high=price,
                        low=price,
                        close=price,
                        volume=vol,
                        tick_count=1,
                    )
                else:
                    bar.high = max(bar.high, price)
                    bar.low = min(bar.low, price)
                    bar.close = price
                    bar.volume += vol
                    bar.tick_count += 1

        self._emit_closed(closed)
        return closed

    def flush_completed(
        self,
        now: datetime | None = None,
        grace_seconds: float = 1.5,
    ) -> list[Candle]:
        """Close any active bars whose candle interval + grace period has elapsed."""
        current = now.astimezone(IST) if (now and now.tzinfo) else (now.replace(tzinfo=IST) if now else datetime.now(IST))
        closed: list[Candle] = []

        with self._lock:
            for key, bar in list(self._active.items()):
                _, tf = key
                minutes = TIMEFRAME_MINUTES[tf]
                bucket_end = bar.timestamp + timedelta(minutes=minutes, seconds=grace_seconds)
                if current >= bucket_end:
                    finished = bar.to_candle()
                    self._append_history(key, finished)
                    closed.append(finished)
                    del self._active[key]

        self._emit_closed(closed)
        return closed

    def _append_history(self, key: tuple[str, str], candle: Candle) -> None:
        buf = self._history[key]
        buf.append(candle)
        if len(buf) > self.max_history:
            del buf[: len(buf) - self.max_history]

    def _emit_closed(self, closed: list[Candle]) -> None:
        if not self.on_candle_close:
            return
        for candle in closed:
            try:
                self.on_candle_close(candle)
            except Exception:
                logger.exception("Error inside on_candle_close callback for %s", candle.instrument)

    def get_candles(
        self,
        instrument: str,
        timeframe: str = "1m",
        include_active: bool = False,
    ) -> list[Candle]:
        """Return closed (and optionally active) Candle objects for an instrument."""
        key = (instrument, timeframe)
        with self._lock:
            candles = list(self._history.get(key, []))
            if include_active and key in self._active:
                candles.append(self._active[key].to_candle())
            return candles

    def get_candles_df(
        self,
        instrument: str,
        timeframe: str = "1m",
        include_active: bool = False,
    ) -> pd.DataFrame:
        """Return OHLCV candles as a pandas DataFrame indexed by IST timestamp."""
        candles = self.get_candles(instrument, timeframe=timeframe, include_active=include_active)
        if not candles:
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume", "tick_count", "symbol", "timeframe"]
            )
        df = pd.DataFrame([c.to_dict() for c in candles])
        return df.set_index("timestamp").sort_index()

    def remove_instrument(self, instrument: str) -> None:
        """Drop any in-progress bar state for a rotated-out instrument."""
        with self._lock:
            for tf in self.timeframes:
                self._active.pop((instrument, tf), None)


class ShoonyaWebSocketFeed:
    """Streams live NSE equity ticks via Shoonya OAuth 2.0 WebSocket and builds 1m/5m candles."""

    def __init__(
        self,
        api: NorenApi,
        instruments: dict[str, dict[str, str]],
        timeframes: tuple[str, ...] = ("1m", "5m"),
        on_candle_close: Callable[[Candle], None] | None = None,
        on_tick: Callable[[dict], None] | None = None,
        flush_grace_seconds: float = 1.5,
    ) -> None:
        self._api = api
        self._instruments = dict(instruments)
        self._subscribe_list = list(self._instruments.keys())
        self.on_tick = on_tick
        self.flush_grace_seconds = flush_grace_seconds

        self.aggregator = CandleAggregator(
            timeframes=timeframes,
            on_candle_close=on_candle_close,
        )

        self._state_lock = threading.RLock()
        self._token_state: dict[str, dict] = {}
        self._last_cum_volume: dict[str, float] = {}
        self._tick_count = 0

        self._connected_event = threading.Event()
        self._stop_event = threading.Event()
        self._flush_thread: threading.Thread | None = None
        self._running = False

    @property
    def tick_count(self) -> int:
        with self._state_lock:
            return self._tick_count

    def _on_socket_open(self) -> None:
        self._connected_event.set()
        logger.info(
            "Shoonya WebSocket connected. Subscribing to %d NSE instrument(s): %s",
            len(self._subscribe_list),
            ", ".join(self._subscribe_list),
        )
        if self._subscribe_list:
            # Always re-subscribe in open callback so reconnects restore the feed.
            self._api.subscribe(self._subscribe_list, feed_type=FeedType.TOUCHLINE)

    def replace_instrument(
        self,
        old_instrument: str,
        new_instrument: str,
        new_meta: dict[str, str],
    ) -> None:
        """Unsubscribe a stale instrument and subscribe its replacement live."""
        with self._state_lock:
            self._instruments.pop(old_instrument, None)
            self._subscribe_list = [k for k in self._subscribe_list if k != old_instrument]
            self._token_state.pop(old_instrument, None)
            self._last_cum_volume.pop(old_instrument, None)
            self._instruments[new_instrument] = dict(new_meta)
            if new_instrument not in self._subscribe_list:
                self._subscribe_list.append(new_instrument)

        self.aggregator.remove_instrument(old_instrument)
        if self._connected_event.is_set():
            try:
                self._api.unsubscribe([old_instrument], feed_type=FeedType.TOUCHLINE)
            except Exception as exc:
                logger.warning("Failed unsubscribing %s: %s", old_instrument, exc)
            try:
                self._api.subscribe([new_instrument], feed_type=FeedType.TOUCHLINE)
            except Exception as exc:
                logger.warning("Failed subscribing replacement %s: %s", new_instrument, exc)

    def _on_socket_close(self) -> None:
        self._connected_event.clear()
        if not self._stop_event.is_set():
            logger.warning("Shoonya WebSocket disconnected; waiting for reconnect...")

    def _on_socket_error(self, error: object) -> None:
        logger.error("Shoonya WebSocket error: %s", error)

    def _handle_message(self, message: dict) -> None:
        """Process incoming Shoonya touchline snapshot ('tk') or delta ('tf') message."""
        if not isinstance(message, dict):
            return

        msg_type = message.get("t")
        if msg_type not in ("tk", "tf"):
            return

        exchange = str(message.get("e", "NSE"))
        token = str(message.get("tk", ""))
        if not token or exchange != "NSE":
            return

        instrument = f"{exchange}|{token}"
        meta = self._instruments.get(instrument, {})
        symbol = meta.get("symbol") or str(message.get("ts") or token)

        with self._state_lock:
            state = self._token_state.setdefault(instrument, {})
            state.update(message)
            self._tick_count += 1
            snapshot = dict(state)

            raw_vol = _safe_float(message.get("v"))
            if msg_type == "tk":
                # Seed cumulative day volume from initial snapshot without polluting the 1m bar.
                if raw_vol is not None:
                    self._last_cum_volume[instrument] = raw_vol
                delta_vol = 0.0
            else:
                if raw_vol is not None:
                    prev_vol = self._last_cum_volume.get(instrument)
                    delta_vol = max(0.0, raw_vol - prev_vol) if prev_vol is not None else 0.0
                    self._last_cum_volume[instrument] = raw_vol
                else:
                    delta_vol = 0.0

        if self.on_tick:
            try:
                self.on_tick(
                    {
                        "type": msg_type,
                        "instrument": instrument,
                        "symbol": symbol,
                        "lp": _safe_float(snapshot.get("lp")),
                        "volume": _safe_float(snapshot.get("v")),
                        "delta_volume": delta_vol,
                        "ft": snapshot.get("ft"),
                    }
                )
            except Exception:
                logger.exception("Error inside on_tick callback for %s", instrument)

        if msg_type == "tk":
            return

        price = _safe_float(message.get("lp")) or _safe_float(snapshot.get("lp"))
        if price is None or price <= 0:
            return

        if "lp" not in message and delta_vol <= 0:
            return

        tick_ts = _parse_feed_time(message.get("ft") or snapshot.get("ft"))
        self.aggregator.update(
            instrument=instrument,
            exchange=exchange,
            token=token,
            symbol=symbol,
            price=price,
            volume_delta=delta_vol,
            timestamp=tick_ts,
        )

    def _flush_loop(self) -> None:
        while not self._stop_event.wait(0.5):
            self.aggregator.flush_completed(
                now=datetime.now(IST),
                grace_seconds=self.flush_grace_seconds,
            )

    def start(self, connect_timeout: float = 15.0) -> bool:
        """Open the Shoonya WebSocket stream and start the candle flush worker."""
        if self._running:
            return self._connected_event.is_set()

        if not self._subscribe_list:
            raise ValueError("Cannot start feed with an empty instruments dictionary.")

        self._stop_event.clear()
        self._connected_event.clear()
        self._running = True

        # Ensure websocket-client uses certifi CA bundle on macOS Python installs
        # where OpenSSL default verify paths are empty.
        ca_bundle = certifi.where()
        os.environ.setdefault("WEBSOCKET_CLIENT_CA_BUNDLE", ca_bundle)
        os.environ.setdefault("SSL_CERT_FILE", ca_bundle)

        self._api.start_websocket(
            subscribe_callback=self._handle_message,
            socket_open_callback=self._on_socket_open,
            socket_close_callback=self._on_socket_close,
            socket_error_callback=self._on_socket_error,
        )

        self._flush_thread = threading.Thread(
            target=self._flush_loop,
            name="shoonya-candle-flush",
            daemon=True,
        )
        self._flush_thread.start()

        connected = self._connected_event.wait(timeout=connect_timeout)
        if not connected:
            logger.warning("Timed out after %.1fs waiting for WebSocket handshake.", connect_timeout)
        return connected

    def stop(self) -> None:
        """Flush remaining candles and cleanly close the WebSocket stream."""
        if not self._running:
            return

        self._running = False
        self._stop_event.set()
        if self._flush_thread and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=2.0)

        try:
            self._api.close_websocket()
        except Exception as exc:
            logger.debug("Ignoring close_websocket error during shutdown: %s", exc)

        # Flush any remaining open candles at shutdown.
        self.aggregator.flush_completed(
            now=datetime.now(IST) + timedelta(minutes=10),
            grace_seconds=0.0,
        )


def _main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Stream live NSE equity ticks via Shoonya OAuth 2.0 WebSocket and print 1m/5m candles."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"],
        help="NSE equity symbols to subscribe to (default: RELIANCE TCS INFY HDFCBANK ICICIBANK).",
    )
    parser.add_argument(
        "--show-ticks",
        action="store_true",
        help="Print every incoming touchline tick in addition to completed candles.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open system browser automatically if OAuth login is needed.",
    )
    args = parser.parse_args()

    config = ShoonyaConfig.from_env()
    auth = ShoonyaAuthManager(config)
    api = auth.authenticate(open_browser=not args.no_browser)

    instruments = resolve_nse_equity_tokens(api, args.symbols)
    if not instruments:
        print("No NSE equity tokens resolved. Exiting.", file=sys.stderr)
        sys.exit(1)

    print("\nSubscribed NSE Equities:")
    for key, meta in instruments.items():
        print(f"  {meta['tsym']:<15} -> {key}")

    def on_candle_close(candle: Candle) -> None:
        ts_str = candle.timestamp.strftime("%H:%M:%S")
        print(
            f"[{candle.timeframe} CANDLE] {ts_str} IST | {candle.symbol:<10} | "
            f"O={candle.open:.2f} H={candle.high:.2f} L={candle.low:.2f} "
            f"C={candle.close:.2f} V={int(candle.volume)} ({candle.tick_count} ticks)",
            flush=True,
        )

    def on_tick(tick: dict) -> None:
        if args.show_ticks:
            print(
                f"[TICK:{tick['type']}] {tick['symbol']:<10} | "
                f"LTP={tick['lp']} dVol={int(tick['delta_volume'])}",
                flush=True,
            )

    feed = ShoonyaWebSocketFeed(
        api=api,
        instruments=instruments,
        timeframes=("1m", "5m"),
        on_candle_close=on_candle_close,
        on_tick=on_tick if args.show_ticks else None,
    )

    stop_requested = threading.Event()

    def _handle_signal(signum, _frame) -> None:
        print(f"\nReceived signal {signum}; shutting down feed...")
        stop_requested.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    connected = feed.start(connect_timeout=15.0)
    if not connected:
        print("WebSocket failed to connect within timeout. Check token & network.", file=sys.stderr)
        feed.stop()
        sys.exit(1)

    print("Live WebSocket stream running. Waiting for 1m/5m NSE candles (Ctrl+C to stop)...\n")
    try:
        while not stop_requested.is_set():
            stop_requested.wait(1.0)
    finally:
        feed.stop()
        print(f"Stopped. Total ticks received: {feed.tick_count}")


if __name__ == "__main__":
    _main()
