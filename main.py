"""Phase 5: Daily IST Orchestrator for NSE Intraday AI Helper.

Coordinates the full read-only daily pipeline:
  - 08:45 IST: Pre-Market AI Brain (RSS + YouTube + Gemini/Groq -> watchlist_today.json)
  - 09:10 IST: Shoonya OAuth 2.0 session + NSE token resolution + 5m historical warm-up
  - 09:15–15:15 IST: Live WebSocket 1m/5m candle stream -> Strategy -> Risk -> Tracker -> Telegram
  - 15:15 IST: Expire remaining OPEN signals
  - 15:30 IST: Generate Daily Accuracy Scorecard and push to Telegram

Read-only analysis & signal tracking ONLY. Never places live orders.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time as time_mod
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import IST, Settings
from core.daily_context import sync_daily_history_from_shoonya
from core.db import SignalDatabase, resolve_database_url
from core.exporter import export_all_reports
from core.notifier import TelegramNotifier
from core.premarket_ai import run_premarket_pipeline
from core.risk_manager import RiskManager, round_to_tick
from core.shoonya_auth import ShoonyaAuthManager, ShoonyaConfig, resolve_nifty50_token, resolve_nse_equity_tokens
from core.shoonya_feed import Candle, ShoonyaWebSocketFeed, parse_shoonya_tpseries
from core.silent_tester import start_silent_tester_background
from core.strategy import (
    IntradayStrategy,
    MarketRegime,
    WatchlistItem,
    compute_atr,
    compute_session_vwap,
    evaluate_nifty_regime,
    load_reserve_pool,
    load_watchlist,
    normalize_candles_df,
)
from core.tracker import SignalTracker

logger = logging.getLogger(__name__)

PREMARKET_RUN_TIME = time(8, 45)
MARKET_PREP_TIME = time(9, 10)
EOD_REPORT_TIME = time(15, 30)


def is_trading_day(dt_ist: datetime) -> bool:
    """Return True on Monday–Friday IST."""
    return dt_ist.weekday() < 5


def seed_historical_5m_candles(
    api: Any,
    instruments: dict[str, dict[str, str]],
    lookback_days: int = 14,
    now_ist: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    """Fetch 5-minute historical warm-up candles once at startup for ATR/AvgVol baselines."""
    end_dt = now_ist.astimezone(IST) if (now_ist and now_ist.tzinfo) else datetime.now(IST)
    start_dt = end_dt - timedelta(days=lookback_days)
    start_epoch = int(start_dt.timestamp())
    end_epoch = int(end_dt.timestamp())

    seeded: dict[str, pd.DataFrame] = {}
    for meta in instruments.values():
        symbol = meta["symbol"]
        token = meta["token"]
        try:
            rows = api.get_time_price_series(
                exchange="NSE",
                token=token,
                starttime=start_epoch,
                endtime=end_epoch,
                interval=5,
            )
            df = parse_shoonya_tpseries(rows)
            seeded[symbol] = df
            logger.info("Seeded %d historical 5m candles for %s.", len(df), symbol)
        except Exception as exc:
            logger.warning("Failed to seed historical 5m candles for %s: %s", symbol, exc)
            seeded[symbol] = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    return seeded


class TradingBotOrchestrator:
    """Coordinates Pre-Market AI, WebSocket Feed, Strategy, Risk, Tracker, and Telegram."""

    def __init__(
        self,
        settings: Settings | None = None,
        headless: bool = False,
        notifier: TelegramNotifier | None = None,
        tracker: SignalTracker | None = None,
        risk_manager: RiskManager | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.headless = headless
        self.notifier = notifier or TelegramNotifier.from_env()
        self.tracker = tracker or SignalTracker(settings=self.settings)
        self.risk_manager = risk_manager or RiskManager(settings=self.settings)
        self.strategy = IntradayStrategy(settings=self.settings)

        self._history_lock = threading.RLock()
        self._candles_5m: dict[str, pd.DataFrame] = {}
        self._candles_1m: dict[str, pd.DataFrame] = {}
        self._api: Any = None
        self._active_instruments: dict[str, dict[str, str]] = {}
        self._reserve_pool: list[WatchlistItem] = []
        self._watch_started_at: dict[str, datetime] = {}
        self._retired_symbols: set[str] = set()
        self._feed: ShoonyaWebSocketFeed | None = None
        self._silent_tester_thread: threading.Thread | None = None
        self._daily_halt_notified_date: str = ""
        self._watch_alert_last_ts: dict[str, datetime] = {}
        self._stop_event = threading.Event()

    def start_silent_tester(self, api: Any = None) -> threading.Thread | None:
        """Run core/silent_tester.py silently in a daemon thread without blocking live flow."""
        if self._silent_tester_thread is not None and self._silent_tester_thread.is_alive():
            return self._silent_tester_thread
        self._silent_tester_thread = start_silent_tester_background(
            kb_path=self.settings.knowledge_base_path,
            watchlist_path=self.settings.watchlist_path,
            api=api,
        )
        return self._silent_tester_thread

    def request_stop(self) -> None:
        self._stop_event.set()
        if self._feed is not None:
            self._feed.stop()

    def _watchlist_is_fresh_for_date(self, date_ist: str) -> bool:
        path = self.settings.watchlist_path
        if not path.exists():
            return False
        try:
            import json

            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("date_ist") == date_ist and bool(data.get("watchlist"))
        except Exception:
            return False

    def _send_watchlist_summary(self, watchlist_rows: list[dict[str, Any]], date_str: str) -> None:
        """Send analyzed daily stock recommendations (BUY & SELL watch) to Telegram."""
        if not watchlist_rows:
            return
        import html as html_mod

        bullish_cnt = sum(1 for w in watchlist_rows if str(w.get("sentiment", "")).upper() == "BULLISH")
        bearish_cnt = sum(1 for w in watchlist_rows if str(w.get("sentiment", "")).upper() == "BEARISH")
        lines = [
            f"🌅 <b>ANALYZED NSE STOCK RECOMMENDATIONS ({html_mod.escape(date_str)})</b>",
            f"Total: <b>{len(watchlist_rows)}</b> | 🟢 Bullish (BUY watch): <b>{bullish_cnt}</b> | 🔴 Bearish (SELL watch): <b>{bearish_cnt}</b>",
            "",
        ]
        for idx, item in enumerate(watchlist_rows[:15], start=1):
            sym = html_mod.escape(str(item.get("symbol", "")))
            sent = str(item.get("sentiment", "NEUTRAL")).upper()
            score = float(item.get("score", 0.0))
            icon = "🟢" if sent == "BULLISH" else ("🔴" if sent == "BEARISH" else "⚪")
            bias_action = "BUY watch" if sent == "BULLISH" else ("SELL watch" if sent == "BEARISH" else "NEUTRAL")
            catalyst = html_mod.escape(str(item.get("catalyst", ""))[:120])
            lines.append(
                f"{icon} #{idx:02d} <b>{sym}</b> — {bias_action} (score {score:.2f})\n  <i>{catalyst}</i>"
            )
        self.notifier.send_message("\n".join(lines))

    def run_premarket(
        self,
        force: bool = True,
        now_ist: datetime | None = None,
        exclude_symbols: set[str] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Run Phase 2 Pre-Market AI Brain (fresh news & stocks by default) and send recommendations."""
        current = now_ist.astimezone(IST) if (now_ist and now_ist.tzinfo) else datetime.now(IST)
        today_str = current.strftime("%Y-%m-%d")

        if not force and self._watchlist_is_fresh_for_date(today_str):
            import json

            logger.info("Reusing existing watchlist for %s at %s.", today_str, self.settings.watchlist_path)
            self.strategy.reload_watchlist()
            self._reserve_pool = load_reserve_pool(self.settings.watchlist_path)
            raw_data = json.loads(self.settings.watchlist_path.read_text(encoding="utf-8"))
            self._send_watchlist_summary(raw_data.get("watchlist", []), today_str)
            return {"date_ist": today_str, "reused": True, "watchlist_count": len(self.strategy.watchlist)}

        result = run_premarket_pipeline(
            sources_path=self.settings.sources_path,
            output_path=self.settings.watchlist_path,
            exclude_symbols=exclude_symbols,
            liquid_only=self.settings.liquid_universe_only,
            exclude_sectors=self.settings.exclude_sectors,
        )
        if self.settings.database_url and self.settings.watchlist_path.exists():
            try:
                db = SignalDatabase(
                    db_path=self.settings.signals_db_path,
                    database_url=self.settings.database_url,
                )
                db.init_schema()
                db.save_kv("watchlist_today", self.settings.watchlist_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed persisting watchlist to DATABASE_URL: %s", exc)
        self.strategy.reload_watchlist()
        self._reserve_pool = load_reserve_pool(self.settings.watchlist_path)
        self._send_watchlist_summary(result.get("watchlist", []), today_str)
        return result

    def _append_candle(self, store: dict[str, pd.DataFrame], candle: Candle) -> pd.DataFrame:
        row_df = pd.DataFrame(
            [
                {
                    "open": candle.open,
                    "high": candle.high,
                    "low": candle.low,
                    "close": candle.close,
                    "volume": candle.volume,
                }
            ],
            index=pd.DatetimeIndex([candle.timestamp], name="timestamp"),
        )
        with self._history_lock:
            existing = store.get(candle.symbol)
            if existing is None or existing.empty:
                merged = row_df
            else:
                merged = pd.concat([existing, row_df])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                if len(merged) > 400:
                    merged = merged.iloc[-400:]
            store[candle.symbol] = merged
            return merged.copy()

    def _append_5m_candle(self, candle: Candle) -> pd.DataFrame:
        return self._append_candle(self._candles_5m, candle)

    def _dispatch_signal_evaluation(self, candle: Candle, ev: Any) -> None:
        if not ev.triggered or ev.signal is None:
            logger.info("[%s] %-12s C=%.2f | %s", candle.timeframe, candle.symbol, candle.close, ev.reason)
            return

        plan = self.risk_manager.evaluate_and_register(ev.signal)
        if plan is None:
            reason = getattr(self.risk_manager, "last_block_reason", "")
            date_str = candle.timestamp.astimezone(IST).strftime("%Y-%m-%d")
            if "Daily loss limit reached" in reason and self._daily_halt_notified_date != date_str:
                self._daily_halt_notified_date = date_str
                self.notifier.send_message(f"🛑 <b>PORTFOLIO KILL-SWITCH ACTIVE</b>\n{reason}")
            elif (
                getattr(self.settings, "send_watch_alerts_on_cap", True)
                and any(
                    k in reason
                    for k in ("Max concurrent open trades", "below min allocation", "Sector correlation cap", "Daily max trades")
                )
            ):
                sig = ev.signal
                sig_ts = sig.timestamp.astimezone(IST) if sig.timestamp.tzinfo else sig.timestamp.replace(tzinfo=IST)
                cooldown_sec = max(1, int(getattr(self.settings, "alert_cooldown_minutes", 15))) * 60
                last_sent = self._watch_alert_last_ts.get(sig.symbol)
                if last_sent is None or (sig_ts - last_sent).total_seconds() >= cooldown_sec:
                    try:
                        entry, sl, tgt, *_ = self.risk_manager.calculate_levels(
                            entry_price=sig.entry_price,
                            atr=sig.atr,
                            direction=sig.direction,
                        )
                        if sig.suggested_stop_loss and sig.suggested_target_price:
                            sl = sig.suggested_stop_loss
                            tgt = sig.suggested_target_price
                    except Exception:
                        entry, sl, tgt = sig.entry_price, sig.entry_price, sig.entry_price
                    import html as html_mod

                    badge = "🟢" if sig.direction == "BUY" else "🔴"
                    self._watch_alert_last_ts[sig.symbol] = sig_ts
                    self.notifier.send_message(
                        f"{badge} <b>NSE {html_mod.escape(sig.direction)} SETUP ALERT</b>\n"
                        f"<b>{html_mod.escape(sig.symbol)}</b> | [{html_mod.escape(sig.setup_type)}] | {sig_ts.strftime('%H:%M IST')}\n\n"
                        f"• <b>Entry:</b> ₹{entry:,.2f}\n"
                        f"• <b>Stop-Loss:</b> ₹{sl:,.2f}\n"
                        f"• <b>Target:</b> ₹{tgt:,.2f}\n"
                        f"• <b>Volume:</b> {sig.volume_ratio:.2f}x | <b>VWAP:</b> ₹{sig.vwap:,.2f}\n"
                        f"• <i>{html_mod.escape(sig.catalyst[:160])}</i>\n"
                        f"<i>Note: Paper ledger slot cap active ({html_mod.escape(reason)})</i>"
                    )
            return

        tracked = self.tracker.log_signal(plan)
        if tracked is not None:
            logger.info(
                "NEW SIGNAL #%d: %s Entry=%.2f SL=%.2f Target=%.2f Qty=%d",
                tracked.id,
                plan.symbol,
                plan.entry_price,
                plan.stop_loss,
                plan.target_price,
                tracked.simulated_qty,
            )
            self.notifier.send_trade_card(
                plan,
                signal_id=tracked.id,
                max_capital=self.settings.max_capital_per_trade,
                leverage=self.settings.intraday_leverage,
                risk_per_trade=self.settings.risk_per_trade_inr,
            )

    def _current_nifty_regime(self) -> MarketRegime | None:
        if not self.settings.nifty_regime_filter:
            return None
        with self._history_lock:
            nifty_df = self._candles_5m.get("NIFTY50")
            df_copy = nifty_df.copy() if nifty_df is not None else None
        return evaluate_nifty_regime(df_copy, market_open=self.settings.market_open)

    def handle_closed_candle(self, candle: Candle) -> None:
        """Process a completed 1m or 5m candle from the WebSocket feed across timeframes."""
        if candle.symbol == "NIFTY50":
            if candle.timeframe == "5m":
                self._append_5m_candle(candle)
            return

        # Monitor OPEN signals on every completed 1m candle for fast SL/Target tracking.
        if candle.timeframe == "1m":
            transitions = self.tracker.on_candle(
                symbol=candle.symbol,
                high=candle.high,
                low=candle.low,
                close=candle.close,
                timestamp=candle.timestamp,
            )
            for trail_sig, stage_label in self.tracker.drain_trail_updates():
                self.notifier.send_trail_alert(trail_sig, stage_label)
            for sig in transitions:
                self.notifier.send_outcome_alert(sig)
            if self.strategy.has_verified_1m_strategies():
                df_1m = self._append_candle(self._candles_1m, candle)
                ev_1m = self.strategy.evaluate_1m_symbol(
                    candle.symbol,
                    df_1m,
                    market_regime=self._current_nifty_regime(),
                )
                if ev_1m is not None:
                    self._dispatch_signal_evaluation(candle, ev_1m)
            return

        if candle.timeframe != "5m":
            return

        # Also check tracker on 5m close in case a 1m transition wasn't processed yet.
        transitions = self.tracker.on_candle(
            symbol=candle.symbol,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            timestamp=candle.timestamp,
        )
        for trail_sig, stage_label in self.tracker.drain_trail_updates():
            self.notifier.send_trail_alert(trail_sig, stage_label)
        for sig in transitions:
            self.notifier.send_outcome_alert(sig)

        df_5m = self._append_5m_candle(candle)
        ev = self.strategy.evaluate_symbol(
            candle.symbol,
            df_5m,
            market_regime=self._current_nifty_regime(),
        )
        self._dispatch_signal_evaluation(candle, ev)

    def _filter_instruments_by_price(
        self,
        instruments: dict[str, dict[str, str]],
        seeded: dict[str, pd.DataFrame],
    ) -> tuple[dict[str, dict[str, str]], dict[str, pd.DataFrame]]:
        """Filter instruments & seeded 5m data by configured min/max stock price."""
        min_px = self.settings.min_stock_price
        max_px = self.settings.max_stock_price
        if min_px <= 0 and max_px <= 0:
            return instruments, seeded

        kept_inst: dict[str, dict[str, str]] = {}
        kept_seeded: dict[str, pd.DataFrame] = {}
        for key, meta in instruments.items():
            sym = meta["symbol"]
            df = seeded.get(sym)
            if df is None or df.empty:
                continue
            ltp = float(df.iloc[-1]["close"])
            if (min_px > 0 and ltp < min_px) or (max_px > 0 and ltp > max_px):
                logger.info(
                    "Filtered out %s (LTP ₹%.2f outside ₹%.0f–₹%.0f).",
                    sym,
                    ltp,
                    min_px,
                    max_px,
                )
                continue
            kept_inst[key] = meta
            kept_seeded[sym] = df
            logger.info("Price filter matched %s (LTP ₹%.2f).", sym, ltp)

        return kept_inst, kept_seeded

    def start_market_feed(self, connect_timeout: float = 15.0) -> bool:
        """Authenticate Shoonya OAuth, warm up 5m bars, filter by price, and open WebSocket feed."""
        logger.info(
            "Bot Config: mode=%s pure_smc=%s | price=₹%.0f–₹%.0f | risk=₹%.0f | cap_day=%s open=%s sector=%s daily_loss_R=%s | slots=ict:%.0f%%/def:%.0f%% min_ord=₹%.0f cash_cap=%s | nifty_regime=%s liquid_only=%s excl_sectors=%s be_lock=%s shoonya_fees=%s",
            self.settings.strategy_mode,
            self.settings.pure_smc_only,
            self.settings.min_stock_price,
            self.settings.max_stock_price,
            self.settings.risk_per_trade_inr,
            self.settings.max_trades_per_day or "OFF",
            self.settings.max_open_trades or "OFF",
            self.settings.max_sector_positions or "OFF",
            self.settings.daily_max_loss_r or "OFF",
            self.settings.ict_slot_alloc_pct * 100.0,
            self.settings.default_slot_alloc_pct * 100.0,
            self.settings.min_order_value_inr,
            self.settings.enforce_wallet_cash_cap,
            self.settings.nifty_regime_filter,
            self.settings.liquid_universe_only,
            ",".join(self.settings.exclude_sectors) or "NONE",
            self.settings.enable_breakeven_lock,
            self.settings.use_shoonya_charges,
        )
        watchlist = self.strategy.reload_watchlist()
        if not watchlist:
            logger.warning("Watchlist is empty; cannot subscribe to NSE symbols.")
            return False

        auth_mgr = ShoonyaAuthManager(ShoonyaConfig.from_env())
        api = auth_mgr.authenticate(open_browser=not self.headless)
        self._api = api
        self._reserve_pool = load_reserve_pool(self.settings.watchlist_path)
        self.start_silent_tester(api=api)

        instruments = resolve_nse_equity_tokens(api, watchlist.keys())
        if not instruments:
            logger.error("No NSE equity tokens resolved from watchlist.")
            return False

        seeded = seed_historical_5m_candles(api, instruments)
        filtered_out = set(watchlist.keys())
        instruments, seeded = self._filter_instruments_by_price(instruments, seeded)
        filtered_out -= {meta["symbol"] for meta in instruments.values()}
        self._retired_symbols.update(filtered_out)

        # If price filtering removed watchlist names, backfill from research reserve_pool.
        if len(instruments) < len(watchlist) and self._reserve_pool:
            needed = len(watchlist) - len(instruments)
            for _ in range(needed):
                picked = self._pick_replacement_candidate(api=api, active_symbols={m["symbol"] for m in instruments.values()})
                if picked is None:
                    break
                new_key, new_meta, new_df, cand_item = picked
                instruments[new_key] = new_meta
                seeded[cand_item.symbol] = new_df
                self.strategy._watchlist[cand_item.symbol] = cand_item

        if not instruments:
            msg = (
                f"⚠️ No watchlist NSE equities matched your price filter "
                f"(₹{self.settings.min_stock_price:,.0f}–₹{self.settings.max_stock_price:,.0f}) today."
            )
            logger.warning(msg)
            self.notifier.send_message(msg)
            return False

        if self.settings.use_daily_context:
            try:
                sync_daily_history_from_shoonya(
                    api,
                    instruments,
                    cache_dir=self.settings.daily_historical_dir,
                    kb_dir=self.settings.kb_historical_dir,
                    kb_path=self.settings.knowledge_base_path,
                )
                self.strategy.refresh_daily_context()
            except Exception as exc:
                logger.warning("Failed syncing Shoonya daily history: %s", exc)

        start_ts = datetime.now(IST)
        ws_instruments = dict(instruments)
        if self.settings.nifty_regime_filter:
            try:
                nifty_meta = resolve_nifty50_token(api)
                if nifty_meta is not None:
                    nifty_key = f"NSE|{nifty_meta['token']}"
                    nifty_seeded = seed_historical_5m_candles(api, {nifty_key: nifty_meta})
                    seeded["NIFTY50"] = nifty_seeded.get("NIFTY50", pd.DataFrame())
                    ws_instruments[nifty_key] = nifty_meta
                    logger.info("Subscribed NIFTY 50 (%s) for live market regime filter.", nifty_key)
            except Exception as exc:
                logger.warning("Failed initializing NIFTY 50 regime feed: %s", exc)

        with self._history_lock:
            self._candles_5m = seeded
            self._active_instruments = dict(instruments)
            self._watch_started_at = {meta["symbol"]: start_ts for meta in instruments.values()}

        self._feed = ShoonyaWebSocketFeed(
            api=api,
            instruments=ws_instruments,
            timeframes=("1m", "5m"),
            on_candle_close=self.handle_closed_candle,
        )
        connected = self._feed.start(connect_timeout=connect_timeout)
        if connected:
            levels = self.build_startup_levels()
            if levels:
                self.notifier.send_levels_overview(levels, mode=self.settings.strategy_mode)
        return connected

    def _pick_replacement_candidate(
        self,
        api: Any,
        active_symbols: set[str],
    ) -> tuple[str, dict[str, str], pd.DataFrame, WatchlistItem] | None:
        """Pull next eligible directional stock from reserve_pool matching price & token filters."""
        remaining: list[WatchlistItem] = []
        chosen: tuple[str, dict[str, str], pd.DataFrame, WatchlistItem] | None = None

        for idx, cand in enumerate(self._reserve_pool):
            if cand.sentiment not in ("BULLISH", "BEARISH"):
                continue
            if cand.symbol in active_symbols or cand.symbol in self._retired_symbols:
                continue

            resolved = resolve_nse_equity_tokens(api, [cand.symbol])
            if not resolved:
                self._retired_symbols.add(cand.symbol)
                continue

            seeded = seed_historical_5m_candles(api, resolved)
            kept_inst, kept_seeded = self._filter_instruments_by_price(resolved, seeded)
            if not kept_inst:
                self._retired_symbols.add(cand.symbol)
                continue

            new_key, new_meta = next(iter(kept_inst.items()))
            new_df = kept_seeded[cand.symbol]
            chosen = (new_key, new_meta, new_df, cand)
            remaining = self._reserve_pool[idx + 1 :]
            break

        if chosen is not None:
            self._reserve_pool = remaining
        else:
            self._reserve_pool = [
                c
                for c in self._reserve_pool
                if c.symbol not in self._retired_symbols and c.symbol not in active_symbols
            ]
        return chosen

    def rotate_stale_stocks(self, now_ist: datetime | None = None) -> list[tuple[str, str]]:
        """Replace stocks with zero signals after `stock_stale_minutes` (60m) with reserve research."""
        if self.settings.stock_stale_minutes <= 0 or self._api is None or self._feed is None:
            return []

        current = now_ist.astimezone(IST) if (now_ist and now_ist.tzinfo) else datetime.now(IST)
        if current.time() < self.settings.orb_end or current.time() >= self.settings.signal_cutoff:
            return []

        today_str = current.strftime("%Y-%m-%d")
        signal_floor = current.replace(
            hour=self.settings.orb_end.hour,
            minute=self.settings.orb_end.minute,
            second=0,
            microsecond=0,
        )
        signaled_today = self.risk_manager.alerted_symbols(today_str) | {
            s.symbol for s in self.tracker.get_signals_for_date(today_str)
        }
        stale_seconds = self.settings.stock_stale_minutes * 60
        swaps: list[tuple[str, str]] = []

        with self._history_lock:
            active_items = list(self._active_instruments.items())

        for old_key, old_meta in active_items:
            old_sym = old_meta["symbol"]
            if old_sym in signaled_today:
                continue

            started = self._watch_started_at.get(old_sym, current)
            eff_start = max(started, signal_floor)
            if (current - eff_start).total_seconds() < stale_seconds:
                continue

            with self._history_lock:
                active_syms = {m["symbol"] for m in self._active_instruments.values()}

            picked = self._pick_replacement_candidate(api=self._api, active_symbols=active_syms)
            if picked is None:
                logger.info("No eligible reserve stock left to replace stale %s.", old_sym)
                break

            new_key, new_meta, new_df, cand_item = picked
            with self._history_lock:
                self._candles_5m.pop(old_sym, None)
                self._candles_5m[cand_item.symbol] = new_df
                self._active_instruments.pop(old_key, None)
                self._active_instruments[new_key] = new_meta
                self._retired_symbols.add(old_sym)
                self._watch_started_at.pop(old_sym, None)
                self._watch_started_at[cand_item.symbol] = current

            self.strategy.swap_watchlist_symbol(old_sym, cand_item)
            self._feed.replace_instrument(old_key, new_key, new_meta)
            swaps.append((old_sym, cand_item.symbol))

            ltp = float(new_df.iloc[-1]["close"]) if not new_df.empty else 0.0
            side_icon = "🟢 BUY watch" if cand_item.sentiment == "BULLISH" else "🔴 SELL watch"
            logger.info(
                "Rotated stale stock (%dm no signal): %s -> %s (LTP ₹%.2f, %s)",
                self.settings.stock_stale_minutes,
                old_sym,
                cand_item.symbol,
                ltp,
                cand_item.sentiment,
            )
            import html as html_mod

            self.notifier.send_message(
                f"🔄 <b>AUTO STOCK ROTATION ({self.settings.stock_stale_minutes}m no signal)</b>\n"
                f"• Replaced: <b>{html_mod.escape(old_sym)}</b> → <b>{html_mod.escape(cand_item.symbol)}</b> "
                f"({side_icon}, ₹{ltp:,.2f})\n"
                f"• <i>{html_mod.escape(cand_item.catalyst[:120])}</i>"
            )

        return swaps

    def build_startup_levels(self, max_items: int = 15) -> list[dict]:
        """Compute current price, 15m ORB level, VWAP, and ready-to-watch BUY/SELL levels."""
        levels: list[dict] = []
        with self._history_lock:
            items = list(self._candles_5m.items())

        for sym, raw_df in items:
            bias = self.strategy.watchlist.get(sym)
            if not bias or bias.sentiment not in ("BULLISH", "BEARISH"):
                continue
            df = normalize_candles_df(raw_df)
            if df.empty or len(df) < 15:
                continue

            latest_ts = df.index[-1].to_pydatetime()
            sess_df = df[
                (df.index.date == latest_ts.date())
                & (df.index.time >= self.settings.market_open)
            ]
            orb_df = sess_df[sess_df.index.time < self.settings.orb_end]
            if sess_df.empty or orb_df.empty:
                continue

            ltp = float(df.iloc[-1]["close"])
            orb_hi = float(orb_df["high"].max())
            orb_lo = float(orb_df["low"].min())
            vwap_val = float(compute_session_vwap(sess_df).iloc[-1])
            atr_val = float(compute_atr(df, period=self.settings.atr_period).iloc[-1])
            if pd.isna(vwap_val) or pd.isna(atr_val) or atr_val <= 0:
                continue

            direction = "BUY" if bias.sentiment == "BULLISH" else "SELL"
            if direction == "BUY":
                orb_trigger = orb_hi
                watch_entry = round_to_tick(max(ltp, orb_hi) + self.settings.tick_size, self.settings.tick_size)
                ready = ltp > orb_hi
            else:
                orb_trigger = orb_lo
                watch_entry = round_to_tick(min(ltp, orb_lo) - self.settings.tick_size, self.settings.tick_size)
                ready = ltp < orb_lo

            try:
                entry, sl, tgt, *_ = self.risk_manager.calculate_levels(watch_entry, atr_val, direction)
            except Exception:
                continue

            levels.append(
                {
                    "symbol": sym,
                    "direction": direction,
                    "score": bias.score,
                    "ltp": ltp,
                    "orb_high": orb_hi,
                    "orb_low": orb_lo,
                    "orb_trigger": orb_trigger,
                    "vwap": vwap_val,
                    "entry": entry,
                    "stop_loss": sl,
                    "target": tgt,
                    "_ready": ready,
                }
            )

        levels.sort(key=lambda x: (x["_ready"], x["score"]), reverse=True)
        return levels[:max_items]

    def stop_market_feed_and_expire(self, now_ist: datetime | None = None) -> None:
        """Close WebSocket feed and mark remaining OPEN signals as EXPIRED at 15:15 IST."""
        if self._feed is not None:
            self._feed.stop()
            self._feed = None

        current = now_ist.astimezone(IST) if (now_ist and now_ist.tzinfo) else datetime.now(IST)
        date_str = current.strftime("%Y-%m-%d")
        expired = self.tracker.expire_open_signals(date_ist=date_str, now=current)
        for sig in expired:
            self.notifier.send_outcome_alert(sig)

    def send_eod_report(self, date_ist: str | None = None) -> None:
        """Generate and push the 15:30 IST EOD Accuracy Scorecard and export CSV reports."""
        report = self.tracker.generate_daily_report(date_ist=date_ist)
        logger.info(
            "EOD Report (%s): signals=%d win_rate=%.1f%% avg_rr=%.2fR pnl=%.2f",
            report.date_ist,
            report.total_signals,
            report.win_rate_pct,
            report.avg_rr,
            report.simulated_pnl,
        )
        try:
            export_all_reports(
                db_path=self.settings.signals_db_path,
                database_url=self.settings.database_url,
            )
        except Exception as exc:
            logger.warning("Failed to export EOD CSV reports: %s", exc)
        self.notifier.send_eod_scorecard(report)

    def build_market_pulse(self) -> str | None:
        """Build a compact Telegram status snapshot of watchlist stocks from latest 5m bars."""
        with self._history_lock:
            items = list(self._candles_5m.items())
        if not items:
            return None

        lines = [
            f"📡 <b>NSE Market Pulse ({datetime.now(IST).strftime('%H:%M IST')})</b>",
            f"Tracking {len(items)} stocks | Active OPEN signals: {len(self.tracker.get_open_signals(datetime.now(IST).strftime('%Y-%m-%d')))}",
            "",
        ]
        for sym, df in sorted(items):
            if df.empty:
                continue
            bias = self.strategy.watchlist.get(sym)
            if not bias or bias.sentiment not in ("BULLISH", "BEARISH"):
                continue
            latest_close = float(df.iloc[-1]["close"])
            ev = self.strategy.evaluate_symbol(sym, df)
            side = "BUY" if bias.sentiment == "BULLISH" else "SELL"
            flags = (
                f"ORB:{'✅' if ev.orb_breakout else '❌'} "
                f"VWAP:{'✅' if ev.above_vwap else '❌'} "
                f"Vol:{'✅' if ev.volume_confirmed else '❌'}"
            )
            lines.append(f"• <b>{sym}</b> ({side}) ₹{latest_close:,.2f} — {flags}")

        return "\n".join(lines)

    def run_once_now(
        self,
        force_premarket: bool = True,
        pulse_minutes: int = 0,
        exclude_previous: bool = False,
    ) -> None:
        """Run immediate local session: Fresh Pre-Market -> WebSocket until 15:15/Ctrl+C -> EOD Report."""
        self.start_silent_tester()
        now_ist = datetime.now(IST)
        prev_symbols = set(load_watchlist(self.settings.watchlist_path).keys()) if exclude_previous else None
        self.run_premarket(force=force_premarket, now_ist=now_ist, exclude_symbols=prev_symbols)

        if now_ist.time() >= self.settings.signal_cutoff:
            logger.info("Current IST time (%s) is past 15:15 signal cutoff; skipping WebSocket.", now_ist.strftime("%H:%M"))
            self.stop_market_feed_and_expire(now_ist=now_ist)
            self.send_eod_report(now_ist.strftime("%Y-%m-%d"))
            return

        if not self.start_market_feed():
            logger.error("Failed to start Shoonya market feed.")
            return

        logger.info("Live session active until 15:15 IST (Ctrl+C to pause/stop).")
        last_pulse = datetime.now(IST)
        last_rotation_check = datetime.now(IST)
        while not self._stop_event.is_set():
            current = datetime.now(IST)
            if current.time() >= self.settings.signal_cutoff:
                break
            if (current - last_rotation_check).total_seconds() >= 60:
                self.rotate_stale_stocks(now_ist=current)
                last_rotation_check = current
            if pulse_minutes > 0 and (current - last_pulse).total_seconds() >= pulse_minutes * 60:
                pulse_msg = self.build_market_pulse()
                if pulse_msg:
                    self.notifier.send_message(pulse_msg)
                last_pulse = current
            self._stop_event.wait(1.0)

        end_ist = datetime.now(IST)
        if end_ist.time() >= self.settings.signal_cutoff:
            self.stop_market_feed_and_expire(now_ist=end_ist)
            self.send_eod_report(end_ist.strftime("%Y-%m-%d"))
        else:
            if self._feed is not None:
                self._feed.stop()
                self._feed = None
            logger.info(
                "Paused before 15:15 IST; any OPEN signals remain active in %s.",
                self.settings.signals_db_path,
            )

    def run_daemon(self) -> None:
        """Continuous daily IST scheduler for local Mac or Azure Ubuntu systemd."""
        logger.info("NSE Intraday AI daemon started (IST timezone).")
        self.start_silent_tester()
        done_flags: dict[str, set[str]] = {}
        last_rotation_check = datetime.now(IST)

        while not self._stop_event.is_set():
            now_ist = datetime.now(IST)
            today_str = now_ist.strftime("%Y-%m-%d")
            day_done = done_flags.setdefault(today_str, set())

            if not is_trading_day(now_ist):
                self._stop_event.wait(60.0)
                continue

            cur_time = now_ist.time()

            if PREMARKET_RUN_TIME <= cur_time < self.settings.signal_cutoff and "premarket" not in day_done:
                try:
                    self.run_premarket(force=True, now_ist=now_ist)
                    day_done.add("premarket")
                except Exception:
                    logger.exception("Pre-market pipeline failed; retrying next cycle.")

            if MARKET_PREP_TIME <= cur_time < self.settings.signal_cutoff and "feed_started" not in day_done:
                try:
                    if self.start_market_feed():
                        day_done.add("feed_started")
                except Exception:
                    logger.exception("Failed to start Shoonya WebSocket feed.")

            if "feed_started" in day_done and (now_ist - last_rotation_check).total_seconds() >= 60:
                try:
                    self.rotate_stale_stocks(now_ist=now_ist)
                except Exception:
                    logger.exception("Stock rotation check failed cleanly.")
                last_rotation_check = now_ist

            if cur_time >= self.settings.signal_cutoff and "expired" not in day_done:
                self.stop_market_feed_and_expire(now_ist=now_ist)
                day_done.add("expired")

            if cur_time >= EOD_REPORT_TIME and "eod_report" not in day_done:
                self.send_eod_report(today_str)
                day_done.add("eod_report")

            self._stop_event.wait(5.0)


def run_local_simulation(send_telegram: bool = False) -> dict[str, Any]:
    """Run an offline end-to-end Phase 3+4+5 simulation on your Mac (safe on weekends)."""
    sim_dir = Path("data/sim")
    sim_dir.mkdir(parents=True, exist_ok=True)
    sim_settings = Settings(
        watchlist_path=Path("data/watchlist_today.json"),
        signals_db_path=sim_dir / "sim_signals.db",
        dedup_cache_path=sim_dir / "sim_alerted.json",
    )
    if sim_settings.signals_db_path.exists():
        sim_settings.signals_db_path.unlink()
    if sim_settings.dedup_cache_path.exists():
        sim_settings.dedup_cache_path.unlink()

    wl = load_watchlist(sim_settings.watchlist_path)
    bullish_symbols = [sym for sym, item in wl.items() if item.sentiment == "BULLISH"]
    sim_symbol = bullish_symbols[0] if bullish_symbols else "RELIANCE"
    sim_item = wl.get(sim_symbol) or WatchlistItem(
        symbol=sim_symbol,
        sentiment="BULLISH",
        score=0.92,
        confidence=0.88,
        catalyst="Simulated bullish pre-market catalyst for local end-to-end verification.",
    )

    notifier = TelegramNotifier.from_env() if send_telegram else TelegramNotifier(enabled=False)
    tracker = SignalTracker(db_path=sim_settings.signals_db_path, settings=sim_settings)
    risk_mgr = RiskManager(
        settings=sim_settings,
        dedup_cache_path=sim_settings.dedup_cache_path,
        signals_db_path=sim_settings.signals_db_path,
    )
    bot = TradingBotOrchestrator(
        settings=sim_settings,
        headless=True,
        notifier=notifier,
        tracker=tracker,
        risk_manager=risk_mgr,
    )
    bot.strategy = IntradayStrategy(settings=sim_settings, watchlist={sim_symbol: sim_item})

    # Seed 18 prior-day 5m warmup bars + today's 3 ORB bars
    rows = []
    prev_start = datetime(2026, 12, 4, 14, 0, tzinfo=IST)
    for i in range(18):
        rows.append(
            {
                "timestamp": prev_start + timedelta(minutes=5 * i),
                "open": 2490.0,
                "high": 2498.0,
                "low": 2486.0,
                "close": 2492.0,
                "volume": 10000.0,
            }
        )
    today_open = datetime(2026, 12, 5, 9, 15, tzinfo=IST)
    for i in range(3):
        rows.append(
            {
                "timestamp": today_open + timedelta(minutes=5 * i),
                "open": 2500.0,
                "high": 2515.0 if i == 1 else 2510.0,
                "low": 2495.0,
                "close": 2505.0,
                "volume": 10000.0,
            }
        )
    bot._candles_5m[sim_symbol] = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))

    # Emit 5m ORB + VWAP + Volume spike breakout candle at 09:30 IST
    breakout = Candle(
        instrument="NSE|SIM",
        exchange="NSE",
        token="SIM",
        symbol=sim_symbol,
        timeframe="5m",
        timestamp=datetime(2026, 12, 5, 9, 30, tzinfo=IST),
        open=2512.0,
        high=2532.0,
        low=2510.0,
        close=2530.0,
        volume=25000.0,
        tick_count=50,
    )
    bot.handle_closed_candle(breakout)

    # Emit subsequent 1m candle hitting the 1:2 RR target
    open_sigs = tracker.get_open_signals("2026-12-05")
    if open_sigs:
        target_px = open_sigs[0].target_price
        follow_up = Candle(
            instrument="NSE|SIM",
            exchange="NSE",
            token="SIM",
            symbol=sim_symbol,
            timeframe="1m",
            timestamp=datetime(2026, 12, 5, 9, 40, tzinfo=IST),
            open=2530.0,
            high=target_px + 2.0,
            low=2528.0,
            close=target_px + 1.0,
            volume=5000.0,
            tick_count=20,
        )
        bot.handle_closed_candle(follow_up)

    bot.send_eod_report("2026-12-05")
    report = tracker.generate_daily_report("2026-12-05")
    print(
        f"\nLocal Simulation Complete ({sim_symbol}): "
        f"Signals={report.total_signals}, TargetHits={report.target_hits}, "
        f"WinRate={report.win_rate_pct:.1f}%, AvgRR={report.avg_rr:+.2f}R, "
        f"SimPnL=₹{report.simulated_pnl:,.2f}"
    )
    return {
        "symbol": sim_symbol,
        "total_signals": report.total_signals,
        "target_hits": report.target_hits,
        "win_rate_pct": report.win_rate_pct,
        "avg_rr": report.avg_rr,
        "simulated_pnl": report.simulated_pnl,
    }


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="NSE Intraday AI Helper Orchestrator.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--run-now",
        action="store_true",
        help="Run Pre-Market + live Shoonya WebSocket immediately until 15:15 IST (or Ctrl+C).",
    )
    mode.add_argument(
        "--simulate",
        action="store_true",
        help="Run offline end-to-end simulation locally (great for testing on weekends).",
    )
    parser.add_argument(
        "--send-telegram",
        action="store_true",
        help="Send live Telegram messages during --simulate (uses .env credentials).",
    )
    parser.add_argument(
        "--use-cached-watchlist",
        action="store_true",
        help="Reuse existing data/watchlist_today.json instead of running fresh RSS/YouTube research.",
    )
    parser.add_argument(
        "--exclude-previous",
        action="store_true",
        help="Exclude stocks from the previous watchlist_today.json so startup picks a fresh set.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable opening system browser during OAuth (for Azure/Linux VM).",
    )
    parser.add_argument(
        "--pulse-minutes",
        type=int,
        default=0,
        help="Optional interval in minutes to send a live Telegram market pulse snapshot (e.g. 30 or 60).",
    )
    parser.add_argument(
        "--mode",
        choices=("strict", "balanced"),
        default="strict",
        help="Strategy mode: strict (ORB+VWAP+1.5x Vol) or balanced (adds VWAP+EMA20 trend continuation).",
    )
    parser.add_argument(
        "--min-price",
        type=float,
        default=None,
        help="Minimum stock share price in INR (default: MIN_STOCK_PRICE from .env or 0; 0 disables).",
    )
    parser.add_argument(
        "--max-price",
        type=float,
        default=None,
        help="Maximum stock share price in INR (default: MAX_STOCK_PRICE from .env or 2000; 0 disables).",
    )
    args = parser.parse_args()

    if args.simulate:
        run_local_simulation(send_telegram=args.send_telegram)
        return

    from dataclasses import replace

    base_settings = Settings.from_env()
    settings = replace(
        base_settings,
        strategy_mode=args.mode,
        min_stock_price=args.min_price if args.min_price is not None else base_settings.min_stock_price,
        max_stock_price=args.max_price if args.max_price is not None else base_settings.max_stock_price,
    )
    bot = TradingBotOrchestrator(settings=settings, headless=args.headless)

    def _on_signal(signum, _frame) -> None:
        logger.info("Received signal %d; shutting down cleanly...", signum)
        bot.request_stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    if args.run_now:
        bot.run_once_now(
            force_premarket=not args.use_cached_watchlist,
            pulse_minutes=max(0, args.pulse_minutes),
            exclude_previous=args.exclude_previous,
        )
    else:
        bot.run_daemon()


if __name__ == "__main__":
    _main()
