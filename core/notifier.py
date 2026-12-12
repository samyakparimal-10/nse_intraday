"""Phase 4: Telegram Bot API Notifier for instant trade cards & EOD scorecard.

Formats and sends read-only NSE equity trade alerts, outcome updates, and
3:30 PM Daily Accuracy Scorecards via Telegram Bot API.
Never logs bot tokens and never contains order-placement logic.
"""

from __future__ import annotations

import html
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv

from config.settings import IST
from core.risk_manager import TradePlan, compute_position_sizing
from core.tracker import (
    STATUS_EXPIRED,
    STATUS_SL_HIT,
    STATUS_TARGET_HIT,
    STATUS_TRAIL_PROFIT,
    DailyReport,
    TrackedSignal,
)

logger = logging.getLogger(__name__)


class TelegramConfigError(RuntimeError):
    """Raised when Telegram credentials are missing."""


@dataclass(frozen=True)
class TelegramConfig:
    """Telegram Bot API credentials."""

    bot_token: str
    chat_id: str

    @classmethod
    def from_env(
        cls,
        env_path: str | Path | None = None,
        require: bool = True,
    ) -> "TelegramConfig | None":
        load_dotenv(dotenv_path=env_path, override=False)
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

        if not token or not chat_id:
            if require:
                missing = [
                    k
                    for k, v in (
                        ("TELEGRAM_BOT_TOKEN", token),
                        ("TELEGRAM_CHAT_ID", chat_id),
                    )
                    if not v
                ]
                raise TelegramConfigError(
                    f"Missing Telegram env var(s): {', '.join(missing)}. Set them in .env."
                )
            return None

        return cls(bot_token=token, chat_id=chat_id)


def _format_inr(amount: float) -> str:
    sign = "+" if amount > 0 else ("-" if amount < 0 else "")
    return f"{sign}₹{abs(amount):,.2f}"


def format_trade_card(
    plan: TradePlan,
    signal_id: int | None = None,
    max_capital: float = 2000.0,
    leverage: float = 5.0,
    risk_per_trade: float = 0.0,
) -> str:
    """Format a TradePlan as a Telegram HTML trade card with margin & constant-risk qty."""
    ts_ist = (
        plan.timestamp.astimezone(IST)
        if plan.timestamp.tzinfo
        else plan.timestamp.replace(tzinfo=IST)
    )
    badge = "🟢" if plan.direction == "BUY" else "🔴"
    id_tag = f" #{signal_id}" if signal_id is not None else ""
    catalyst_safe = html.escape(plan.catalyst or "Pre-market bullish catalyst")
    qty_line = ""
    if max_capital > 0 and plan.entry_price > 0:
        eff_risk = risk_per_trade
        if plan.margin_used > 0 and plan.suggested_qty >= 1:
            qty = int(plan.suggested_qty)
            risk_inr = float(plan.risk_inr)
            margin_used = float(plan.margin_used)
            rejected_reason = ""
        else:
            sizing = compute_position_sizing(
                entry_price=plan.entry_price,
                risk_per_share=plan.risk_per_share,
                max_capital_per_trade=max_capital,
                intraday_leverage=leverage,
                risk_per_trade_inr=eff_risk,
            )
            qty = sizing.qty
            risk_inr = sizing.risk_inr
            margin_used = sizing.margin_used
            rejected_reason = sizing.rejected_reason
        if qty >= 1:
            if eff_risk > 0:
                qty_line = (
                    f"• <b>Intraday Qty ({leverage:g}x on ₹{max_capital:,.0f} | Max Risk ₹{eff_risk:,.0f}):</b> "
                    f"{qty} share(s) (Risk: ~₹{risk_inr:,.2f} | Margin: ~₹{margin_used:,.2f})\n"
                )
            else:
                qty_line = (
                    f"• <b>Intraday Qty ({leverage:g}x on ₹{max_capital:,.0f}):</b> "
                    f"{qty} share(s) (Margin: ~₹{margin_used:,.2f})\n"
                )
        else:
            qty_line = (
                f"• <b>Intraday Qty ({leverage:g}x on ₹{max_capital:,.0f}):</b> "
                f"0 shares ({html.escape(rejected_reason or 'exceeds budget')})\n"
            )

    return (
        f"{badge} <b>NSE INTRADAY SIGNAL{id_tag} (READ-ONLY)</b>\n"
        f"<b>{html.escape(plan.symbol)}</b> | {html.escape(plan.direction)} | "
        f"[{html.escape(plan.setup_type)}] | {ts_ist.strftime('%H:%M IST')}\n\n"
        f"• <b>Entry:</b> ₹{plan.entry_price:,.2f}\n"
        f"• <b>Stop-Loss:</b> ₹{plan.stop_loss:,.2f} (-₹{plan.risk_per_share:,.2f})\n"
        f"• <b>Target (1:{plan.risk_reward_ratio:g} RR):</b> ₹{plan.target_price:,.2f} (+₹{plan.reward_per_share:,.2f})\n"
        f"{qty_line}\n"
        f"<b>Confluence:</b>\n"
        f"• 15m ORB High: ₹{plan.orb_high:,.2f}\n"
        f"• Session VWAP: ₹{plan.vwap:,.2f}\n"
        f"• Volume Spike: {plan.volume_ratio:.2f}x 20-bar avg\n"
        f"• ATR(14): ₹{plan.atr:,.2f} | AI Score: {plan.premarket_score:.2f}\n\n"
        f"<b>Catalyst:</b> {catalyst_safe}\n"
        f"<i>Read-only alert • No live order placed</i>"
    )


def format_trail_alert(signal: TrackedSignal, stage_label: str) -> str:
    """Format a breakeven / trailing stop-loss update notification."""
    return (
        f"🛡️ <b>{html.escape(signal.symbol)} — {html.escape(stage_label)}</b>\n"
        f"Entry: ₹{signal.entry_price:,.2f} | New SL: <b>₹{signal.stop_loss:,.2f}</b> "
        f"| Target: ₹{signal.target_price:,.2f}"
    )


def format_outcome_alert(signal: TrackedSignal) -> str:
    """Format a TARGET_HIT / TRAIL_PROFIT / SL_HIT / EXPIRED transition notification."""
    icons = {
        STATUS_TARGET_HIT: "✅",
        STATUS_TRAIL_PROFIT: "🛡️",
        STATUS_SL_HIT: "🛑",
        STATUS_EXPIRED: "⏰",
    }
    r_val = signal.r_multiple if signal.r_multiple is not None else 0.0
    if signal.status == STATUS_TRAIL_PROFIT or (signal.status == STATUS_SL_HIT and r_val >= 0):
        icon = "🛡️"
        status_label = f"{signal.status} (Trail Protected)"
    else:
        icon = icons.get(signal.status, "ℹ️")
        status_label = signal.status
    sim_pnl = signal.simulated_pnl if signal.simulated_pnl is not None else 0.0
    exit_px = signal.exit_price if signal.exit_price is not None else signal.entry_price

    return (
        f"{icon} <b>{html.escape(signal.symbol)} — {html.escape(status_label)}</b>\n"
        f"Entry: ₹{signal.entry_price:,.2f} → Exit: ₹{exit_px:,.2f}\n"
        f"Result: <b>{r_val:+.2f}R</b> | Net Sim PnL: <b>{_format_inr(sim_pnl)}</b> "
        f"(qty {signal.simulated_qty})"
    )


def format_eod_scorecard(report: DailyReport) -> str:
    """Format the 3:30 PM IST Daily Accuracy Report as a Telegram HTML scorecard."""
    header_icon = "📊" if report.simulated_pnl >= 0 else "📉"
    lines = [
        f"{header_icon} <b>NSE INTRADAY EOD SCORECARD — {html.escape(report.date_ist)}</b>",
        "",
        f"• <b>Total Signals:</b> {report.total_signals}",
        f"• <b>Target Hit:</b> {report.target_hits} | <b>Trail Locked:</b> {report.trail_profits} | <b>SL Hit:</b> {report.sl_hits} | <b>Expired:</b> {report.expired}",
        f"• <b>Win Rate:</b> {report.win_rate_pct:.1f}%",
        f"• <b>Avg R:R:</b> {report.avg_rr:+.2f}R",
        f"• <b>Simulated PnL:</b> <b>{_format_inr(report.simulated_pnl)}</b>",
    ]

    if report.signals:
        lines.append("")
        lines.append("<b>Signal Breakdown:</b>")
        icons = {
            STATUS_TARGET_HIT: "✅",
            STATUS_TRAIL_PROFIT: "🛡️",
            STATUS_SL_HIT: "🛑",
            STATUS_EXPIRED: "⏰",
        }
        for sig in report.signals:
            icon = icons.get(sig.status, "⏳")
            r_str = f"{sig.r_multiple:+.2f}R" if sig.r_multiple is not None else "OPEN"
            pnl_str = _format_inr(sig.simulated_pnl) if sig.simulated_pnl is not None else "₹0.00"
            lines.append(
                f"{icon} <b>{html.escape(sig.symbol)}</b> | {html.escape(sig.status)} | {r_str} | {pnl_str}"
            )
    else:
        lines.append("\n<i>No confluence signals triggered today.</i>")

    return "\n".join(lines)


def format_levels_overview(levels: list[dict], mode: str = "strict") -> str:
    """Format a startup Key-Levels Watchlist Card (BUY & SELL setups) for paper trading."""
    if not levels:
        return "📋 <b>NSE Watchlist Key Levels</b>\n<i>No directional NSE equity levels available yet.</i>"

    lines = [
        f"📋 <b>NSE WATCHLIST KEY LEVELS (mode={html.escape(mode)})</b>",
        "<i>Breakout/Breakdown Entry • 1.5x ATR SL • 1:2 RR Target:</i>",
        "",
    ]
    for item in levels:
        sym = html.escape(str(item["symbol"]))
        direction = str(item.get("direction", "BUY")).upper()
        ltp = float(item["ltp"])
        vwap = float(item["vwap"])
        orb_lvl = float(item.get("orb_trigger", item.get("orb_high", ltp)))
        entry = float(item["entry"])
        sl = float(item["stop_loss"])
        tgt = float(item["target"])

        if direction == "BUY":
            status = "✅&gt;ORB" if ltp > orb_lvl else ("🟡&gt;VWAP" if ltp > vwap else "⏳Wait")
            action_txt = f"Watch BUY &gt; ₹{entry:,.2f}"
            orb_label = f"ORB Hi: ₹{orb_lvl:,.2f}"
        else:
            status = "✅&lt;ORB" if ltp < orb_lvl else ("🟡&lt;VWAP" if ltp < vwap else "⏳Wait")
            action_txt = f"Watch SELL &lt; ₹{entry:,.2f}"
            orb_label = f"ORB Lo: ₹{orb_lvl:,.2f}"

        lines.append(
            f"• <b>{sym}</b> ({direction}) ₹{ltp:,.2f} ({status})\n"
            f"  {orb_label} | VWAP: ₹{vwap:,.2f}\n"
            f"  {action_txt} | SL: ₹{sl:,.2f} | Tgt: ₹{tgt:,.2f}"
        )
    return "\n".join(lines)


class TelegramNotifier:
    """Sends formatted messages, trade cards, and EOD scorecards to Telegram."""

    def __init__(
        self,
        config: TelegramConfig | None = None,
        session: requests.Session | None = None,
        enabled: bool = True,
    ) -> None:
        self.config = config
        self._session = session or requests.Session()
        self.enabled = enabled and (config is not None)

    @classmethod
    def from_env(
        cls,
        env_path: str | Path | None = None,
        session: requests.Session | None = None,
    ) -> "TelegramNotifier":
        cfg = TelegramConfig.from_env(env_path=env_path, require=False)
        if cfg is None:
            logger.warning(
                "Telegram credentials missing (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID); "
                "notifications disabled."
            )
        return cls(config=cfg, session=session, enabled=(cfg is not None))

    def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        """Send a message via Telegram Bot API without exposing bot token in errors."""
        if not self.enabled or self.config is None:
            logger.info("Telegram disabled; skipping message send.")
            return False

        text_to_send = text if len(text) <= 4000 else (text[:3950] + "\n<i>...(truncated)</i>")
        url = f"https://api.telegram.org/bot{self.config.bot_token}/sendMessage"
        payload = {
            "chat_id": self.config.chat_id,
            "text": text_to_send,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        for attempt in range(2):
            try:
                resp = self._session.post(url, json=payload, timeout=15)
                if resp.status_code >= 500 and attempt == 0:
                    continue
                if resp.status_code >= 400:
                    logger.warning("Telegram sendMessage failed with HTTP %d: %s", resp.status_code, resp.text[:200])
                    return False
                data = resp.json()
                if not isinstance(data, dict) or not data.get("ok"):
                    logger.warning("Telegram API returned non-ok response: %s", data.get("description") if isinstance(data, dict) else data)
                    return False
                return True
            except Exception as exc:
                if attempt == 0:
                    continue
                logger.warning("Telegram sendMessage error (%s).", type(exc).__name__)
                return False
        return False

    def send_trade_card(
        self,
        plan: TradePlan,
        signal_id: int | None = None,
        max_capital: float = 2000.0,
        leverage: float = 5.0,
        risk_per_trade: float = 0.0,
    ) -> bool:
        """Format and push an instant trade card to Telegram."""
        return self.send_message(
            format_trade_card(
                plan,
                signal_id=signal_id,
                max_capital=max_capital,
                leverage=leverage,
                risk_per_trade=risk_per_trade,
            )
        )

    def send_trail_alert(self, signal: TrackedSignal, stage_label: str) -> bool:
        """Format and push a breakeven / trailing stop-loss update alert."""
        return self.send_message(format_trail_alert(signal, stage_label))

    def send_outcome_alert(self, signal: TrackedSignal) -> bool:
        """Format and push a signal outcome (TARGET_HIT / SL_HIT / EXPIRED) alert."""
        return self.send_message(format_outcome_alert(signal))

    def send_eod_scorecard(self, report: DailyReport) -> bool:
        """Format and push the 3:30 PM Daily Accuracy Scorecard to Telegram."""
        return self.send_message(format_eod_scorecard(report))

    def send_levels_overview(self, levels: list[dict], mode: str = "strict") -> bool:
        """Format and push the startup Key-Levels card to Telegram."""
        return self.send_message(format_levels_overview(levels, mode=mode))


def _main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Test Phase 4 Telegram Notifier.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Send a test health-check message to the configured Telegram chat.",
    )
    args = parser.parse_args()

    cfg = TelegramConfig.from_env(require=True)
    notifier = TelegramNotifier(config=cfg)
    if args.test:
        ok = notifier.send_message(
            "🤖 <b>NSE Intraday AI Helper</b>: Telegram notifier test succeeded (read-only)."
        )
        print(f"Telegram test sent: {ok}")
    else:
        print("Telegram config loaded successfully. Pass --test to send a test message.")


if __name__ == "__main__":
    _main()
