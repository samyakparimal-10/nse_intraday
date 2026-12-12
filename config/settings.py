"""Centralized configuration for market hours, strategy thresholds, and risk rules."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

IST = ZoneInfo("Asia/Kolkata")

# Market scope: Indian Equities (NSE) ONLY. Read-only analysis; NEVER place orders.
EXCHANGE = "NSE"
MARKET_OPEN_TIME = time(9, 15)
ORB_END_TIME = time(9, 30)       # 15-minute Opening Range: 09:15, 09:20, 09:25 bars
SIGNAL_CUTOFF_TIME = time(15, 15)  # Stop generating new intraday signals at 15:15 IST
MARKET_CLOSE_TIME = time(15, 30)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    """Runtime settings for NSE Intraday AI Helper."""

    # Paths
    watchlist_path: Path = Path("data/watchlist_today.json")
    sources_path: Path = Path("config/sources.json")
    knowledge_base_path: Path = Path("knowledge_base.md")
    signals_db_path: Path = Path("data/signals.db")
    dedup_cache_path: Path = Path("data/alerted_today.json")
    token_cache_path: Path = Path("data/shoonya_token.json")
    daily_historical_dir: Path = Path("data/historical")
    kb_historical_dir: Path = Path("knowledge_base/historical")
    database_url: str = ""
    dashboard_pin: str = ""
    keepalive_url: str = ""

    # Strategy parameters (5-minute candles)
    timeframe: str = "5m"
    strategy_mode: str = "strict"  # "strict" (ORB only) or "balanced" (ORB or VWAP+EMA trend)
    orb_minutes: int = 15
    volume_lookback: int = 20
    volume_spike_multiplier: float = 1.5
    balanced_volume_multiplier: float = 1.2
    atr_period: int = 14
    ema_period: int = 20
    required_premarket_sentiment: str = "BULLISH"

    # Risk & Portfolio Guardrail parameters (1.5x ATR Stop-Loss, 1:2 Risk-Reward)
    atr_sl_multiplier: float = 1.5
    risk_reward_ratio: float = 2.0
    tick_size: float = 0.05
    max_alerts_per_stock_per_day: int = 1
    alert_cooldown_minutes: int = 15
    send_watch_alerts_on_cap: bool = True
    stock_stale_minutes: int = 60
    min_stock_price: float = 0.0
    max_stock_price: float = 0.0
    max_capital_per_trade: float = 2000.0
    intraday_leverage: float = 5.0
    risk_per_trade_inr: float = 0.0
    max_trades_per_day: int = 0
    max_open_trades: int = 0
    daily_max_loss_r: float = 0.0
    max_sector_positions: int = 0
    default_slot_alloc_pct: float = 1.0
    ict_slot_alloc_pct: float = 1.0
    min_order_value_inr: float = 0.0
    enforce_wallet_cash_cap: bool = False
    nifty_regime_filter: bool = False
    liquid_universe_only: bool = False
    pure_smc_only: bool = False
    enable_breakeven_lock: bool = False
    live_cost_pct: float = 0.0
    use_shoonya_charges: bool = False
    use_daily_context: bool = True
    exclude_sectors: tuple[str, ...] = ()

    # Market hours (IST)
    market_open: time = MARKET_OPEN_TIME
    orb_end: time = ORB_END_TIME
    signal_cutoff: time = SIGNAL_CUTOFF_TIME
    market_close: time = MARKET_CLOSE_TIME

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "Settings":
        """Load optional path/parameter overrides from environment."""
        load_dotenv(dotenv_path=env_path, override=False)
        return cls(
            watchlist_path=Path(os.getenv("WATCHLIST_PATH", "data/watchlist_today.json")),
            sources_path=Path(os.getenv("SOURCES_PATH", "config/sources.json")),
            knowledge_base_path=Path(os.getenv("KNOWLEDGE_BASE_PATH", "knowledge_base.md")),
            signals_db_path=Path(os.getenv("SIGNALS_DB_PATH", "data/signals.db")),
            dedup_cache_path=Path(os.getenv("DEDUP_CACHE_PATH", "data/alerted_today.json")),
            token_cache_path=Path(os.getenv("SHOONYA_TOKEN_CACHE", "data/shoonya_token.json")),
            daily_historical_dir=Path(os.getenv("DAILY_HISTORICAL_DIR", "data/historical")),
            kb_historical_dir=Path(os.getenv("KB_HISTORICAL_DIR", "knowledge_base/historical")),
            database_url=os.getenv("DATABASE_URL", "").strip(),
            dashboard_pin=os.getenv("DASHBOARD_PIN", "").strip(),
            keepalive_url=(os.getenv("KEEPALIVE_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip().rstrip("/"),
            min_stock_price=float(os.getenv("MIN_STOCK_PRICE", "100")),
            max_alerts_per_stock_per_day=int(os.getenv("MAX_ALERTS_PER_STOCK_PER_DAY", "5")),
            alert_cooldown_minutes=int(os.getenv("ALERT_COOLDOWN_MINUTES", "15")),
            send_watch_alerts_on_cap=_env_bool("SEND_WATCH_ALERTS_ON_CAP", True),
            stock_stale_minutes=int(os.getenv("STOCK_STALE_MINUTES", "60")),
            max_stock_price=float(os.getenv("MAX_STOCK_PRICE", "5000")),
            max_capital_per_trade=float(os.getenv("MAX_CAPITAL_PER_TRADE", "2000")),
            intraday_leverage=float(os.getenv("INTRADAY_LEVERAGE", "5")),
            risk_per_trade_inr=float(os.getenv("RISK_PER_TRADE_INR", "120")),
            max_trades_per_day=int(os.getenv("MAX_TRADES_PER_DAY", "0")),
            max_open_trades=int(os.getenv("MAX_OPEN_TRADES", "2")),
            daily_max_loss_r=float(os.getenv("DAILY_MAX_LOSS_R", "0")),
            max_sector_positions=int(os.getenv("MAX_SECTOR_POSITIONS", "0")),
            default_slot_alloc_pct=float(os.getenv("DEFAULT_SLOT_ALLOC_PCT", "0.50")),
            ict_slot_alloc_pct=float(os.getenv("ICT_SLOT_ALLOC_PCT", "0.75")),
            min_order_value_inr=float(os.getenv("MIN_ORDER_VALUE_INR", "2000")),
            enforce_wallet_cash_cap=_env_bool("ENFORCE_WALLET_CASH_CAP", True),
            nifty_regime_filter=_env_bool("NIFTY_REGIME_FILTER", True),
            liquid_universe_only=_env_bool("LIQUID_UNIVERSE_ONLY", True),
            pure_smc_only=_env_bool("PURE_SMC_ONLY", True),
            enable_breakeven_lock=_env_bool("ENABLE_BREAKEVEN_LOCK", False),
            live_cost_pct=float(os.getenv("LIVE_COST_PCT", "0.0002")),
            use_shoonya_charges=_env_bool("USE_SHOONYA_CHARGES", True),
            use_daily_context=_env_bool("USE_DAILY_CONTEXT", True),
            exclude_sectors=tuple(
                s.strip().upper()
                for s in os.getenv("EXCLUDE_SECTORS", "METALS_MINING").split(",")
                if s.strip()
            ),
        )
