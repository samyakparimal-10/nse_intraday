"""Tests for pro-desk risk sizing, portfolio guardrails, liquid universe, NIFTY regime, breakeven lock, and walk-forward gates."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from config.settings import IST, Settings
from core.backtester import SimulatedTrade
from core.notifier import format_outcome_alert, format_trade_card
from core.premarket_ai import StockMention, rank_watchlist
from core.risk_manager import RiskManager, compute_position_sizing
from core.shoonya_auth import resolve_nifty50_token
from core.shoonya_feed import Candle
from core.silent_tester import (
    DEFAULT_KB_MD_PATH,
    backtest_kb_strategy,
    evaluate_walk_forward_and_stress,
    load_kb_strategies,
)
from core.strategy import (
    IntradayStrategy,
    StrategySignal,
    WatchlistItem,
    evaluate_nifty_regime,
)
from core.tracker import (
    STATUS_SL_HIT,
    STATUS_TARGET_HIT,
    STATUS_TRAIL_PROFIT,
    SignalTracker,
    compute_shoonya_charge_breakdown,
    compute_shoonya_intraday_charges,
)
from core.universe import get_symbol_sector, is_liquid_nse_symbol
from main import TradingBotOrchestrator


def _make_signal(
    symbol: str,
    direction: str = "BUY",
    entry: float = 1000.0,
    atr: float = 10.0,
    minute_offset: int = 0,
    setup_type: str = "ORB_BREAKOUT",
    sl: float | None = None,
    tgt: float | None = None,
) -> StrategySignal:
    ts = datetime(2026, 12, 9, 9, 35, tzinfo=IST) + timedelta(minutes=minute_offset)
    return StrategySignal(
        symbol=symbol,
        direction=direction,
        timestamp=ts,
        entry_price=entry,
        orb_high=entry - 2.0,
        orb_low=entry - 10.0,
        vwap=entry - 3.0,
        volume=30000.0,
        avg_volume_20=10000.0,
        volume_ratio=3.0,
        atr=atr,
        ema_20=entry - 4.0,
        premarket_sentiment="BULLISH" if direction == "BUY" else "BEARISH",
        premarket_score=0.90,
        catalyst="Strong institutional flow",
        setup_type=setup_type,
        suggested_stop_loss=sl,
        suggested_target_price=tgt,
    )


def test_constant_risk_sizing_capped_by_margin_and_card_format() -> None:
    # Wide SL (risk=50/share) on ₹500 stock: risk budget ₹150 allows 3 shares, margin allows 20 -> picks 3
    s_wide = compute_position_sizing(500.0, 50.0, max_capital_per_trade=2000.0, intraday_leverage=5.0, risk_per_trade_inr=150.0)
    assert s_wide.qty == 3
    assert s_wide.risk_inr == 150.0
    assert s_wide.margin_used == 300.0

    # Tight SL (risk=5/share) on ₹2000 stock: risk budget allows 30 shares, margin ₹10k allows 5 -> capped at 5
    s_tight = compute_position_sizing(2000.0, 5.0, max_capital_per_trade=2000.0, intraday_leverage=5.0, risk_per_trade_inr=150.0)
    assert s_tight.qty == 5
    assert s_tight.margin_used == 2000.0
    assert s_tight.risk_inr == 25.0

    # Too expensive stock (> buying power ₹10,000) rejected cleanly
    s_too_px = compute_position_sizing(12000.0, 50.0, max_capital_per_trade=2000.0, intraday_leverage=5.0, risk_per_trade_inr=150.0)
    assert s_too_px.qty == 0
    assert "buying power" in s_too_px.rejected_reason

    # 1-share risk > 1.5x budget (₹250 > ₹225) rejected cleanly
    s_too_risky = compute_position_sizing(3000.0, 250.0, max_capital_per_trade=2000.0, intraday_leverage=5.0, risk_per_trade_inr=150.0)
    assert s_too_risky.qty == 0
    assert "exceeds 1.5x risk budget" in s_too_risky.rejected_reason


def test_portfolio_guardrails_kill_switch_open_cap_and_sector_cap(tmp_path: Path) -> None:
    db_path = tmp_path / "signals.db"
    dedup_path = tmp_path / "dedup.json"
    settings = Settings(
        signals_db_path=db_path,
        dedup_cache_path=dedup_path,
        risk_per_trade_inr=150.0,
        max_trades_per_day=4,
        max_open_trades=2,
        daily_max_loss_r=2.0,
        max_sector_positions=1,
    )
    rm = RiskManager(settings=settings, dedup_cache_path=dedup_path, signals_db_path=db_path)
    tracker = SignalTracker(db_path=db_path, settings=settings)

    # 1. Open HDFCBANK BUY (BANKING_FINANCE)
    p1 = rm.evaluate_and_register(_make_signal("HDFCBANK", entry=1600.0, sl=1590.0, tgt=1620.0))
    assert p1 is not None
    assert p1.sector == "BANKING_FINANCE"
    assert tracker.log_signal(p1) is not None

    # 2. Second BANKING_FINANCE BUY (ICICIBANK) blocked by max_sector_positions=1
    p_sec_blocked = rm.evaluate_and_register(_make_signal("ICICIBANK", entry=1200.0, sl=1190.0, tgt=1220.0, minute_offset=5))
    assert p_sec_blocked is None
    assert "Sector correlation cap" in rm.last_block_reason
    # ICICIBANK was NOT added to dedup since it was blocked by portfolio cap
    assert rm.is_duplicate("ICICIBANK", "2026-12-09") is False

    # 3. Different sector (INFY - IT) opens cleanly -> now 2 open trades
    p2 = rm.evaluate_and_register(_make_signal("INFY", entry=1800.0, sl=1790.0, tgt=1820.0, minute_offset=10))
    assert p2 is not None
    assert tracker.log_signal(p2) is not None

    # 4. Third concurrent position (RELIANCE) blocked by max_open_trades=2
    p_open_blocked = rm.evaluate_and_register(_make_signal("RELIANCE", entry=1400.0, sl=1390.0, tgt=1420.0, minute_offset=15))
    assert p_open_blocked is None
    assert "Max concurrent open trades" in rm.last_block_reason

    # 5. Stop out both HDFCBANK and INFY (-1R each => -2.0R total) -> Daily kill-switch halts RELIANCE!
    ts_close = datetime(2026, 12, 9, 10, 0, tzinfo=IST)
    tracker.on_candle("HDFCBANK", high=1602.0, low=1588.0, close=1589.0, timestamp=ts_close)
    tracker.on_candle("INFY", high=1802.0, low=1788.0, close=1789.0, timestamp=ts_close)

    p_killed = rm.evaluate_and_register(_make_signal("RELIANCE", entry=1400.0, sl=1390.0, tgt=1420.0, minute_offset=35))
    assert p_killed is None
    assert "Daily loss limit reached" in rm.last_block_reason


def test_liquid_universe_filter_and_nifty_regime_gate(tmp_path: Path) -> None:
    assert is_liquid_nse_symbol("RELIANCE") is True
    assert is_liquid_nse_symbol("DATAPATTNS") is True
    assert is_liquid_nse_symbol("PCJEWELLER") is False
    assert get_symbol_sector("TCS") == "IT"

    mentions = [
        StockMention("PCJEWELLER", "BULLISH", 0.99, "Penny hype", ["ET"]),
        StockMention("TIPSFILMS", "BULLISH", 0.98, "Small cap", ["ET"]),
        StockMention("INFY", "BULLISH", 0.88, "Large deal win", ["ET"]),
        StockMention("BEL", "BULLISH", 0.85, "Defence order", ["ET"]),
    ]
    filtered = rank_watchlist(mentions, top_n=10, liquid_only=True)
    assert [x.symbol for x in filtered] == ["INFY", "BEL"]

    # Mock Shoonya NIFTY 50 token resolution
    fake_api = MagicMock()
    fake_api.searchscrip.return_value = {
        "values": [{"exch": "NSE", "token": "26000", "tsym": "Nifty 50"}]
    }
    n_meta = resolve_nifty50_token(fake_api)
    assert n_meta is not None and n_meta["token"] == "26000" and n_meta["symbol"] == "NIFTY50"

    # Build bearish NIFTY 50 5m session (>0.12% below session TWAP/VWAP & < EMA20)
    t0 = datetime(2026, 12, 9, 9, 15, tzinfo=IST)
    nifty_rows = []
    for i in range(25):
        px = 24600.0 - i * 8.0
        nifty_rows.append(
            {
                "timestamp": t0 + timedelta(minutes=5 * i),
                "open": px + 5.0,
                "high": px + 8.0,
                "low": px - 5.0,
                "close": px,
                "volume": 0.0,  # verify index 0-volume TWAP fallback
            }
        )
    regime_bear = evaluate_nifty_regime(pd.DataFrame(nifty_rows).set_index("timestamp"))
    assert regime_bear is not None
    assert regime_bear.bias == "BEARISH"

    # Bullish ORB breakout on RELIANCE gets blocked under BEARISH NIFTY regime
    empty_kb = tmp_path / "empty.md"
    empty_kb.write_text("", encoding="utf-8")
    strat = IntradayStrategy(
        settings=Settings(knowledge_base_path=empty_kb, max_stock_price=5000.0, nifty_regime_filter=True),
        watchlist={"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.9, 0.9, "News")},
    )
    stock_rows = []
    for i in range(20):
        stock_rows.append({"timestamp": datetime(2026, 12, 8, 13, 30, tzinfo=IST) + timedelta(minutes=5 * i), "open": 1390.0, "high": 1395.0, "low": 1388.0, "close": 1392.0, "volume": 10000.0})
    for i in range(3):
        stock_rows.append({"timestamp": t0 + timedelta(minutes=5 * i), "open": 1400.0, "high": 1408.0, "low": 1398.0, "close": 1404.0, "volume": 10000.0})
    stock_rows.append({"timestamp": datetime(2026, 12, 9, 9, 30, tzinfo=IST), "open": 1406.0, "high": 1420.0, "low": 1405.0, "close": 1418.0, "volume": 30000.0})
    df_rel = pd.DataFrame(stock_rows).set_index("timestamp")

    ev_blocked = strat.evaluate_symbol("RELIANCE", df_rel, market_regime=regime_bear)
    assert ev_blocked.triggered is False
    assert "NIFTY BEARISH" in ev_blocked.reason

    # Without bearish regime, same candle triggers ORB_BREAKOUT
    ev_open = strat.evaluate_symbol("RELIANCE", df_rel, market_regime=None)
    assert ev_open.triggered is True
    assert ev_open.signal is not None and ev_open.signal.setup_type == "ORB_BREAKOUT"


def test_net_cost_pnl_breakeven_lock_and_trail_execution(tmp_path: Path) -> None:
    settings = Settings(
        watchlist_path=tmp_path / "wl.json",
        signals_db_path=tmp_path / "signals.db",
        dedup_cache_path=tmp_path / "dedup.json",
        max_capital_per_trade=2000.0,
        intraday_leverage=5.0,
        risk_per_trade_inr=150.0,
        enable_breakeven_lock=True,
        live_cost_pct=0.0007,
    )
    notifier = MagicMock()
    bot = TradingBotOrchestrator(settings=settings, headless=True, notifier=notifier)

    rm = bot.risk_manager
    plan = rm.evaluate_and_register(_make_signal("INFY", entry=1000.0, sl=990.0, tgt=1020.0))
    assert plan is not None
    # Constant risk: ₹150 / ₹10 = 15 shares, but ₹10,000 buying power / ₹1000 = 10 shares -> 10 shares
    assert plan.suggested_qty == 10
    card = format_trade_card(plan, max_capital=2000.0, leverage=5.0, risk_per_trade=150.0)
    assert "Max Risk ₹150" in card

    sig = bot.tracker.log_signal(plan)
    assert sig is not None

    # Price hits +1.1R (1011.0) -> still below +1.30R, so NO premature breakeven choke yet!
    ts0 = plan.timestamp + timedelta(minutes=1)
    bot.handle_closed_candle(Candle("NSE|1", "NSE", "1", "INFY", "1m", ts0, 1002.0, 1011.5, 1001.0, 1010.0, 500.0, 5))
    notifier.send_trail_alert.assert_not_called()

    # Price hits +1.35R (1013.5) -> triggers Breakeven Lock (~1000.70) & sends Telegram trail alert
    ts1 = plan.timestamp + timedelta(minutes=2)
    bot.handle_closed_candle(Candle("NSE|1", "NSE", "1", "INFY", "1m", ts1, 1010.0, 1013.5, 1009.0, 1012.5, 500.0, 5))
    notifier.send_trail_alert.assert_called_once()
    trail_sig_1, label_1 = notifier.send_trail_alert.call_args.args
    assert "Breakeven Lock" in label_1
    assert trail_sig_1.stop_loss >= 1000.0

    # Price reaches +1.70R (1017.0) -> trails SL to +0.75R (1007.50)
    ts2 = plan.timestamp + timedelta(minutes=3)
    bot.handle_closed_candle(Candle("NSE|1", "NSE", "1", "INFY", "1m", ts2, 1012.5, 1017.0, 1012.0, 1016.0, 500.0, 5))
    assert notifier.send_trail_alert.call_count == 2
    trail_sig_2, label_2 = notifier.send_trail_alert.call_args.args
    assert "+0.75R Trail Lock" in label_2
    assert trail_sig_2.stop_loss == 1007.5

    # Price pulls back to 1007.0 -> exits as TRAIL_PROFIT (not SL_HIT) net of 0.07% costs
    ts3 = plan.timestamp + timedelta(minutes=4)
    bot.handle_closed_candle(Candle("NSE|1", "NSE", "1", "INFY", "1m", ts3, 1015.0, 1015.0, 1007.0, 1008.0, 500.0, 5))
    closed = bot.tracker.get_signals_for_date("2026-12-09")[0]
    assert closed.status == STATUS_TRAIL_PROFIT
    assert closed.exit_price == 1007.5
    assert closed.pnl_per_share == 6.80  # 7.50 gross - 0.70 cost (1003.75 * 0.0007)
    assert closed.simulated_pnl == 68.0
    assert "Trail Protected" in format_outcome_alert(closed)
    report = bot.tracker.generate_daily_report("2026-12-09")
    assert report.trail_profits == 1
    assert report.sl_hits == 0
    assert report.win_rate_pct == 100.0

    # Verify ORB_BREAKOUT also enforces >= 0.55% minimum SL floor on narrow ATR bars
    empty_kb = tmp_path / "empty_orb.md"
    empty_kb.write_text("", encoding="utf-8")
    orb_rows = []
    t_orb = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    for b in range(25):
        ts_b = t_orb + timedelta(minutes=5 * b)
        c = 1000.0 + (0.05 * b if b < 24 else 2.5)
        orb_rows.append({
            "timestamp": ts_b,
            "open": c - 0.1,
            "high": c + 0.1,
            "low": c - 0.2,
            "close": c,
            "volume": 30000.0 if b == 24 else 10000.0,
        })
    strat_orb = IntradayStrategy(
        settings=Settings(knowledge_base_path=empty_kb, strategy_mode="strict", max_stock_price=5000.0),
        watchlist={"TCS": WatchlistItem("TCS", "BULLISH", 0.9, 0.9, "News")},
    )
    ev_orb = strat_orb.evaluate_symbol("TCS", pd.DataFrame(orb_rows).set_index("timestamp"))
    assert ev_orb.triggered is True and ev_orb.signal is not None
    assert ev_orb.signal.setup_type == "ORB_BREAKOUT"
    assert ev_orb.signal.suggested_stop_loss is not None
    assert (ev_orb.signal.entry_price - ev_orb.signal.suggested_stop_loss) / ev_orb.signal.entry_price >= 0.0054


def test_walk_forward_and_2x_slippage_stress_gate() -> None:
    trades: list[SimulatedTrade] = []
    # First 70% strong (+2% wins), final 30% OOS failing (-1% losses)
    for i in range(21):
        trades.append(
            SimulatedTrade("INFY", "BUY", f"2026-11-{i+1:02d}", "09:35", "10:00", 1000.0, 990.0, 1020.0, 1020.0, "TARGET_HIT", 20.0, 0.8, 19.2, 1.92, 2.0)
        )
    for i in range(9):
        trades.append(
            SimulatedTrade("INFY", "BUY", f"2026-12-{i+1:02d}", "09:35", "10:00", 1000.0, 990.0, 1020.0, 990.0, "SL_HIT", -10.0, 0.8, -10.8, -1.08, -1.0)
        )

    is_pf, oos_pf, oos_wr, stress_pf = evaluate_walk_forward_and_stress(trades)
    assert is_pf == 99.99
    assert oos_pf == 0.0
    assert oos_wr == 0.0
    assert stress_pf > 1.0

    # Fragile micro-scalp passes 1x cost (+0.10 gross - 0.08 cost = +0.02), fails 2x stress (-0.06)
    thin_trades = [
        SimulatedTrade("TCS", "BUY", f"2026-12-{i+1:02d}", "09:35", "10:00", 100.0, 99.0, 102.0, 100.1, "EXPIRED_EOD", 0.10, 0.08, 0.02, 0.02, 0.02)
        for i in range(15)
    ]
    _, _, _, thin_stress_pf = evaluate_walk_forward_and_stress(thin_trades)
    assert thin_stress_pf == 0.0

    # Existing verified KB parses cleanly with pure SMC/ICT Liquidity only (Strategies 12, 13, 14)
    if DEFAULT_KB_MD_PATH.exists():
        kb = load_kb_strategies(DEFAULT_KB_MD_PATH, status_filter="VERIFIED")
        rule_kinds = {s.rule_kind for s in kb}
        assert rule_kinds == {
            "smc_liquidity_sweep",
            "ict_external_liquidity",
            "smc_eqhl_ob_fvg",
        }
        res_empty = backtest_kb_strategy(kb[0], {}, require_walk_forward=True, require_stress_pass=True)
        assert res_empty.new_status == "NEEDS_TUNING"


def test_pure_smc_only_blocks_orb_vwap_and_triggers_strategy_14(tmp_path: Path) -> None:
    # 1. pure_smc_only=True rejects classic ORB_BREAKOUT & VWAP_TREND even in balanced mode
    empty_kb = tmp_path / "empty.md"
    empty_kb.write_text("", encoding="utf-8")
    t0 = datetime(2026, 12, 9, 9, 15, tzinfo=IST)
    orb_rows = []
    for i in range(20):
        orb_rows.append({"timestamp": datetime(2026, 12, 8, 13, 30, tzinfo=IST) + timedelta(minutes=5 * i), "open": 1000.0, "high": 1005.0, "low": 998.0, "close": 1002.0, "volume": 10000.0})
    for i in range(3):
        orb_rows.append({"timestamp": t0 + timedelta(minutes=5 * i), "open": 1004.0, "high": 1010.0, "low": 1002.0, "close": 1006.0, "volume": 10000.0})
    orb_rows.append({"timestamp": datetime(2026, 12, 9, 9, 30, tzinfo=IST), "open": 1007.0, "high": 1020.0, "low": 1006.0, "close": 1018.0, "volume": 30000.0})

    strat_pure = IntradayStrategy(
        settings=Settings(knowledge_base_path=empty_kb, strategy_mode="balanced", pure_smc_only=True, max_stock_price=5000.0),
        watchlist={"INFY": WatchlistItem("INFY", "BULLISH", 0.9, 0.9, "News")},
    )
    ev_orb_blocked = strat_pure.evaluate_symbol("INFY", pd.DataFrame(orb_rows).set_index("timestamp"))
    assert ev_orb_blocked.triggered is False
    assert "No SMC / Liquidity / Price Action" in ev_orb_blocked.reason

    # 2. Strategy 14 (EQH/EQL Liquidity Sweep + OB/FVG & 1H HTF Rejection) parses and triggers BUY cleanly
    s14_kb = tmp_path / "kb_s14.md"
    s14_kb.write_text(
        """## Strategy 14: SMC Equal High/Low (EQH/EQL) Liquidity Sweep + OB/FVG & 1H HTF Rejection
- **Source:** SMC Guide
- **Status:** `VERIFIED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1H (HTF) / 5m (Execution)
- **Indicators & Parameters:**
  - `RVOL_TOD >= 1.2`, `Session VWAP`, `Order Block` / `FVG`
- **Entry Rules (Long):** Sweep EQL -> strong bullish close > VWAP & RVOL >= 1.2
- **Entry Rules (Short):** Sweep EQH -> strong bearish close < VWAP & RVOL >= 1.2
- **Stop-Loss:** Sweep extreme +/- 0.1 * ATR(14)
- **Target / Exit:** `1:2` Risk-to-Reward
- **Time / Regime Filters:** `9:45 AM – 2:30 PM IST`
""",
        encoding="utf-8",
    )

    # Build 12 uptrending prior days (so 1H EMA10 is BULLISH and RVOL_TOD baseline is low ~5k) + today EQL sweep -> OB rejection
    rows: list[dict] = []
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    d = 0
    gen = 0
    px = 980.0
    while gen < 12:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        gen += 1
        for b in range(25):
            rows.append({
                "timestamp": day + timedelta(minutes=5 * b),
                "open": px,
                "high": px + 2.0,
                "low": px - 1.0,
                "close": px + 1.0,
                "volume": 4000.0,
            })
            px += 0.2

    # Today's session: uptrend above VWAP with Equal Lows at 1050.0, bearish OB sweeping 1048.5 (< EQL 1050.0) closing 1050.3, then strong bullish rejection breaking high[t-1]
    cur_day = day + timedelta(days=1 if day.weekday() < 4 else 3)
    today_bars = [
        (0, 1051.0, 1054.0, 1050.0, 1053.0, 6000.0),   # Low = 1050.0 (pivot 1)
        (1, 1053.0, 1056.0, 1051.5, 1054.5, 6000.0),
        (2, 1054.5, 1057.0, 1052.0, 1055.0, 6000.0),
        (3, 1055.0, 1056.0, 1050.0, 1051.5, 6000.0),   # Low = 1050.0 (EQL pivot 2!)
        (4, 1051.5, 1055.0, 1051.0, 1054.0, 6000.0),
        (5, 1054.0, 1056.0, 1052.0, 1054.5, 6000.0),
        (6, 1054.5, 1055.5, 1051.0, 1052.0, 6000.0),
        (7, 1052.0, 1054.0, 1051.0, 1053.0, 6000.0),
        (8, 1053.0, 1055.0, 1052.0, 1054.0, 6000.0),
        (9, 1054.0, 1055.0, 1051.5, 1052.5, 6000.0),
        (10, 1052.5, 1053.5, 1048.5, 1050.5, 9000.0),  # Bearish OB sweeping EQL 1050.0 & closing back inside >= 1050.0!
        (11, 1050.8, 1059.0, 1050.5, 1058.5, 15000.0), # Strong bullish rejection > VWAP & > high[t-1] (creates Bullish OB + slices prev bearish high!)
    ]
    for b, o, h, l, c, v in today_bars:
        rows.append({
            "timestamp": cur_day + timedelta(minutes=5 * b),
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
        })

    df_s14 = pd.DataFrame(rows).set_index("timestamp")
    strat_s14 = IntradayStrategy(
        settings=Settings(knowledge_base_path=s14_kb, strategy_mode="balanced", pure_smc_only=True, max_stock_price=5000.0),
        watchlist={"INFY": WatchlistItem("INFY", "NEUTRAL", 0.85, 0.85, "Pure SMC watch")},
    )
    ev_s14 = strat_s14.evaluate_symbol("INFY", df_s14)
    assert ev_s14.triggered is True
    assert ev_s14.signal is not None
    assert ev_s14.signal.direction == "BUY"
    assert ev_s14.signal.setup_type.startswith("KB_STRATEGY_14")
    assert "EQL" in ev_s14.signal.catalyst


def test_shoonya_exact_charges_exclude_metals_and_env_defaults(tmp_path: Path, monkeypatch) -> None:
    # 1. Exact Shoonya MIS fee breakdown on ₹10,000 order value each side:
    #    Brokerage = min(3.0, 5.0) * 2 = 6.00; STT = 2.50; NSE+IPFT = 0.61; SEBI = 0.02; Stamp = 0.30; GST = 18%(6.63)=1.19 -> 10.63
    bd = compute_shoonya_charge_breakdown(1000.0, 1000.0, 10, "BUY")
    assert bd["brokerage"] == 6.00
    assert bd["stt"] == 2.50
    assert bd["stamp"] == 0.30
    assert bd["total"] == compute_shoonya_intraday_charges(1000.0, 1000.0, 10, "BUY")
    assert 10.5 <= bd["total"] <= 10.8

    # High notional ₹50,000 order value hits ₹5/order brokerage cap (₹10 total before taxes)
    bd_cap = compute_shoonya_charge_breakdown(2500.0, 2500.0, 20, "BUY")
    assert bd_cap["brokerage"] == 10.0

    # 2. SignalTracker deducts Shoonya fees + slippage cleanly on TARGET_HIT
    db_path = tmp_path / "shoonya_fees.db"
    st = Settings(
        signals_db_path=db_path,
        dedup_cache_path=tmp_path / "d.json",
        use_shoonya_charges=True,
        live_cost_pct=0.0002,
        enable_breakeven_lock=False,
    )
    rm = RiskManager(settings=st, dedup_cache_path=tmp_path / "d.json", signals_db_path=db_path)
    tracker = SignalTracker(db_path=db_path, settings=st)
    plan = rm.evaluate_and_register(_make_signal("INFY", entry=1000.0, sl=990.0, tgt=1020.0))
    assert plan is not None
    tracker.log_signal(plan)
    closed = tracker.on_candle("INFY", high=1021.0, low=999.0, close=1020.0, timestamp=plan.timestamp + timedelta(minutes=5))[0]
    assert closed.status == STATUS_TARGET_HIT
    # Gross = +200.00 (10 * 20), minus ~10.72 Shoonya charges - ~2.02 slippage -> ~₹187 net
    assert 185.0 <= float(closed.simulated_pnl or 0.0) <= 190.0

    # 3. Exclude METALS_MINING in premarket & strategy evaluation
    mentions = [
        StockMention("TATASTEEL", "BULLISH", 0.95, "Metals", ["ET"]),
        StockMention("COALINDIA", "BULLISH", 0.90, "Mining", ["ET"]),
        StockMention("INFY", "BULLISH", 0.85, "IT", ["ET"]),
    ]
    kept = rank_watchlist(mentions, top_n=10, liquid_only=True, exclude_sectors=("METALS_MINING",))
    assert [k.symbol for k in kept] == ["INFY"]

    strat_excl = IntradayStrategy(
        settings=Settings(exclude_sectors=("METALS_MINING",), pure_smc_only=True),
        watchlist={"TATASTEEL": WatchlistItem("TATASTEEL", "BULLISH", 0.9, 0.9, "Metals")},
    )
    ev_m = strat_excl.evaluate_symbol("TATASTEEL", pd.DataFrame([{"timestamp": datetime(2026, 12, 9, 9, 30, tzinfo=IST), "open": 150, "high": 152, "low": 149, "close": 151, "volume": 1000}] * 25).set_index("timestamp"))
    assert ev_m.triggered is False
    assert "excluded sector" in ev_m.reason.lower()

    # 4. System defaults from empty env match Decisions 1-3 + Shoonya fees + Option J allocation
    for var in (
        "ENABLE_BREAKEVEN_LOCK",
        "USE_SHOONYA_CHARGES",
        "EXCLUDE_SECTORS",
        "LIVE_COST_PCT",
        "RISK_PER_TRADE_INR",
        "MAX_OPEN_TRADES",
        "DEFAULT_SLOT_ALLOC_PCT",
        "ICT_SLOT_ALLOC_PCT",
        "MIN_ORDER_VALUE_INR",
        "ENFORCE_WALLET_CASH_CAP",
    ):
        monkeypatch.delenv(var, raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    env_s = Settings.from_env(env_path=empty_env)
    assert env_s.enable_breakeven_lock is False
    assert env_s.use_shoonya_charges is True
    assert env_s.exclude_sectors == ("METALS_MINING",)
    assert env_s.live_cost_pct == 0.0002
    assert env_s.risk_per_trade_inr == 120.0
    assert env_s.max_open_trades == 2
    assert env_s.default_slot_alloc_pct == 0.50
    assert env_s.ict_slot_alloc_pct == 0.75
    assert env_s.min_order_value_inr == 2000.0
    assert env_s.enforce_wallet_cash_cap is True


def test_option_j_priority_tiered_two_slot_allocation_and_free_cash(tmp_path: Path) -> None:
    db_path = tmp_path / "opt_j.db"
    dedup_path = tmp_path / "opt_j_dedup.json"
    settings = Settings(
        signals_db_path=db_path,
        dedup_cache_path=dedup_path,
        max_capital_per_trade=2000.0,
        intraday_leverage=5.0,
        risk_per_trade_inr=120.0,
        max_open_trades=2,
        default_slot_alloc_pct=0.50,
        ict_slot_alloc_pct=0.75,
        min_order_value_inr=2000.0,
        enforce_wallet_cash_cap=True,
    )
    rm = RiskManager(settings=settings, dedup_cache_path=dedup_path, signals_db_path=db_path)
    tracker = SignalTracker(db_path=db_path, settings=settings)

    # 1. ICT signal gets 75% of ₹2,000 = ₹1,500 margin (₹7,500 MIS) -> 7 shares @ ₹1,000
    p_ict = rm.evaluate_and_register(
        _make_signal("INFY", entry=1000.0, sl=990.0, tgt=1020.0, setup_type="KB_STRATEGY_13_ICT_EXTERNAL_L")
    )
    assert p_ict is not None
    assert p_ict.suggested_qty == 7
    assert p_ict.margin_used == 1400.0
    sig1 = tracker.log_signal(p_ict)
    assert sig1 is not None and sig1.simulated_qty == 7
    card1 = format_trade_card(p_ict, signal_id=sig1.id, max_capital=2000.0, leverage=5.0, risk_per_trade=120.0)
    assert "7 share(s)" in card1 and "Margin: ~₹1,400.00" in card1

    # 2. Second concurrent OB/FVG signal only has remaining ₹600 free margin (₹3,000 MIS) -> 3 shares @ ₹1,000
    p_ob = rm.evaluate_and_register(
        _make_signal("TCS", entry=1000.0, sl=990.0, tgt=1020.0, minute_offset=5, setup_type="KB_STRATEGY_14_SMC_EQHL_OB_F")
    )
    assert p_ob is not None
    assert p_ob.suggested_qty == 3
    assert p_ob.margin_used == 600.0
    sig2 = tracker.log_signal(p_ob)
    assert sig2 is not None and sig2.simulated_qty == 3

    # 3. Third concurrent signal blocked by MAX_OPEN_TRADES=2
    p_third = rm.evaluate_and_register(
        _make_signal("BEL", entry=400.0, sl=396.0, tgt=408.0, minute_offset=10, setup_type="KB_STRATEGY_14_SMC_EQHL_OB_F")
    )
    assert p_third is None
    assert "Max concurrent open trades" in rm.last_block_reason

    # 4. Separate wallet check: OB/FVG first signal alone is capped at 50% (₹1,000 = ₹5,000 MIS -> 5 shares)
    db2 = tmp_path / "opt_j2.db"
    s2 = Settings(
        signals_db_path=db2,
        dedup_cache_path=tmp_path / "d2.json",
        max_capital_per_trade=2000.0,
        intraday_leverage=5.0,
        risk_per_trade_inr=120.0,
        max_open_trades=2,
        default_slot_alloc_pct=0.50,
        ict_slot_alloc_pct=0.75,
        min_order_value_inr=2000.0,
        enforce_wallet_cash_cap=True,
    )
    rm2 = RiskManager(settings=s2, dedup_cache_path=tmp_path / "d2.json", signals_db_path=db2)
    tracker2 = SignalTracker(db_path=db2, settings=s2)
    p_ob_first = rm2.evaluate_and_register(
        _make_signal("WIPRO", entry=500.0, sl=495.0, tgt=510.0, setup_type="KB_STRATEGY_14_SMC_EQHL_OB_F")
    )
    assert p_ob_first is not None
    assert p_ob_first.suggested_qty == 10  # ₹5,000 MIS / ₹500
    assert p_ob_first.margin_used == 1000.0
    assert tracker2.log_signal(p_ob_first) is not None

    # 5. Micro order < MIN_ORDER_VALUE_INR=2000 rejected cleanly
    s3 = Settings(
        signals_db_path=db2,
        dedup_cache_path=tmp_path / "d3.json",
        max_capital_per_trade=2000.0,
        intraday_leverage=5.0,
        risk_per_trade_inr=120.0,
        max_open_trades=3,
        default_slot_alloc_pct=0.15,  # ₹300 margin = ₹1,500 MIS < ₹2,000 min_order_value_inr
        min_order_value_inr=2000.0,
    )
    rm3 = RiskManager(settings=s3, dedup_cache_path=tmp_path / "d3.json", signals_db_path=db2)
    p_micro = rm3.evaluate_and_register(
        _make_signal("HCLTECH", entry=1400.0, sl=1390.0, tgt=1420.0, setup_type="KB_STRATEGY_14_SMC_EQHL_OB_F")
    )
    assert p_micro is None
    assert "below min allocation" in rm3.last_block_reason
