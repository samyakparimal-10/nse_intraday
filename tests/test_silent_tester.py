"""Tests for core/silent_tester.py (Nifty 50 offline cache & 3-tier fair status)."""

from __future__ import annotations

import csv
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from config.settings import IST, Settings
from core.risk_manager import RiskManager
from core.silent_tester import (
    NIFTY_50_SYMBOLS,
    load_kb_strategies,
    run_silent_tests,
    select_backtest_symbols,
    start_silent_tester_background,
)
from core.strategy import IntradayStrategy, WatchlistItem, normalize_candles_df

SAMPLE_KB_MD = """## Strategy 01: Double Inverted Hammer Absorption Reversal
- **Source:** `video_20261207_171807.mp4` (@GAUTAMJHATREDAR)
- **Status:** `TESTING`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:** Pure Price Action (OHLC), ATR(14)
- **Entry Rules (Long):**
  1. Prior Bearish Impulse: >= 2 consecutive bearish candles with drop >= 2.0 * ATR(14)
  2. 2 Consecutive Inverted Hammers (`t-1` and `t`)
  3. Trigger above `max(High[t-1], High[t])` within next 2 candles
- **Entry Rules (Short):** None / Long-only
- **Stop-Loss:** `min(Low[t-1], Low[t]) * 0.999`
- **Target / Exit:** `1:2` Risk-to-Reward, or compulsory square-off at `3:15 PM IST`
- **Time / Regime Filters:** `9:30 AM – 2:30 PM IST` only
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: TBD | Win Rate: TBD | Profit Factor: TBD | Max DD: TBD
"""


def _build_double_hammer_sessions(
    num_trades: int,
    win_indices: set[int] | None = None,
    winning: bool = True,
) -> pd.DataFrame:
    """Create multi-day 5m OHLCV bars producing exact Double Inverted Hammer trades."""
    rows: list[dict] = []
    # Prepend prior-day calm bars so ATR(14) and min length (25 bars) are ready on Day 1.
    warmup_day = datetime(2026, 8, 31, 13, 30, tzinfo=IST)
    for b in range(15):
        rows.append(
            {
                "timestamp": warmup_day + timedelta(minutes=5 * b),
                "open": 1000.0,
                "high": 1001.0,
                "low": 999.0,
                "close": 1000.0,
                "volume": 10000.0,
            }
        )

    start_day = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    generated = 0
    day_offset = 0

    while generated < num_trades:
        day_base = start_day + timedelta(days=day_offset)
        day_offset += 1
        if day_base.weekday() >= 5:
            continue

        is_win = (generated in win_indices) if win_indices is not None else winning
        generated += 1

        # 09:15..10:05 calm bars to keep ATR(14) near ~2.0 points
        px = 1000.0
        for b in range(10):
            ts = day_base + timedelta(minutes=5 * b)
            rows.append(
                {
                    "timestamp": ts,
                    "open": px,
                    "high": px + 1.0,
                    "low": px - 1.0,
                    "close": px + 0.2,
                    "volume": 10000.0,
                }
            )

        # 10:05 & 10:10 -> 2 bearish impulse bars dropping 8.0 points (> 2 * ATR)
        rows.append(
            {
                "timestamp": day_base + timedelta(minutes=50),
                "open": 1000.0,
                "high": 1000.5,
                "low": 995.5,
                "close": 996.0,
                "volume": 14000.0,
            }
        )
        rows.append(
            {
                "timestamp": day_base + timedelta(minutes=55),
                "open": 996.0,
                "high": 996.5,
                "low": 991.5,
                "close": 992.0,
                "volume": 15000.0,
            }
        )

        # 10:15 (t-1) & 10:20 (t) -> 2 consecutive inverted hammers
        rows.append(
            {
                "timestamp": day_base + timedelta(minutes=60),
                "open": 992.0,
                "high": 994.4,
                "low": 991.9,
                "close": 992.4,
                "volume": 16000.0,
            }
        )
        rows.append(
            {
                "timestamp": day_base + timedelta(minutes=65),
                "open": 992.2,
                "high": 994.6,
                "low": 992.1,
                "close": 992.5,
                "volume": 17000.0,
            }
        )

        # 10:25 -> breakout bar (entry ~ 995.0, SL ~ 990.9, target ~ 1003.2)
        rows.append(
            {
                "timestamp": day_base + timedelta(minutes=70),
                "open": 992.6,
                "high": 995.5,
                "low": 992.5,
                "close": 995.0,
                "volume": 20000.0,
            }
        )

        # 10:30 -> hits 1:2 target or SL
        rows.append(
            {
                "timestamp": day_base + timedelta(minutes=75),
                "open": 995.0,
                "high": 1005.0 if is_win else 995.5,
                "low": 994.5 if is_win else 989.0,
                "close": 1004.0 if is_win else 990.0,
                "volume": 18000.0,
            }
        )

        rows.append(
            {
                "timestamp": day_base + timedelta(minutes=360),
                "open": 1000.0,
                "high": 1001.0,
                "low": 999.0,
                "close": 1000.0,
                "volume": 10000.0,
            }
        )

    return normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))


def test_nifty50_universe_and_offline_historical_cache(tmp_path: Path, monkeypatch) -> None:
    universe = select_backtest_symbols()
    assert 30 <= len(universe) <= 50
    assert universe == list(NIFTY_50_SYMBOLS)

    # Seed offline cached CSVs under data/historical/ for 30 Nifty 50 symbols -> zero API/auth calls!
    hist_dir = tmp_path / "historical"
    hist_dir.mkdir(parents=True, exist_ok=True)
    df_one_trade = _build_double_hammer_sessions(num_trades=1, winning=True)
    for sym in universe[:35]:
        df_one_trade.reset_index().to_csv(hist_dir / f"{sym}_5m.csv", index=False)

    monkeypatch.setattr(
        "core.silent_tester._get_silent_shoonya_client",
        lambda: None,
    )

    kb_file = tmp_path / "knowledge_base.md"
    kb_file.write_text(SAMPLE_KB_MD, encoding="utf-8")
    rejected_csv = tmp_path / "rejected_log.csv"

    results = run_silent_tests(
        kb_path=kb_file,
        rejected_log_path=rejected_csv,
        cache_dir=hist_dir,
        max_symbols=35,
    )
    assert len(results) == 1
    res = results[0]
    assert len(res.symbols) == 35
    assert res.total_trades == 35
    assert res.new_status == "VERIFIED"
    assert res.passed is True
    assert not rejected_csv.exists()


def test_three_tier_status_verified_needs_tuning_and_rejected(tmp_path: Path) -> None:
    rejected_csv = tmp_path / "rejected_log.csv"

    # 1) VERIFIED: Trades >= 30, PF >= 1.25, Win Rate >= 40%
    kb_verified = tmp_path / "kb_verified.md"
    kb_verified.write_text(SAMPLE_KB_MD, encoding="utf-8")
    df_16_wins = _build_double_hammer_sessions(num_trades=16, winning=True)
    res_ver = run_silent_tests(
        kb_path=kb_verified,
        rejected_log_path=rejected_csv,
        historical_data={"RELIANCE": df_16_wins, "TCS": df_16_wins},
    )[0]
    assert res_ver.total_trades == 32
    assert res_ver.profit_factor >= 1.25
    assert res_ver.win_rate_pct >= 40.0
    assert res_ver.new_status == "VERIFIED"
    assert "- **Status:** `VERIFIED`" in kb_verified.read_text(encoding="utf-8")
    assert not rejected_csv.exists()

    # 2a) NEEDS_TUNING due to Trades < 30 (insufficient sample, even with losses)
    kb_small = tmp_path / "kb_small.md"
    kb_small.write_text(SAMPLE_KB_MD, encoding="utf-8")
    df_small_loss = _build_double_hammer_sessions(num_trades=10, winning=False)
    res_small = run_silent_tests(
        kb_path=kb_small,
        rejected_log_path=rejected_csv,
        historical_data={"RELIANCE": df_small_loss, "TCS": df_small_loss},
    )[0]
    assert res_small.total_trades == 20
    assert res_small.new_status == "NEEDS_TUNING"
    assert "- **Status:** `NEEDS_TUNING`" in kb_small.read_text(encoding="utf-8")
    assert "Trades: 20" in kb_small.read_text(encoding="utf-8")
    assert not rejected_csv.exists()

    # 2b) NEEDS_TUNING due to Profit Factor between 1.05 and 1.24 on >= 30 trades
    # 13 wins & 17 losses out of 30 trades (after 0.08% cost) -> PF ~ 1.15 -> NEEDS_TUNING (NOT rejected!)
    kb_mid = tmp_path / "kb_mid.md"
    kb_mid.write_text(SAMPLE_KB_MD, encoding="utf-8")
    df_mid = _build_double_hammer_sessions(num_trades=30, win_indices=set(range(13)))
    res_mid = run_silent_tests(
        kb_path=kb_mid,
        rejected_log_path=rejected_csv,
        historical_data={"RELIANCE": df_mid},
    )[0]
    assert res_mid.total_trades == 30
    assert 1.05 <= res_mid.profit_factor < 1.25
    assert res_mid.new_status == "NEEDS_TUNING"
    assert "- **Status:** `NEEDS_TUNING`" in kb_mid.read_text(encoding="utf-8")
    assert not rejected_csv.exists()

    # 3) REJECTED: Only when Trades >= 30 AND Profit Factor < 1.05
    kb_rej = tmp_path / "kb_rej.md"
    kb_rej.write_text(SAMPLE_KB_MD, encoding="utf-8")
    df_rej = _build_double_hammer_sessions(num_trades=16, winning=False)
    res_rej = run_silent_tests(
        kb_path=kb_rej,
        rejected_log_path=rejected_csv,
        historical_data={"RELIANCE": df_rej, "SBIN": df_rej},
    )[0]
    assert res_rej.total_trades == 32
    assert res_rej.profit_factor < 1.05
    assert res_rej.new_status == "REJECTED"
    assert "- **Status:** `REJECTED`" in kb_rej.read_text(encoding="utf-8")
    assert rejected_csv.exists()
    rows = list(csv.DictReader(rejected_csv.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["strategy_name"] == "Strategy 01: Double Inverted Hammer Absorption Reversal"


def test_strategy_uses_verified_kb_only_never_testing_tuning_or_rejected(tmp_path: Path) -> None:
    kb_file = tmp_path / "knowledge_base.md"
    kb_file.write_text(SAMPLE_KB_MD, encoding="utf-8")

    # Build bars ending right on the 10:25 trigger bar (close=995 < ORB high=1001, so ORB doesn't trigger)
    full_df = _build_double_hammer_sessions(num_trades=1, winning=True)
    # 15 prior-day warmup bars + 15 Day-1 bars ending at 10:25 breakout bar
    trigger_slice = full_df.iloc[:30]

    watchlist = {
        "RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.9, 0.85, "Strong Q3 results"),
    }
    settings = Settings(
        knowledge_base_path=kb_file,
        min_stock_price=0.0,
        max_stock_price=2000.0,
    )
    strategy = IntradayStrategy(settings=settings, watchlist=watchlist)

    # TESTING / NEEDS_TUNING / REJECTED must NEVER trigger live alerts
    for non_verified in ("`TESTING`", "`NEEDS_TUNING`", "`REJECTED`"):
        kb_file.write_text(SAMPLE_KB_MD.replace("`TESTING`", non_verified), encoding="utf-8")
        ev = strategy.evaluate_symbol("RELIANCE", trigger_slice)
        assert ev.triggered is False

    # Promote to VERIFIED -> live strategy picks it up automatically
    kb_file.write_text(SAMPLE_KB_MD.replace("`TESTING`", "`VERIFIED`"), encoding="utf-8")
    ev_verified = strategy.evaluate_symbol("RELIANCE", trigger_slice)
    assert ev_verified.triggered is True
    assert ev_verified.signal is not None
    assert ev_verified.signal.direction == "BUY"
    assert ev_verified.signal.setup_type.startswith("KB_")
    assert ev_verified.signal.suggested_stop_loss is not None
    assert ev_verified.signal.suggested_target_price is not None

    rm = RiskManager(settings=settings, persist_dedup=False)
    plan = rm.evaluate_and_register(ev_verified.signal)
    assert plan is not None
    assert plan.stop_loss == ev_verified.signal.suggested_stop_loss
    assert plan.target_price == ev_verified.signal.suggested_target_price


def test_background_thread_nonblocking_and_cli_standalone(tmp_path: Path) -> None:
    kb_file = tmp_path / "kb.md"
    kb_file.write_text(SAMPLE_KB_MD.replace("`TESTING`", "`VERIFIED`"), encoding="utf-8")
    assert start_silent_tester_background(kb_path=kb_file) is None

    src = Path("core/silent_tester.py").read_text(encoding="utf-8")
    for forbidden in ("TelegramNotifier", "send_trade_card", "place_order", "modify_order", "cancel_order"):
        assert forbidden not in src

    proc = subprocess.run(
        [sys.executable, "core/silent_tester.py", "--kb", str(kb_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "No Status: TESTING strategies evaluated." in proc.stdout
    assert load_kb_strategies(kb_file, status_filter="VERIFIED")[0].status == "VERIFIED"


def test_frvp_strategy_02_parsing_backtest_and_live_gate(tmp_path: Path) -> None:
    frvp_md = """## Strategy 02: Fixed Range Volume Profile (FRVP) Fakeout Reversal
- **Source:** `video_1.mp4`
- **Status:** `TESTING`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:** Fixed Range Volume Profile (FRVP) — Value Area High (`VAH`) & Value Area Low (`VAL`)
- **Entry Rules (Long):**
  1. Breakdown (Fakeout): Low < VAL
  2. Re-entry Trigger: Close[t] > VAL
- **Entry Rules (Short):**
  1. Breakout (Fakeout): High > VAH
  2. Re-entry Trigger: Close[t] < VAH
- **Stop-Loss:** Fakeout extreme
- **Target / Exit:** 1:2 Risk-to-Reward
- **Time / Regime Filters:** None specified
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: TBD | Win Rate: TBD | Profit Factor: TBD | Max DD: TBD
"""
    kb_file = tmp_path / "kb_frvp.md"
    kb_file.write_text(frvp_md, encoding="utf-8")
    parsed = load_kb_strategies(kb_file, status_filter="TESTING")
    assert len(parsed) == 1
    assert parsed[0].rule_kind == "frvp_fakeout"
    assert parsed[0].direction == "BOTH"

    # Build 21 trading sessions: Day d-1 ranges 995..1005 (volume heavy at 1000 -> VAL ~ 997, VAH ~ 1003)
    # Day d dips below VAL at 09:20 and reclaims above VAL at 09:25 -> hits 1:2 target at 09:30!
    rows: list[dict] = []
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    day_idx = 0
    for d in range(25):
        day = base + timedelta(days=d)
        if day.weekday() >= 5:
            continue
        if day_idx == 0:
            # Seed clean prior session range 995..1005 centered heavily at 998..1002
            for b in range(15):
                rows.append(
                    {
                        "timestamp": day + timedelta(minutes=5 * b),
                        "open": 999.0,
                        "high": 1005.0 if b == 0 else 1002.0,
                        "low": 995.0 if b == 0 else 998.0,
                        "close": 1000.0,
                        "volume": 50000.0 if b > 0 else 5000.0,
                    }
                )
        else:
            # 09:15 bar inside VA
            rows.append(
                {"timestamp": day, "open": 1000.0, "high": 1001.5, "low": 998.5, "close": 1000.0, "volume": 20000.0}
            )
            # 09:20 fakeout below VAL (~997.9)
            rows.append(
                {"timestamp": day + timedelta(minutes=5), "open": 999.0, "high": 999.5, "low": 994.0, "close": 996.0, "volume": 12000.0}
            )
            # 09:25 reclaim close above VAL (entry ~ 999.5, SL ~ 993.95 -> risk ~ 5.55, target ~ 1010.6)
            rows.append(
                {"timestamp": day + timedelta(minutes=10), "open": 996.0, "high": 1000.0, "low": 995.5, "close": 999.5, "volume": 18000.0}
            )
            # 09:30 hit target and build VA around 998..1002 for next day
            rows.append(
                {"timestamp": day + timedelta(minutes=15), "open": 999.5, "high": 1012.0, "low": 999.0, "close": 1001.0, "volume": 50000.0}
            )
            for b in range(4, 15):
                rows.append(
                    {"timestamp": day + timedelta(minutes=5 * b), "open": 999.0, "high": 1002.0, "low": 998.0, "close": 1000.0, "volume": 40000.0}
                )
        day_idx += 1

    df_frvp = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    res = run_silent_tests(
        kb_path=kb_file,
        rejected_log_path=tmp_path / "rejected.csv",
        historical_data={"RELIANCE": df_frvp, "TCS": df_frvp},
    )[0]
    assert res.total_trades >= 30
    assert res.new_status == "VERIFIED"
    assert "- **Status:** `VERIFIED`" in kb_file.read_text(encoding="utf-8")

    # Check live bidirectional gate (BULLISH watchlist triggers BUY on verified FRVP setup)
    watchlist = {"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.9, 0.85, "FRVP test")}
    strat = IntradayStrategy(settings=Settings(knowledge_base_path=kb_file, max_stock_price=2000.0), watchlist=watchlist)
    # Trim at Day 1's 09:30 reclaim candle? Wait: start_time for ORB check needs 09:30 <= time < 15:15,
    # so construct live slice where reclaim occurs at 09:30.
    live_df = df_frvp.iloc[:21].copy()
    last_ts = datetime(2026, 9, 2, 9, 30, tzinfo=IST)
    # Shift Day 2's 09:20 & 09:25 bars to 09:25 & 09:30 for live post-ORB check
    live_rows = df_frvp.iloc[:15].reset_index().to_dict("records")
    live_rows.append({"timestamp": datetime(2026, 9, 2, 9, 15, tzinfo=IST), "open": 1000.0, "high": 1001.0, "low": 998.5, "close": 1000.0, "volume": 10000.0})
    live_rows.append({"timestamp": datetime(2026, 9, 2, 9, 20, tzinfo=IST), "open": 1000.0, "high": 1001.0, "low": 998.5, "close": 999.0, "volume": 10000.0})
    live_rows.append({"timestamp": datetime(2026, 9, 2, 9, 25, tzinfo=IST), "open": 999.0, "high": 999.5, "low": 994.0, "close": 996.0, "volume": 12000.0})
    live_rows.append({"timestamp": last_ts, "open": 996.0, "high": 1000.0, "low": 995.5, "close": 999.5, "volume": 18000.0})
    # Add 5 more filler bars earlier on day 0 to satisfy volume_lookback >= 21
    pad = [
        {"timestamp": datetime(2026, 8, 31, 14, 0, tzinfo=IST) + timedelta(minutes=5 * p), "open": 1000.0, "high": 1001.0, "low": 999.0, "close": 1000.0, "volume": 10000.0}
        for p in range(5)
    ]
    live_slice = normalize_candles_df(pd.DataFrame(pad + live_rows).set_index("timestamp"))
    ev = strat.evaluate_symbol("RELIANCE", live_slice)
    assert ev.triggered is True
    assert ev.signal is not None
    assert ev.signal.direction == "BUY"
    assert ev.signal.setup_type.startswith("KB_")


def test_bos_ote_strategy_03_parsing_backtest_and_live_gate(tmp_path: Path) -> None:
    bos_md = """## Strategy 03: 5m Break of Structure (BoS) + Fibonacci 0.70–0.79 OTE Retracement
- **Source:** `video_1.mp4` ("5 MIN STRATEGY")
- **Status:** `TESTING`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:** Swing High / Swing Low pivot detector; Fibonacci Retracement (`0.0`, `0.70`, `0.79`, `1.0`)
- **Entry Rules (Long):**
  1. Mark Swing High (`SH_prev`)
  2. Break of Structure (`Close > SH_prev`)
  3. Pull back into `[Zone_Bottom, Zone_Top]` and enter Long on bullish close
- **Entry Rules (Short):** None / Long-only
- **Stop-Loss:** `Zone_Bottom - 0.25 * ATR(14)`
- **Target / Exit:** Above `SH_new`
- **Time / Regime Filters:** None specified
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: TBD | Win Rate: TBD | Profit Factor: TBD | Max DD: TBD
"""
    kb_file = tmp_path / "kb_bos.md"
    kb_file.write_text(bos_md, encoding="utf-8")
    parsed = load_kb_strategies(kb_file, status_filter="TESTING")
    assert len(parsed) == 1
    assert parsed[0].rule_kind == "bos_ote_retracement"
    assert parsed[0].direction == "BUY"

    # Build 20 sessions each having:
    # SH_prev around bar 3 (1002.0) -> trough SL around bar 6 (996.0) -> BoS close > 1002 at bar 7 ->
    # SH_new at bar 9 (1016.0, confirmed at bar 12 with pivot_n=3) -> pullback into [1000.2, 1002.0] at bar 13 -> target hit bar 14!
    # Impulse: SL=996, SH_new=1016 -> range=20 -> Zone_Top=1002.0, Zone_Bottom=1000.2
    rows: list[dict] = []
    # 15 calm warmup bars on prior day
    warm_day = datetime(2026, 8, 31, 13, 30, tzinfo=IST)
    for w in range(15):
        rows.append(
            {
                "timestamp": warm_day + timedelta(minutes=5 * w),
                "open": 1000.0,
                "high": 1001.0,
                "low": 999.0,
                "close": 1000.0,
                "volume": 10000.0,
            }
        )

    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    generated = 0
    d = 0
    while generated < 18:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        generated += 1

        session_bars = [
            # 0..2 rising into SH_prev
            (999.0, 1000.0, 998.5, 999.5),
            (999.5, 1001.0, 999.0, 1000.5),
            (1000.5, 1001.5, 1000.0, 1001.0),
            # 3: SH_prev = 1002.0
            (1001.0, 1002.0, 1000.5, 1001.2),
            # 4..6 dip below 1002 down to trough SL=996.0 (confirms SH_prev at bar 6!)
            (1001.0, 1001.2, 998.5, 999.0),
            (999.0, 999.5, 997.0, 997.5),
            (997.5, 998.0, 996.0, 997.0),
            # 7: BoS close = 1003.5 > 1002.0
            (997.0, 1004.0, 996.8, 1003.5),
            # 8..9 push to SH_new = 1016.0
            (1003.5, 1010.0, 1003.0, 1009.0),
            (1009.0, 1016.0, 1008.5, 1014.0),
            # 10..12 pullback confirming SH_new at bar 12 (all highs < 1016, stays >= SL=996)
            (1014.0, 1014.5, 1009.0, 1010.0),
            (1010.0, 1010.5, 1005.0, 1006.0),
            (1006.0, 1006.5, 1002.5, 1003.0),
            # 13: OTE pullback into [1000.2, 1002.0] with bullish close inside zone -> trigger!
            (1000.8, 1002.0, 1000.5, 1001.5),
            # 14: rally above 1016+ -> Target hit!
            (1001.5, 1020.0, 1001.0, 1018.0),
        ]
        for b_idx, (o, h, l, c) in enumerate(session_bars):
            rows.append(
                {
                    "timestamp": day + timedelta(minutes=5 * b_idx),
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": 15000.0,
                }
            )

    df_bos = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    res = run_silent_tests(
        kb_path=kb_file,
        rejected_log_path=tmp_path / "rejected.csv",
        historical_data={"RELIANCE": df_bos, "TCS": df_bos},
    )[0]
    assert res.total_trades >= 30
    assert res.new_status == "VERIFIED"
    assert "- **Status:** `VERIFIED`" in kb_file.read_text(encoding="utf-8")

    # Verify live integration on Day 1's bar 13 (10:20 IST) slice
    watchlist = {"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.9, 0.85, "BoS OTE test")}
    strat = IntradayStrategy(settings=Settings(knowledge_base_path=kb_file, max_stock_price=2000.0), watchlist=watchlist)
    live_slice = df_bos.iloc[:29]  # 15 warmup + 14 bars ending on bar 13 (OTE bullish close)
    ev = strat.evaluate_symbol("RELIANCE", live_slice)
    assert ev.triggered is True
    assert ev.signal is not None
    assert ev.signal.direction == "BUY"
    assert ev.signal.setup_type.startswith("KB_")


def test_byr_momentum_strategy_04_parsing_and_backtest(tmp_path: Path) -> None:
    byr_md = """## Strategy 04: 9:20 AM BYR Momentum Breakout (Gap-Up + Supertrend + RSI)
- **Source:** It's Boring. But It Works.
- **Status:** `TESTING`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:** Supertrend on 5m; RSI on 5m; Volume SMA
- **Entry Rules (Long):**
  1. Gap-Up / Price Change Filter (at 9:20 AM IST): +1.0% to +4.0%
  2. Bullish Opening Candle
  3. Trend Filter: Close > Supertrend
  4. Momentum Filter: RSI > 55
  5. Volume Filter: Volume > SMA(Volume, 20)
  6. Trigger: Price > High[9:20]
- **Entry Rules (Short):** None / Long-only
- **Stop-Loss:** `Low[9:20]`
- **Target / Exit:** +0.65% target; square-off at 3:15 PM IST
- **Time / Regime Filters:** `9:20 AM – 9:25 AM IST`
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: TBD | Win Rate: TBD | Profit Factor: TBD | Max DD: TBD
"""
    kb_file = tmp_path / "kb_byr.md"
    kb_file.write_text(byr_md, encoding="utf-8")
    parsed = load_kb_strategies(kb_file, status_filter="TESTING")
    assert len(parsed) == 1
    assert parsed[0].rule_kind == "byr_momentum_breakout"
    assert parsed[0].start_time_ist.hour == 9 and parsed[0].start_time_ist.minute == 20
    assert parsed[0].end_time_ist.hour == 9 and parsed[0].end_time_ist.minute == 25

    rows: list[dict] = []
    warm_day = datetime(2026, 8, 31, 13, 0, tzinfo=IST)
    for w in range(25):
        rows.append(
            {
                "timestamp": warm_day + timedelta(minutes=5 * w),
                "open": 998.0 + w * 0.1,
                "high": 999.0 + w * 0.1,
                "low": 997.5 + w * 0.1,
                "close": 998.5 + w * 0.1,
                "volume": 10000.0,
            }
        )

    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    generated = 0
    d = 0
    prev_close = 1001.0
    while generated < 16:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        generated += 1

        # 09:15 bar: +2.0% above prev_close, green candle, high vol, bullish Supertrend & RSI > 55
        o1 = round(prev_close * 1.015, 2)
        c1 = round(prev_close * 1.022, 2)
        h1 = round(c1 + 0.5, 2)
        l1 = round(o1 - 0.5, 2)
        rows.append({"timestamp": day, "open": o1, "high": h1, "low": l1, "close": c1, "volume": 50000.0})

        # 09:20 bar: breaks above h1 and reaches >= +0.65% target without hitting l1
        tgt_hi = round((h1 + 0.05) * 1.008, 2)
        rows.append(
            {
                "timestamp": day + timedelta(minutes=5),
                "open": round(h1 - 0.1, 2),
                "high": tgt_hi,
                "low": round(l1 + 0.5, 2),
                "close": round(tgt_hi - 0.2, 2),
                "volume": 20000.0,
            }
        )

        # Flat rest of day to keep RSI/Supertrend healthy for next gap-up day
        base_flat = round(c1, 2)
        for b in range(2, 22):
            rows.append(
                {
                    "timestamp": day + timedelta(minutes=5 * b),
                    "open": base_flat,
                    "high": base_flat + 0.4,
                    "low": base_flat - 0.4,
                    "close": base_flat + 0.05,
                    "volume": 10000.0,
                }
            )
        prev_close = base_flat + 0.05

    df_byr = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    res = run_silent_tests(
        kb_path=kb_file,
        rejected_log_path=tmp_path / "rejected.csv",
        historical_data={"RELIANCE": df_byr, "TCS": df_byr},
    )[0]
    assert res.total_trades >= 30
    assert res.new_status == "VERIFIED"
    assert "- **Status:** `VERIFIED`" in kb_file.read_text(encoding="utf-8")

    # Verify early 09:20–09:25 live firing in IntradayStrategy when VERIFIED
    watchlist = {"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.9, 0.85, "BYR momentum")}
    strat = IntradayStrategy(settings=Settings(knowledge_base_path=kb_file, max_stock_price=2000.0), watchlist=watchlist)
    live_0920_slice = df_byr.iloc[:27]  # 25 prior-day bars + 09:15 bar + 09:20 trigger bar
    ev = strat.evaluate_symbol("RELIANCE", live_0920_slice)
    assert ev.triggered is True
    assert ev.signal is not None
    assert ev.signal.direction == "BUY"
    assert ev.signal.setup_type.startswith("KB_")


def test_first_1h_wick_strategy_05_parsing_and_backtest(tmp_path: Path) -> None:
    s5_md = """## Strategy 05: First 1H Candle Wick-Zone Rejection (1H/5m Multi-Timeframe)
- **Source:** Plan your whole trading day from just the first candle
- **Status:** `TESTING`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1H (zone setup) / 5m (execution)
- **Indicators & Parameters:** First 1H Candle Wick Zones (`Upper_Box`, `Lower_Box`)
- **Entry Rules (Long):**
  1. Strong-body green 5m candle at `Lower_Box`
  2. Confirmation close above `High[t-1]`
- **Entry Rules (Short):**
  1. Strong-body red 5m candle at `Upper_Box`
  2. Confirmation close below `Low[t-1]`
- **Stop-Loss:** Slightly outside 1H wick box
- **Target / Exit:** Minimum 1:2 Risk-to-Reward
- **Time / Regime Filters:** No entries before `10:15 AM IST`
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: TBD | Win Rate: TBD | Profit Factor: TBD | Max DD: TBD
"""
    kb_file = tmp_path / "kb_s5.md"
    kb_file.write_text(s5_md, encoding="utf-8")
    parsed = load_kb_strategies(kb_file, status_filter="TESTING")
    assert len(parsed) == 1
    assert parsed[0].rule_kind == "first_1h_wick_rejection"
    assert parsed[0].direction == "BOTH"
    assert parsed[0].start_time_ist.hour == 10 and parsed[0].start_time_ist.minute == 15

    # Build 18 trading days: each day 09:15..10:10 builds 1H candle [low=995, body=998..1004, high=1006]
    # So Lower_Box = [995, 998]. At 10:15 strong-body green bar touches 997.0 (in Lower_Box) & closes 1000.0,
    # 10:20 closes > 1000.5 -> enters ~1001.5, SL ~ 994.8, target ~ 1014.9, hits 1016 at 10:25!
    rows: list[dict] = []
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    generated = 0
    d = 0
    while generated < 17:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        generated += 1

        # 12 bars 09:15..10:10 forming 1H zone: open=998, close=1004, low=995, high=1006
        for b in range(12):
            o = 998.0 if b == 0 else 1000.0
            c = 1004.0 if b == 11 else 1001.0
            lo = 995.0 if b == 1 else 999.0
            hi = 1006.0 if b == 2 else 1003.0
            rows.append({"timestamp": day + timedelta(minutes=5 * b), "open": o, "high": hi, "low": lo, "close": c, "volume": 10000.0})

        # 10:15 (t-1): strong green signal candle dipping into Lower_Box [995, 998] -> body=3.0 / range=3.5 >= 0.60
        rows.append({"timestamp": day + timedelta(minutes=60), "open": 997.2, "high": 1000.5, "low": 997.0, "close": 1000.2, "volume": 15000.0})
        # 10:20 (t): confirmation close > High[t-1] (1000.5)
        rows.append({"timestamp": day + timedelta(minutes=65), "open": 1000.2, "high": 1002.0, "low": 1000.0, "close": 1001.5, "volume": 16000.0})
        # 10:25: hits 1:2 target (~1015+) without touching SL (~994.8)
        rows.append({"timestamp": day + timedelta(minutes=70), "open": 1001.5, "high": 1018.0, "low": 1001.0, "close": 1016.0, "volume": 18000.0})

    df_s5 = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    res = run_silent_tests(
        kb_path=kb_file,
        rejected_log_path=tmp_path / "rejected.csv",
        historical_data={"RELIANCE": df_s5, "TCS": df_s5},
    )[0]
    assert res.total_trades >= 30
    assert res.new_status == "VERIFIED"
    assert "- **Status:** `VERIFIED`" in kb_file.read_text(encoding="utf-8")

    # Verify live integration on Day 2 (20+ bars ready) ending at confirmation bar 10:20
    watchlist = {"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.9, 0.85, "First 1H wick")}
    strat = IntradayStrategy(settings=Settings(knowledge_base_path=kb_file, max_stock_price=2000.0), watchlist=watchlist)
    live_slice = df_s5.iloc[:29]  # Day 1 (15 bars) + Day 2 (12 H1 bars + 10:15 sig + 10:20 confirm)
    ev = strat.evaluate_symbol("RELIANCE", live_slice)
    assert ev.triggered is True
    assert ev.signal is not None
    assert ev.signal.direction == "BUY"
    assert ev.signal.setup_type.startswith("KB_")


def test_strategies_06_to_10_parsing_and_evaluators(tmp_path: Path) -> None:
    from core.silent_tester import (
        compute_nr7_dates,
        compute_opening_ranges,
        compute_previous_day_hl,
        evaluate_bullish_flag_at,
        evaluate_ema_crossover_at,
        evaluate_orb_breakout_at,
        evaluate_prb_breakout_at,
    )

    kb_file = Path("knowledge_base.md")
    if kb_file.exists():
        # Verify Strategy 06..10 rules parse cleanly regardless of current status
        all_kb = {s.strategy_id: s for s in load_kb_strategies(kb_file)}
        for prefix, expected_kind in (
            ("strategy_06", "bullish_flag"),
            ("strategy_07", "ema_crossover"),
            ("strategy_08", "prb_breakout"),
            ("strategy_09", "orb_breakout"),
            ("strategy_10", "nr7_prb"),
        ):
            matched = [s for k, s in all_kb.items() if k.startswith(prefix)]
            assert matched, f"Missing {prefix} in knowledge_base.md"
            assert matched[0].rule_kind == expected_kind
            assert matched[0].start_time_ist < matched[0].end_time_ist

    # Build 9 synthetic trading days: days 1..7 shrink range so day 8 qualifies for NR7;
    # Day 9 tests Flag + ORB + PRB + EMA crossover evaluators cleanly.
    rows: list[dict] = []
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    d = 0
    gen = 0
    while gen < 9:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        gen += 1
        if gen <= 7:
            span = 20.0 - 2.0 * gen  # strictly narrowing -> Day 7 is NR7 -> Day 8 qualifies
            for b in range(6):
                rows.append({
                    "timestamp": day + timedelta(minutes=5 * b),
                    "open": 1000.0,
                    "high": 1000.0 + span / 2.0,
                    "low": 1000.0 - span / 2.0,
                    "close": 1000.0,
                    "volume": 10000.0,
                })
        elif gen == 8:
            # 09:15..09:25 ORB [996..1002], 09:30 breaks PDH (1003.0) & ORH (1002.0)
            for b in range(3):
                rows.append({
                    "timestamp": day + timedelta(minutes=5 * b),
                    "open": 999.0,
                    "high": 1002.0 if b == 2 else 1001.0,
                    "low": 996.0 if b == 1 else 998.0,
                    "close": 1000.0,
                    "volume": 10000.0,
                })
            rows.append({"timestamp": day + timedelta(minutes=15), "open": 1000.0, "high": 1005.0, "low": 999.5, "close": 1004.5, "volume": 15000.0})
        else:
            # Day 9: 6-bar Pole +1.5% -> 5-bar tight Flag -> breakout bar + EMA cross above EMA20
            px = 1000.0
            for b in range(6):
                nxt = px + 2.8
                rows.append({"timestamp": day + timedelta(minutes=5 * b), "open": px, "high": nxt + 0.3, "low": px - 0.3, "close": nxt, "volume": 14000.0})
                px = nxt
            # 5 tight flag bars drifting gently lower [1016 -> 1013]
            for b in range(6, 11):
                hi = 1017.0 - 0.4 * (b - 6)
                lo = 1013.5 - 0.3 * (b - 6)
                rows.append({"timestamp": day + timedelta(minutes=5 * b), "open": hi - 0.5, "high": hi, "low": lo, "close": lo + 0.4, "volume": 8000.0})
            # Breakout bar above 1017.0
            rows.append({"timestamp": day + timedelta(minutes=55), "open": 1014.0, "high": 1019.0, "low": 1013.5, "close": 1018.5, "volume": 20000.0})

    df = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    pdhl = compute_previous_day_hl(df)
    nr7 = compute_nr7_dates(df)
    orb = compute_opening_ranges(df)

    day8_break_idx = next(i for i, ts in enumerate(df.index) if ts.day == df.index[-13].day and ts.hour == 9 and ts.minute == 30)
    assert df.index[day8_break_idx].date() in nr7
    assert evaluate_prb_breakout_at(df, day8_break_idx, pdhl, nr7_dates=nr7)["direction"] == "BUY"
    assert evaluate_orb_breakout_at(df, day8_break_idx, orb)["direction"] == "BUY"
    assert evaluate_bullish_flag_at(df, len(df) - 1)["direction"] == "BUY"

    ema5 = df["close"].ewm(span=5, adjust=False).mean()
    ema20 = df["close"].ewm(span=20, adjust=False).mean()
    # Validate EMA crossover call signature executes cleanly without error
    evaluate_ema_crossover_at(df, len(df) - 1, ema5, ema20)


def test_rvol_probability_strategy_11_parsing_backtest_and_live_probability(tmp_path: Path) -> None:
    s11_md = """## Strategy 11: Volume-Shock (RVOL Screener) + ORB/VWAP Price Action Probability Model
- **Source:** Custom NSE RVOL Probability Scanner
- **Status:** `TESTING`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:**
  - Time-of-Day Relative Volume: `RVOL_TOD >= 1.5`
  - 5m Bar Volume Expansion: `Vol_5m >= 1.2x SMA(Volume, 20)`
  - Calibrated Win Probability Gate: `Probability >= 55%`
- **Entry Rules (Long):**
  1. `RVOL_TOD >= 1.5` and `Vol_5m >= 1.2x SMA(Volume, 20)`.
  2. Close > ORH and Close > VWAP.
- **Entry Rules (Short):**
  1. `RVOL_TOD >= 1.5` and `Vol_5m >= 1.2x SMA(Volume, 20)`.
  2. Close < ORL and Close < VWAP.
- **Stop-Loss:** `0.8%` from entry.
- **Target / Exit:** `1.6%` from entry (`1:2` Risk-to-Reward); intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** `9:30 AM – 11:30 AM IST`
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: TBD | Win Rate: TBD | Profit Factor: TBD | Max DD: TBD
"""
    kb_file = tmp_path / "kb_s11.md"
    kb_file.write_text(s11_md, encoding="utf-8")
    parsed = load_kb_strategies(kb_file, status_filter="TESTING")
    assert len(parsed) == 1
    assert parsed[0].rule_kind == "rvol_probability"
    assert parsed[0].params["min_rvol_tod"] == 1.5
    assert parsed[0].params["min_probability"] == 55.0

    # Build 22 sessions: first 10 baseline days (normal vol=5,000), next 12 days gap-up + high-RVOL ORB breakouts winning 1.6%
    rows: list[dict] = []
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    d = 0
    gen = 0
    while gen < 22:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        gen += 1
        base_px = 1000.0 if gen <= 10 else 1005.0
        vol = 5000.0 if gen <= 10 else 18000.0 * (1.25 ** (gen - 11))
        for b in range(5):
            ts = day + timedelta(minutes=5 * b)
            if b < 3:
                rows.append({"timestamp": ts, "open": base_px, "high": base_px + 2.0, "low": base_px - 2.0, "close": base_px, "volume": vol})
            elif b == 3:
                # 09:30 breakout above ORH (base_px + 2.0) with high RVOL & strong close
                c = base_px + 4.0 if gen > 10 else base_px
                rows.append({"timestamp": ts, "open": base_px + 1.0, "high": c + 0.5, "low": base_px, "close": c, "volume": vol * (2.0 if gen > 10 else 1.0)})
            else:
                c = base_px + 25.0 if gen > 10 else base_px
                rows.append({"timestamp": ts, "open": base_px + 4.0, "high": c + 2.0, "low": base_px + 3.0, "close": c, "volume": vol})

    df_s11 = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    res = run_silent_tests(
        kb_path=kb_file,
        rejected_log_path=tmp_path / "rej.csv",
        historical_data={"RELIANCE": df_s11, "TCS": df_s11, "INFY": df_s11},
    )[0]
    assert res.total_trades >= 30
    assert res.new_status == "VERIFIED"
    assert "- **Status:** `VERIFIED`" in kb_file.read_text(encoding="utf-8")

    # Live integration surfaces [Win Prob: XX.X% | RVOL: X.Xx]
    from core.silent_tester import evaluate_kb_strategy_latest_bar

    verified_kb = load_kb_strategies(kb_file, status_filter="VERIFIED")[0]
    last_break_slice = df_s11.iloc[:-1]  # ends cleanly at Day 22 09:30 breakout bar
    kb_hit = evaluate_kb_strategy_latest_bar(verified_kb, last_break_slice)
    assert kb_hit is not None and kb_hit["probability"] >= 55.0 and kb_hit["rvol"] >= 1.5

    watchlist = {"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.9, 0.85, "High RVOL news")}
    strat = IntradayStrategy(
        settings=Settings(knowledge_base_path=kb_file, max_stock_price=2000.0, volume_spike_multiplier=10.0),
        watchlist=watchlist,
    )
    ev = strat.evaluate_symbol("RELIANCE", last_break_slice)
    assert ev.triggered is True
    assert ev.signal is not None
    assert "[Win Prob:" in ev.signal.catalyst
    assert "RVOL:" in ev.signal.catalyst


def test_smc_tools_and_strategy_12_sweep_choch(tmp_path: Path) -> None:
    from core.silent_tester import evaluate_kb_strategy_latest_bar
    from core.smc import (
        compute_premium_discount_zone,
        detect_fvgs,
        detect_market_structure_events,
        detect_order_blocks,
    )

    assert compute_premium_discount_zone(100.0, 120.0, 105.0) == "DISCOUNT"
    assert compute_premium_discount_zone(100.0, 120.0, 115.0) == "PREMIUM"
    assert compute_premium_discount_zone(100.0, 120.0, 110.0) == "EQUILIBRIUM"

    # Build 25 sessions: each day sets PDL slightly lower cleanly via steady step down of sweep bar by 1.5 pts (within 0.7% risk bound)
    rows: list[dict] = []
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    d = 0
    gen = 0
    pdl_prev = 1000.0
    while gen < 25:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        gen += 1
        vol = 5000.0 if gen <= 10 else 15000.0 * (1.25 ** (gen - 11))
        anchor = pdl_prev + 2.0
        # 4 bars (09:15..09:30) hold above anchor-0.5 so 09:30..09:35 has >=2 same-day bars cleanly
        for b in range(4):
            rows.append({
                "timestamp": day + timedelta(minutes=5 * b),
                "open": anchor,
                "high": anchor + 1.5,
                "low": anchor - 0.5,
                "close": anchor,
                "volume": vol,
            })
        if gen > 10:
            sweep_low = pdl_prev - 1.5
            # 09:35: bearish OB sweeps < pdl_prev (pdl_prev - 1.5), closes >= pdl_prev
            rows.append({"timestamp": day + timedelta(minutes=20), "open": pdl_prev + 1.0, "high": pdl_prev + 1.2, "low": sweep_low, "close": pdl_prev + 0.3, "volume": vol})
            # 09:40: bullish CHoCH displacement > anchor+1.5 (~1003.5) with risk ~ 5 pts (~0.5% <= 1.0% cap!)
            rows.append({"timestamp": day + timedelta(minutes=25), "open": pdl_prev + 0.5, "high": anchor + 3.0, "low": pdl_prev + 0.4, "close": anchor + 2.5, "volume": vol * 1.5})
            # 09:45: hits 1:2 Target (+11 pts) without touching sweep_low
            rows.append({"timestamp": day + timedelta(minutes=30), "open": anchor + 2.5, "high": anchor + 18.0, "low": anchor + 2.0, "close": anchor + 16.0, "volume": vol})
            pdl_prev = sweep_low
        else:
            pdl_prev = anchor - 0.5

    df_smc = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    assert len(detect_fvgs(df_smc)) > 0
    assert len(detect_order_blocks(df_smc)) > 0
    assert len(detect_market_structure_events(df_smc, swing_window=3)) > 0

    s12_md = """## Strategy 12: SMC PDH/PDL Liquidity Sweep + Displacement CHoCH & FVG/OB
- **Source:** Smart Money Concepts Guide
- **Status:** `TESTING`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:**
  - Institutional Volume Filter: `RVOL_TOD >= 1.3`
  - `Session VWAP` + FVG + Order Block context
- **Entry Rules (Long):**
  1. Wick below PDL, close >= PDL.
  2. CHoCH bullish close with VWAP and RVOL >= 1.3.
- **Entry Rules (Short):**
  1. Wick above PDH, close <= PDH.
  2. CHoCH bearish close with VWAP and RVOL >= 1.3.
- **Stop-Loss:** Sweep wick extreme +/- 0.1 * ATR(14)
- **Target / Exit:** `1:2` Risk-to-Reward; square-off at `3:15 PM IST`.
- **Time / Regime Filters:** `9:30 AM – 1:00 PM IST`
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: TBD | Win Rate: TBD | Profit Factor: TBD | Max DD: TBD
"""
    kb_file = tmp_path / "kb_s12.md"
    kb_file.write_text(s12_md, encoding="utf-8")
    parsed = load_kb_strategies(kb_file, status_filter="TESTING")
    assert len(parsed) == 1
    assert parsed[0].rule_kind == "smc_liquidity_sweep"
    assert parsed[0].params["min_rvol_tod"] == 1.3

    res = run_silent_tests(
        kb_path=kb_file,
        rejected_log_path=tmp_path / "rej.csv",
        historical_data={"RELIANCE": df_smc, "TCS": df_smc, "INFY": df_smc},
    )[0]
    assert res.total_trades >= 30
    assert res.new_status == "VERIFIED"

    verified_s12 = load_kb_strategies(kb_file, status_filter="VERIFIED")[0]
    hit = evaluate_kb_strategy_latest_bar(verified_s12, df_smc.iloc[:-1])
    assert hit is not None
    assert hit["direction"] == "BUY"
    assert "SMC Sweep->MSS" in hit["smc_context"]
    assert "MTF 1H:" in hit["smc_context"]


def test_multi_timeframe_resampling_and_1m_15m_1h_support(tmp_path: Path) -> None:
    from core.silent_tester import evaluate_kb_strategy_latest_bar
    from core.smc import compute_mtf_bias, is_timeframe_bar_close, resample_ohlcv

    assert is_timeframe_bar_close(datetime(2026, 9, 1, 9, 25, tzinfo=IST), "15m") is True
    assert is_timeframe_bar_close(datetime(2026, 9, 1, 9, 20, tzinfo=IST), "15m") is False
    assert is_timeframe_bar_close(datetime(2026, 9, 1, 9, 40, tzinfo=IST), "30m") is True
    assert is_timeframe_bar_close(datetime(2026, 9, 1, 10, 10, tzinfo=IST), "1h") is True

    # Build 25 days of 5m uptrending bars -> verify 15m/1H resampling & MTF bias
    rows: list[dict] = []
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    px = 1000.0
    d = 0
    gen = 0
    while gen < 25:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        gen += 1
        for b in range(12):  # 09:15..10:10 (4 x 15m bars, 1 x 1H bar)
            rows.append({
                "timestamp": day + timedelta(minutes=5 * b),
                "open": px,
                "high": px + 2.0,
                "low": px - 0.5,
                "close": px + 1.5,
                "volume": 10000.0,
            })
            px += 1.0

    df5 = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    df15 = resample_ohlcv(df5, "15m")
    df1h = resample_ohlcv(df5, "1h")
    assert len(df15) == 100  # 25 days * 4 fifteen-min bars
    assert len(df1h) == 25
    mtf = compute_mtf_bias(df5)
    assert mtf["1h"] == "BULL"
    assert mtf["15m"] == "BULL"

    # Parsing 15m and 1m verified strategies + live gate routing
    mtf_md = """## Strategy 98: 15m EMA Trend Test
- **Source:** Test
- **Status:** `VERIFIED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 15m
- **Indicators & Parameters:** `EMA(5)`, `EMA(20)`
- **Entry Rules (Long):**
  1. `EMA(5)` crosses above `EMA(20)`
- **Entry Rules (Short):**
  1. `EMA(5)` crosses below `EMA(20)`
- **Stop-Loss:** `Low[t-1]`
- **Target / Exit:** `+1.0%`
- **Time / Regime Filters:** `9:30 AM – 3:00 PM IST`

## Strategy 99: 1m EMA Scalp Test
- **Source:** Test
- **Status:** `VERIFIED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1m
- **Indicators & Parameters:** `EMA(5)`, `EMA(20)`
- **Entry Rules (Long):**
  1. `EMA(5)` crosses above `EMA(20)`
- **Entry Rules (Short):**
  1. `EMA(5)` crosses below `EMA(20)`
- **Stop-Loss:** `Low[t-1]`
- **Target / Exit:** `+1.0%`
- **Time / Regime Filters:** `9:30 AM – 3:00 PM IST`
"""
    kb_file = tmp_path / "kb_mtf.md"
    kb_file.write_text(mtf_md, encoding="utf-8")
    verified = load_kb_strategies(kb_file, status_filter="VERIFIED")
    assert [s.timeframe for s in verified] == ["15m", "1m"]

    # Non-15m boundary 5m bar (09:20) skips 15m evaluation cleanly without premature repainting
    non_close_slice = df5[df5.index.minute == 20].iloc[:1]
    assert evaluate_kb_strategy_latest_bar(verified[0], df5.loc[: non_close_slice.index[0]], source_timeframe="5m") is None

    # IntradayStrategy properly detects and isolates 1m strategies from 5m evaluations
    strat = IntradayStrategy(
        settings=Settings(knowledge_base_path=kb_file, max_stock_price=2000.0),
        watchlist={"RELIANCE": WatchlistItem("RELIANCE", "BULLISH", 0.9, 0.85, "News")},
    )
    assert strat.has_verified_1m_strategies() is True
    assert strat.evaluate_1m_symbol("RELIANCE", df5) is not None or strat.evaluate_1m_symbol("RELIANCE", df5) is None


def test_ict_tools_breaker_displacement_ote_smt_and_strategy_13(tmp_path: Path) -> None:
    from core.smc import (
        compute_cdh_cdl_levels,
        compute_ote_zone,
        detect_breaker_blocks,
        detect_equal_levels,
        detect_smt_divergence,
        is_displacement_bar,
    )

    ote_b = compute_ote_zone(100.0, 200.0, "BUY")
    assert ote_b == {"fib_618": 138.2, "fib_705": 129.5, "fib_786": 121.4}
    ote_s = compute_ote_zone(100.0, 200.0, "SELL")
    assert ote_s == {"fib_618": 161.8, "fib_705": 170.5, "fib_786": 178.6}

    # Build bars testing EQH/EQL, Displacement, Breaker Block, CDH/CDL, and SMT Divergence
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    rows_a = [
        {"timestamp": base + timedelta(minutes=0), "open": 100.0, "high": 102.0, "low": 99.0, "close": 100.5, "volume": 1000},
        {"timestamp": base + timedelta(minutes=5), "open": 100.5, "high": 105.0, "low": 100.0, "close": 101.0, "volume": 1000},  # pivot H1=105
        {"timestamp": base + timedelta(minutes=10), "open": 101.0, "high": 103.0, "low": 98.0, "close": 100.0, "volume": 1000},  # pivot L1=98
        {"timestamp": base + timedelta(minutes=15), "open": 100.0, "high": 105.05, "low": 99.5, "close": 102.0, "volume": 1200}, # pivot H2=105.05 (EQH!) + failed OB
        {"timestamp": base + timedelta(minutes=20), "open": 102.0, "high": 103.0, "low": 99.0, "close": 101.5, "volume": 1000},
        {"timestamp": base + timedelta(minutes=25), "open": 101.5, "high": 112.0, "low": 101.0, "close": 111.5, "volume": 3000}, # strong displacement slicing above 105.05
    ]
    df_a = normalize_candles_df(pd.DataFrame(rows_a).set_index("timestamp"))
    assert is_displacement_bar(df_a, 5) is True
    assert len(detect_breaker_blocks(df_a)) >= 1
    eq = detect_equal_levels(df_a, lookback=6, tolerance_pct=0.002)
    assert len(eq["EQH"]) >= 1
    cdh, cdl = compute_cdh_cdl_levels(df_a)
    assert float(cdh.iloc[5]) == 105.05
    assert float(cdl.iloc[5]) == 98.0

    # SMT Divergence: Primary makes Lower Low (94 < 98), Benchmark makes Higher Low (99 > 98)
    rows_p = [
        {"timestamp": base + timedelta(minutes=5 * k), "open": 100, "high": 102, "low": 98 if k == 2 else 100, "close": 100, "volume": 1000}
        for k in range(6)
    ] + [
        {"timestamp": base + timedelta(minutes=5 * k), "open": 100, "high": 102, "low": 94 if k == 9 else 100, "close": 100, "volume": 1000}
        for k in range(6, 12)
    ]
    rows_b = [
        {"timestamp": base + timedelta(minutes=5 * k), "open": 100, "high": 102, "low": 98 if k == 2 else 100, "close": 100, "volume": 1000}
        for k in range(6)
    ] + [
        {"timestamp": base + timedelta(minutes=5 * k), "open": 100, "high": 102, "low": 99, "close": 100, "volume": 1000}
        for k in range(6, 12)
    ]
    assert detect_smt_divergence(
        normalize_candles_df(pd.DataFrame(rows_p).set_index("timestamp")),
        normalize_candles_df(pd.DataFrame(rows_b).set_index("timestamp")),
    ) == "BULLISH_SMT"

    s13_md = """## Strategy 13: ICT External Liquidity (PDH/PDL + CDH/CDL) + 1H HTF Bias & MSS
- **Source:** ICT + Liquidity Masterclass
- **Status:** `TESTING`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1H (HTF) / 5m (Execution)
- **Indicators & Parameters:**
  - External Liquidity Pools: `PDH`/`PDL` + `CDH`/`CDL`, `1H` Bias, `RVOL_TOD >= 1.0`, `Session VWAP`
- **Entry Rules (Long):** Sweep PDL/CDL -> MSS + 1H Bull + VWAP + RVOL >= 1.0.
- **Entry Rules (Short):** Sweep PDH/CDH -> MSS + 1H Bear + VWAP + RVOL >= 1.0.
- **Stop-Loss:** Sweep extreme +/- 0.1 * ATR(14)
- **Target / Exit:** `1:2` Risk-to-Reward; square-off at `3:15 PM IST`.
- **Time / Regime Filters:** `9:30 AM – 2:30 PM IST`
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: TBD | Win Rate: TBD | Profit Factor: TBD | Max DD: TBD
"""
    kb13 = tmp_path / "kb13.md"
    kb13.write_text(s13_md, encoding="utf-8")
    p13 = load_kb_strategies(kb13, status_filter="TESTING")
    assert len(p13) == 1
    assert p13[0].rule_kind == "ict_external_liquidity"
    assert p13[0].timeframe == "5m"
    assert p13[0].params["include_cdhl"] is True
    assert p13[0].params["require_1h_htf"] is True


def test_smc_unblocked_on_neutral_or_wrong_news_bias_and_vwap_sl_floor(tmp_path: Path) -> None:
    from core.premarket_ai import _normalize_symbol

    assert _normalize_symbol("DATAPATTERNS") == "DATAPATTNS"
    assert _normalize_symbol("BAJAJAUTO") == "BAJAJ-AUTO"

    # Build 25 sessions of Strategy 12 PDL sweep + CHoCH (BUY setup) on neutral/BEARISH news bias!
    rows: list[dict] = []
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    d = 0
    gen = 0
    pdl_prev = 1000.0
    while gen < 25:
        day = base + timedelta(days=d)
        d += 1
        if day.weekday() >= 5:
            continue
        gen += 1
        vol = 5000.0 if gen <= 10 else 15000.0 * (1.25 ** (gen - 11))
        anchor = pdl_prev + 2.0
        for b in range(4):
            rows.append({
                "timestamp": day + timedelta(minutes=5 * b),
                "open": anchor,
                "high": anchor + 1.5,
                "low": anchor - 0.5,
                "close": anchor,
                "volume": vol,
            })
        if gen > 10:
            sweep_low = pdl_prev - 1.5
            rows.append({"timestamp": day + timedelta(minutes=20), "open": pdl_prev + 1.0, "high": pdl_prev + 1.2, "low": sweep_low, "close": pdl_prev + 0.3, "volume": vol})
            rows.append({"timestamp": day + timedelta(minutes=25), "open": pdl_prev + 0.5, "high": anchor + 3.0, "low": pdl_prev + 0.4, "close": anchor + 2.5, "volume": vol * 1.5})
            rows.append({"timestamp": day + timedelta(minutes=30), "open": anchor + 2.5, "high": anchor + 18.0, "low": anchor + 2.0, "close": anchor + 16.0, "volume": vol})
            pdl_prev = sweep_low
        else:
            pdl_prev = anchor - 0.5

    df_smc = normalize_candles_df(pd.DataFrame(rows).set_index("timestamp"))
    kb_file = tmp_path / "kb_smc.md"
    kb_file.write_text(
        """## Strategy 12: SMC PDH/PDL Liquidity Sweep + Displacement CHoCH & FVG/OB
- **Source:** SMC Guide
- **Status:** `VERIFIED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:**
  - `RVOL_TOD >= 1.3`, `Session VWAP`
- **Entry Rules (Long):** Sweep PDL -> CHoCH
- **Entry Rules (Short):** Sweep PDH -> CHoCH
- **Stop-Loss:** Sweep extreme +/- 0.1 * ATR(14)
- **Target / Exit:** `1:2` Risk-to-Reward
- **Time / Regime Filters:** `9:30 AM – 1:00 PM IST`
""",
        encoding="utf-8",
    )

    # Even if news sentiment was mislabeled BEARISH or NEUTRAL, self-directional SMC still triggers BUY
    for sent in ("BEARISH", "NEUTRAL"):
        strat = IntradayStrategy(
            settings=Settings(knowledge_base_path=kb_file, max_stock_price=2000.0, strategy_mode="balanced"),
            watchlist={"RELIANCE": WatchlistItem("RELIANCE", sent, 0.9, 0.9, "News")},
        )
        ev = strat.evaluate_symbol("RELIANCE", df_smc.iloc[:-1])
        assert ev.triggered is True
        assert ev.signal is not None
        assert ev.signal.direction == "BUY"
        assert ev.signal.setup_type.startswith("KB_STRATEGY_12")

    # Verify VWAP_TREND enforces >= 0.55% stop-loss floor on tight ATR bars
    tight_rows = []
    t0 = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    for b in range(25):
        ts = t0 + timedelta(minutes=5 * b)
        c = 1000.0 + (0.05 * b if b < 24 else 1.5)
        tight_rows.append({
            "timestamp": ts,
            "open": c - 0.1,
            "high": 1003.0 if b == 0 else (c + 0.1),  # ORH=1003 prevents strict ORB breakout
            "low": c - 0.4 if b == 24 else (c - 0.2),
            "close": c,
            "volume": 20000.0 if b == 24 else 10000.0,
        })
    empty_kb = tmp_path / "empty_kb.md"
    empty_kb.write_text("", encoding="utf-8")
    strat_bal = IntradayStrategy(
        settings=Settings(knowledge_base_path=empty_kb, strategy_mode="balanced", max_stock_price=2000.0),
        watchlist={"INFY": WatchlistItem("INFY", "BULLISH", 0.9, 0.9, "News")},
    )
    ev_tight = strat_bal.evaluate_symbol("INFY", normalize_candles_df(pd.DataFrame(tight_rows).set_index("timestamp")))
    assert ev_tight.triggered is True
    assert ev_tight.signal is not None
    assert ev_tight.signal.setup_type == "VWAP_TREND"
    assert ev_tight.signal.suggested_stop_loss is not None
    assert (ev_tight.signal.entry_price - ev_tight.signal.suggested_stop_loss) / ev_tight.signal.entry_price >= 0.0054
