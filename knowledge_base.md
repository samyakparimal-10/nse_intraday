# Daily Historical Knowledge Base (10-Year NSE Context)
- **Active Datasets (`core/daily_context.py`):**
  - `TATAMOTORS` / `TMPV` -> `knowledge_base/historical/TMPV_1d.csv` (`2016-12-12` to `2026-12-10`, `2,471` trading days; 10Y High `1179.00`, 10Y Low `63.50`, Latest Close `258.00`; auto-synced with live Shoonya `get_daily_price_series` into `data/historical/`)
  - `TMCV` -> `knowledge_base/historical/TMCV_1d.csv` (`2025-11-12` to `2026-12-10`, `267` trading days; Commercial Vehicles post-demerger; Latest Close `416.60`)
  - `HDFCBANK` -> `knowledge_base/historical/HDFCBANK_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `869.65`)
  - `ICICIBANK` -> `knowledge_base/historical/ICICIBANK_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `1674.70`)
  - `AXISBANK` -> `knowledge_base/historical/AXISBANK_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `1460.40`)
  - `BAJFINANCE` -> `knowledge_base/historical/BAJFINANCE_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `1096.10`)
  - `HOMEFIRST` -> `knowledge_base/historical/HOMEFIRST_1d.csv` (`2021-02-03` to `2026-12-11`, `1,447` trading days; Latest Close `927.60`)
  - `BSE` -> `knowledge_base/historical/BSE_1d.csv` (`2017-02-03` to `2026-12-11`, `2,434` trading days; Latest Close `4094.00`)
  - `DIXON` -> `knowledge_base/historical/DIXON_1d.csv` (`2017-09-18` to `2026-12-11`, `2,281` trading days; Latest Close `12501.00`)
  - `ADANIPORTS` -> `knowledge_base/historical/ADANIPORTS_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `1873.90`)
  - `CUMMINSIND` -> `knowledge_base/historical/CUMMINSIND_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `4266.50`)
  - `FORTIS` -> `knowledge_base/historical/FORTIS_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `873.40`)
  - `INDGN` -> `knowledge_base/historical/INDGN_1d.csv` (`2024-05-13` to `2026-12-11`, `641` trading days; Latest Close `688.85`)
  - `COFORGE` -> `knowledge_base/historical/COFORGE_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `2261.70`)
  - `GAIL` -> `knowledge_base/historical/GAIL_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `200.35`)
  - `CROMPTON` -> `knowledge_base/historical/CROMPTON_1d.csv` (`2016-12-12` to `2026-12-11`, `2,472` trading days; Latest Close `203.30`)
  - `JPL` -> `knowledge_base/historical/JPL_1d.csv` (`2026-10-28` to `2026-12-11`, `31` trading days; Jio Platforms Ltd; Latest Close `1392.80`)

---

## Strategy 01: Double Inverted Hammer Absorption Reversal
- **Source:** `video_20261207_171807.mp4` (@GAUTAMJHATREDAR)
- **Status:** `DISABLED_CANDLESTICK`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:** Pure Price Action (OHLC), ATR(14)
- **Entry Rules (Long):**
  1. **Prior Bearish Impulse:** At least 1 bearish candle (`Close < Open`) with cumulative drop `>= 1.25 * ATR(14)`.
  2. **2 Consecutive Inverted Hammers (`t-1` and `t`):**
     - Upper wick `>= 2.0 * abs(Close - Open)`
     - Lower wick `<= 0.35 * (High - Low)`
     - Base holding: `Close[t] >= Low[t-1]`
  3. **Trigger:** Enter Long on breakout above `max(High[t-1], High[t])` within the next 2 candles.
- **Entry Rules (Short):** None / Long-only
- **Stop-Loss:** `min(Low[t-1], Low[t]) - 0.5 * ATR(14)` (ATR cushion below pattern low)
- **Target / Exit:** `1:2` Risk-to-Reward, or compulsory square-off at `3:15 PM IST`
- **Time / Regime Filters:** `9:30 AM – 2:45 PM IST` only
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 32 | Win Rate: 46.9% | Profit Factor: 1.41 | Max DD: 2.48%



## Strategy 02: Fixed Range Volume Profile (FRVP) Fakeout Reversal
- **Source:** `video_1.mp4` ("7 Days 7 Trading Strategies – Day 4: Anish Singh Thakur" by @VIKASSONI_731)
- **Status:** `REJECTED`
- **Market:** NSE Equities (Intraday) *(Note: Demonstrated on XAU/USD in video)*
- **Timeframe:** 5m *(shown on chart)*
- **Indicators & Parameters:** Fixed Range Volume Profile (FRVP) — Value Area High (`VAH`) & Value Area Low (`VAL`) *(Exact anchor start/end timestamps for FRVP are `[MISSING IN VIDEO]`; Python backtest proxy: Previous Day's full session 9:15 AM – 3:30 PM IST, 70% Value Area)*
- **Entry Rules (Long):**
  1. **Breakdown (Fakeout):** Price breaks below `VAL` (`Low < VAL` or `Close < VAL`).
  2. **Re-entry Trigger:** Price reverses and crosses back above `VAL` (`Close[t] > VAL` after prior candle(s) traded below `VAL`).
  3. Enter Long at the close of the re-entry candle `t`.
- **Entry Rules (Short):**
  1. **Breakout (Fakeout):** Price breaks above `VAH` (`High > VAH` or `Close > VAH`).
  2. **Re-entry Trigger:** Price reverses and crosses back below `VAH` (`Close[t] < VAH` after prior candle(s) traded above `VAH`).
  3. Enter Short at the close of the re-entry candle `t`.
- **Stop-Loss:** `[EXACT FORMULA MISSING IN AUDIO]` *(Visually placed just beyond the fakeout extreme: `min(Low)` of the breakdown swing for Longs; `max(High)` of the breakout swing for Shorts)*
- **Target / Exit:** Fixed Risk-to-Reward between `1:2` (minimum) and `1:5` (maximum) *(visually also aligned with the opposite FRVP level `VAH`/`VAL`)*; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** None specified
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 1396 | Win Rate: 45.6% | Profit Factor: 1.00 | Max DD: 55.77%


## Strategy 03: 5m Break of Structure (BoS) + Fibonacci 0.70–0.79 OTE Retracement
- **Source:** `video_1.mp4` ("5 MIN STRATEGY" – King Crypto / `@KINGCRYPTOCALLS`)
- **Status:** `REJECTED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m
- **Indicators & Parameters:** Swing High / Swing Low pivot detector *(exact lookback `N` `[MISSING IN VIDEO]`; Python proxy: `N = 3` or `5` bars)*; Fibonacci Retracement (`0.0`, `0.70`, `0.79`, `1.0`)
- **Entry Rules (Long):**
  1. **Mark Swing High (`SH_prev`):** Identify a confirmed prior swing high.
  2. **Break of Structure (BoS):** Price breaks above `SH_prev` (`Close > SH_prev`).
  3. **Define Impulse & Fib Zone:** Anchor Fibonacci from the Swing Low (`SL`, the trough preceding the BoS) = `1.0` to the new post-BoS Swing High (`SH_new`) = `0.0`:
     - `Zone_Top = SH_new - 0.70 * (SH_new - SL)`
     - `Zone_Bottom = SH_new - 0.79 * (SH_new - SL)`
  4. **Trigger:** Wait for price to pull back into the `[Zone_Bottom, Zone_Top]` range (`Low <= Zone_Top` and `Close >= Zone_Bottom`). Enter Long *(exact limit-order vs. bullish-candle-close trigger `[MISSING IN VIDEO]`; visually shown entering on a bullish close inside/exiting the zone)*.
- **Entry Rules (Short):** None / Long-only *(Short setup deferred by creator to a separate video).*
- **Stop-Loss:** Below `Zone_Bottom` (`< Fib 0.79`) *(exact buffer `[MISSING IN VIDEO]`; visually placed between `0.79` and `1.0`, e.g., `Zone_Bottom - 0.25 * ATR(14)` or at `SL` (`1.0`))*.
- **Target / Exit:** Above `SH_new` (`> Fib 0.0`) *(exact extension level or fixed R:R `[MISSING IN VIDEO]`; visually > `1:3` R:R)*; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** None specified
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 667 | Win Rate: 27.9% | Profit Factor: 0.66 | Max DD: 45.85%


## Strategy 04: 9:20 AM BYR Momentum Breakout (Gap-Up + Supertrend + RSI)
- **Source:** It’s Boring. But It Works. | 9:20 AM Intraday Strategy for Beginners (http://www.youtube.com/watch?v=7_VhduccinA)
- **Status:** `DISABLED_NON_SMC`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m [00:05:42]
- **Indicators & Parameters:**
  - Supertrend on 5m *(exact ATR period & multiplier `[MISSING IN VIDEO]`; standard default: `(10, 3)`)*
  - RSI on 5m *(exact period `[MISSING IN VIDEO]`; standard default: `RSI(14)`)*
  - Volume SMA (`5-day` or `20-day` average volume) [00:06:05]
  - Daily % Price Change vs. Previous Day Close
- **Entry Rules (Long):**
  1. **Gap-Up / Price Change Filter (at 9:20 AM IST):** Current price is up between `+0.5%` and `+3.0%` vs. previous day's close (`0.5% <= (Close[9:20] - Prev_Close) / Prev_Close <= 3.0%`) [tuned from +1–4%].
  2. **Bullish Opening Candle:** First 5m candle closes green (`Close[9:20] > Open[9:20]`) [00:01:42].
  3. **Trend Filter:** 5m Close is above Supertrend (`Close > Supertrend`) [00:05:42].
  4. **Momentum Filter:** 5m RSI is above `55` (`RSI > 55`) [00:05:53].
  5. **Volume Filter:** Current volume exceeds the `20-period` average volume (`Volume > SMA(Volume, 20)`) [00:06:05].
  6. **Trigger:** Enter Long on confirmed 5m candle close above the 9:15–9:20 AM candle High (`Close > High[9:20]`).
- **Entry Rules (Short):** None / Long-only
- **Stop-Loss:** `Low[9:20]` (opening 5m candle low)
- **Target / Exit:** `1:2` Risk-to-Reward (`Entry + 2 * (Entry - Low[9:20])`), or compulsory square-off at `3:15 PM IST`.
- **Time / Regime Filters:** Screen and trigger setups strictly between `9:20 AM – 9:25 AM IST` [00:06:45]
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 59 | Win Rate: 55.9% | Profit Factor: 2.40 | Max DD: 4.83%


## Strategy 05: First 1H Candle Wick-Zone Rejection (1H/5m Multi-Timeframe)
- **Source:** Plan your whole trading day from just the first candle 🕯️ #shorts (http://www.youtube.com/watch?v=l-fCDKdvGdc)
- **Status:** `REJECTED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1H (zone setup) / 5m (execution) [00:00:10] [00:00:37]
- **Indicators & Parameters:**
  - Pure Price Action (OHLC)
  - First 1H Candle (`9:15 AM – 10:15 AM IST`) Wick Zones [00:00:16]:
    - `Upper_Box = [max(Open_1H, Close_1H), High_1H]`
    - `Lower_Box = [Low_1H, min(Open_1H, Close_1H)]`
    - *Long-Wick Exception:* If a wick is excessively long, replace the box with a single line at the wick extreme (`High_1H` or `Low_1H`) [00:00:32] *(exact length threshold `[MISSING IN VIDEO]`; Python proxy: `wick_length > 1.0 * ATR(14)`)*
  - Strong-Body Candle Filter: Exclude doji/indecision candles with small bodies and wicks on both sides [00:01:04] *(exact ratio `[MISSING IN VIDEO]`; Python proxy: `abs(Close - Open) / (High - Low) >= 0.60`)*
- **Entry Rules (Long):**
  1. Wait for the `9:15 AM – 10:15 AM IST` 1H candle to close and mark `Lower_Box` [00:00:27].
  2. On the `5m` chart, wait for price to reach `Lower_Box` (`Low[t-1] <= min(Open_1H, Close_1H)`) [00:00:37].
  3. **Signal Candle (`t-1`):** A strong-body green 5m candle forms at `Lower_Box` (`Close[t-1] > Open[t-1]` and passes Strong-Body filter) [00:01:10].
  4. **Confirmation Candle (`t`):** The immediately following 5m candle closes above the Signal Candle (`Close[t] > High[t-1]` or `Close[t] > Close[t-1]` — *exact High vs. Close rule `[MISSING IN VIDEO]`*) [00:01:10].
  5. Enter Long at the close of candle `t`.
- **Entry Rules (Short):**
  1. Wait for the `9:15 AM – 10:15 AM IST` 1H candle to close and mark `Upper_Box` [00:00:16].
  2. On the `5m` chart, wait for price to reach `Upper_Box` (`High[t-1] >= max(Open_1H, Close_1H)`) [00:00:42].
  3. **Signal Candle (`t-1`):** A strong-body red 5m candle forms at `Upper_Box` (`Close[t-1] < Open[t-1]` and passes Strong-Body filter) [00:00:42].
  4. **Confirmation Candle (`t`):** The immediately following 5m candle closes below the Signal Candle (`Close[t] < Low[t-1]` or `Close[t] < Close[t-1]` — *exact Low vs. Close rule `[MISSING IN VIDEO]`*) [00:00:53].
  5. Enter Short at the close of candle `t`.
- **Stop-Loss:** Slightly outside the respective 1H wick box (`Low_1H - buffer` for Long; `High_1H + buffer` for Short) [00:00:53] *(exact buffer `[MISSING IN VIDEO]`; Python proxy: `0.1 * ATR(14)` or `0.05%`)*.
- **Target / Exit:** Minimum `1:2` Risk-to-Reward (`Entry ± 2.0 * abs(Entry - SL)`) [00:00:59]; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** No entries before `10:15 AM IST` (must wait for the first 1H candle to close) [00:00:10].
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 1600 | Win Rate: 34.8% | Profit Factor: 0.64 | Max DD: 156.13%

## Strategy 06: Bullish Flag Pattern Breakout
- **Source:** Intraday Trading Tactics: My Top 5 Strategies Revealed (http://www.youtube.com/watch?v=k22dBXDk980)
- **Status:** `REJECTED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m [00:02:21]
- **Indicators & Parameters:** Pure Price Action (OHLC) — Prior Bullish Impulse ("Pole") + Downward-Sloping Consolidation Channel ("Flag") [00:02:29] *(exact mathematical pole height, bar count, and channel slope `[MISSING IN VIDEO]`; video references an external Chartink/screener.in Daily Bull Flag screener [00:04:35])*
- **Entry Rules (Long):**
  1. **Bullish Impulse:** Stock displays a strong prior upward move [00:01:53].
  2. **Consolidation Phase:** Price retraces into a tight, downward-sloping consolidation channel [00:02:59].
  3. **Breakout Trigger:** Enter Long when price breaks out above the upper boundary of the consolidation zone [00:03:49] *(exact candle-close vs. tick-breakout trigger `[MISSING IN VIDEO]`)*.
- **Entry Rules (Short):** None / Long-only
- **Stop-Loss:** Just below the low of the consolidation zone (`Consolidation_Low - buffer`, e.g., `0.50`–`0.60` INR below round numbers to avoid SL hunting) [00:04:59], typically `0.5%` to `0.6%` (up to `1.0%`) from entry [00:05:29].
- **Target / Exit:** Minimum `1:1` Risk-to-Reward; standard fixed target of `+1.0%` (up to `+1.2%`–`+1.5%`) from entry [00:05:21]; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** High-momentum / trending day [00:05:43] *(exact volatility/momentum filter formula and IST window `[MISSING IN VIDEO]`)*.
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 58 | Win Rate: 37.9% | Profit Factor: 0.72 | Max DD: 10.76%

## Strategy 07: 5 EMA / 20 EMA Intraday Crossover
- **Source:** Intraday Trading Tactics: My Top 5 Strategies Revealed (http://www.youtube.com/watch?v=k22dBXDk980)
- **Status:** `REJECTED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m *(inherited intraday chart context; exact timeframe not re-stated verbally)*
- **Indicators & Parameters:** `EMA(5)`, `EMA(20)` [00:06:42]; optional Volume and Support/Resistance confirmation [00:08:39] *(exact Volume/S&R formulas `[MISSING IN VIDEO]`)*
- **Entry Rules (Long):**
  1. `EMA(5)` crosses above `EMA(20)` (`EMA5[t-1] <= EMA20[t-1]` and `EMA5[t] > EMA20[t]`) [00:07:12].
  2. Enter Long on the breakout/crossover confirmation candle [00:07:29].
- **Entry Rules (Short):**
  1. `EMA(5)` crosses below `EMA(20)` (`EMA5[t-1] >= EMA20[t-1]` and `EMA5[t] < EMA20[t]`) [00:06:24].
  2. Enter Short on the breakdown/crossover confirmation candle.
- **Stop-Loss:** Low of the previous candle (`Low[t-1]` for Long; `High[t-1]` for Short), typically `0.5%` to `0.6%` (up to `1.0%`) from entry [00:07:59].
- **Target / Exit:** Fixed `+1.0%` to `+1.2%` from entry (`-1.0%` to `-1.2%` for Short) [00:08:12]; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** None specified
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 3080 | Win Rate: 31.6% | Profit Factor: 0.76 | Max DD: 189.32%


## Strategy 08: Previous Range Breakout (PRB — Previous Day High/Low)
- **Source:** Intraday Trading Tactics: My Top 5 Strategies Revealed (http://www.youtube.com/watch?v=k22dBXDk980)
- **Status:** `REJECTED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1D (range levels) / 5m (execution) [00:10:29]
- **Indicators & Parameters:** Pure Price Action — Previous Day High (`PDH`) and Previous Day Low (`PDL`) [00:10:29]; building Volume noted as confirmation [00:12:18] *(exact Volume threshold `[MISSING IN VIDEO]`)*
- **Entry Rules (Long):**
  1. Mark `PDH` and `PDL` from the previous daily candle [00:10:29].
  2. Enter Long when intraday price breaks above `PDH` (`Close > PDH` or `High > PDH` — *exact close vs. tick trigger `[MISSING IN VIDEO]`*) [00:10:49].
- **Entry Rules (Short):**
  1. Mark `PDH` and `PDL` from the previous daily candle [00:10:29].
  2. Enter Short when intraday price breaks below `PDL` (`Close < PDL` or `Low < PDL` — *exact close vs. tick trigger `[MISSING IN VIDEO]`*) [00:10:54].
- **Stop-Loss:** Just below the previous candle's low (`Low[t-1]`) for Longs, or just above `High[t-1]` for Shorts (approx. `0.4%` in the example) [00:11:40].
- **Target / Exit:** `1:1.5` to `1:2` Risk-to-Reward (e.g., `0.6%` to `0.8%` on a `0.4%` SL) [00:11:51]; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** Avoid first 15 minutes (`9:15 AM – 9:30 AM IST`) and last 30 minutes (`3:00 PM – 3:30 PM IST`) → active window `9:30 AM – 3:00 PM IST` [00:12:28].
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 1684 | Win Rate: 37.6% | Profit Factor: 0.70 | Max DD: 134.88%

## Strategy 09: Opening Range Breakout (ORB — 15m / 30m)
- **Source:** Intraday Trading Tactics: My Top 5 Strategies Revealed (http://www.youtube.com/watch?v=k22dBXDk980)
- **Status:** `DISABLED_NON_SMC`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m execution on 15m Opening Range [00:12:52]
- **Indicators & Parameters:** Opening Range High/Low (`ORH`, `ORL`, first 15m `9:15–9:30 AM IST`), Session `VWAP`, Volume SMA (`Volume >= 1.2 * SMA(Volume, 20)`), and Opening Gap alignment (`Gap >= 0.4%` for Longs / `<= -0.4%` for Shorts) [tuned from raw ORB]
- **Entry Rules (Long):**
  1. Opening `Gap >= +0.4%` above previous session's close and `ORH`/`ORL` marked across `9:15 AM – 9:30 AM IST`.
  2. Price breaks above `ORH` (`Close[t] > ORH` after `Close[t-1] <= ORH`) while `Close > VWAP` and `Volume >= 1.2 * SMA(Volume, 20)`.
- **Entry Rules (Short):**
  1. Opening `Gap <= -0.4%` below previous session's close and `ORH`/`ORL` marked across `9:15 AM – 9:30 AM IST`.
  2. Price breaks below `ORL` (`Close[t] < ORL` after `Close[t-1] >= ORL`) while `Close < VWAP` and `Volume >= 1.2 * SMA(Volume, 20)`.
- **Stop-Loss:** `0.8%` from entry [tuned from `0.5%` to clear intraday noise wicks].
- **Target / Exit:** `1.6%` from entry (`1:2` Risk-to-Reward); max 1 setup/day per stock; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** `9:30 AM – 12:30 PM IST` morning momentum window only.
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 59 | Win Rate: 54.2% | Profit Factor: 1.59 | Max DD: 3.29%


## Strategy 10: NR7 + Previous Range Breakout (Narrow Range 7 + PRB)
- **Source:** Intraday Trading Tactics: My Top 5 Strategies Revealed (http://www.youtube.com/watch?v=k22dBXDk980)
- **Status:** `REJECTED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1D (NR7 filter & PDH/PDL) / 5m (execution) [00:15:39]
- **Indicators & Parameters:**
  - Daily Candle Range: `Range[d] = High[d] - Low[d]`
  - NR7 Filter: Yesterday's daily range is the narrowest of the last 7 trading days (`Range[d-1] == min(Range[d-7 : d-1])`) [00:15:47]
  - Previous Day High (`PDH`) and Previous Day Low (`PDL`) [00:16:10]
- **Entry Rules (Long):**
  1. **Pre-Market Universe Filter:** Stock satisfies the `NR7` condition on the daily chart [00:15:19].
  2. Mark `PDH` and `PDL` [00:16:10].
  3. Enter Long when intraday price breaks above `PDH` (`Close > PDH` or `High > PDH`) [00:16:10].
- **Entry Rules (Short):**
  1. **Pre-Market Universe Filter:** Stock satisfies the `NR7` condition on the daily chart [00:15:19].
  2. Mark `PDH` and `PDL` [00:16:10].
  3. Enter Short when intraday price breaks below `PDL` (`Close < PDL` or `Low < PDL`) [00:16:16].
- **Stop-Loss:** Inherits PRB (Strategy 08) rules — just below previous candle low (`Low[t-1]`) for Longs or above `High[t-1]` for Shorts (`~0.4%` proxy) [00:16:22].
- **Target / Exit:** Inherits PRB (Strategy 08) rules — `1:1.5` to `1:2` Risk-to-Reward; intraday square-off at `3:15 PM IST` [00:16:22].
- **Time / Regime Filters:** Inherits PRB (Strategy 08) window — `9:30 AM – 3:00 PM IST` (avoid first 15m and last 30m).
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 282 | Win Rate: 33.7% | Profit Factor: 0.57 | Max DD: 34.31%


## Strategy 11: Volume-Shock (RVOL Screener) + ORB/VWAP Price Action Probability Model
- **Source:** Custom NSE Institutional Relative Volume & Price Action Probability Scanner
- **Status:** `DISABLED_NON_SMC`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 5m execution on 15m Opening Range + Time-of-Day RVOL Screener
- **Indicators & Parameters:**
  - Time-of-Day Relative Volume: `RVOL_TOD >= 1.5` (cumulative intraday volume vs 10-day same-time average)
  - 5m Bar Volume Expansion: `Vol_5m >= 1.2x SMA(Volume, 20)`
  - Session `VWAP`, 15m Opening Range (`ORH`, `ORL`), Opening Gap alignment, `EMA(20)`, `Supertrend(10,3)`, Candle Body & Close-in-Range ratio
  - Calibrated Win Probability Gate: `Probability >= 55%` (20%–90% calibrated score; >=70% denotes High Conviction)
- **Entry Rules (Long):**
  1. **Screener Filter:** Stock passes `RVOL_TOD >= 1.5` and `Vol_5m >= 1.2x SMA(Volume, 20)`.
  2. **Price Action Trigger:** Bullish 5m close breaks above `ORH` (`Close > ORH`, `Close > Open`) while holding `Close > VWAP`.
  3. **Probability Gate:** Computed confluence `Probability >= 55%`.
- **Entry Rules (Short):**
  1. **Screener Filter:** Stock passes `RVOL_TOD >= 1.5` and `Vol_5m >= 1.2x SMA(Volume, 20)`.
  2. **Price Action Trigger:** Bearish 5m close breaks below `ORL` (`Close < ORL`, `Close < Open`) while holding `Close < VWAP`.
  3. **Probability Gate:** Computed confluence `Probability >= 55%`.
- **Stop-Loss:** `0.8%` from entry (clears 5m opening noise wicks).
- **Target / Exit:** `1.6%` from entry (`1:2` Risk-to-Reward); max 1 setup/day per stock; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** `9:30 AM – 11:30 AM IST` morning institutional momentum window.
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 110 | Win Rate: 50.9% | Profit Factor: 1.53 | Max DD: 5.45%


## Strategy 12: SMC PDH/PDL Liquidity Sweep + Displacement CHoCH & FVG/OB (1H HTF Aligned)
- **Source:** Smart Money Concepts (SMC) Mastery & ULTIMATE SMC Guide (Adapted for NSE Intraday)
- **Status:** `VERIFIED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1H (HTF Institutional Bias) / 5m (Execution)
- **Indicators & Parameters:**
  - Higher-Timeframe Narrative: `1H Close vs EMA(10)` (strictly closed prior 1H candle bias)
  - Major Daily Liquidity Pools: Previous Day High (`BSL = PDH`) & Previous Day Low (`SSL = PDL`)
  - Institutional Volume Filter: `RVOL_TOD >= 1.3` (cumulative intraday volume vs 10-day same-time baseline)
  - Structural Confirmation: `CHoCH` break of 4-bar internal swing (`max_sweep_age = 5` bars), `Session VWAP` alignment, plus automated `FVG` & `Order Block` zone detection (`core/smc.py`)
- **Entry Rules (Long):**
  1. `1H` HTF Bias is Bullish (`Close_1H > EMA10_1H`).
  2. **Sell-Side Liquidity Sweep (`SSL`):** Price wicks below `PDL` and closes back inside (`Low[s] < PDL <= Close[s]`).
  3. **Displacement `CHoCH`:** Within `1–5` bars without breaking `Low[s]`, a bullish candle closes above the 4-bar pre-sweep high while `Close > VWAP` and `RVOL_TOD >= 1.3`.
- **Entry Rules (Short):**
  1. `1H` HTF Bias is Bearish (`Close_1H < EMA10_1H`).
  2. **Buy-Side Liquidity Sweep (`BSL`):** Price wicks above `PDH` and closes back inside (`High[s] > PDH >= Close[s]`).
  3. **Displacement `CHoCH`:** Within `1–5` bars without breaking `High[s]`, a bearish candle closes below the 4-bar pre-sweep low while `Close < VWAP` and `RVOL_TOD >= 1.3`.
- **Stop-Loss:** Sweep wick extreme `± 0.1 * ATR(14)` (`0.40%–1.2%` structural risk bound).
- **Target / Exit:** `1:2` Risk-to-Reward (`opposing liquidity`); max 1 setup/day per stock; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** `9:30 AM – 2:30 PM IST` NSE active institutional liquidity window.
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 9 | Win Rate: 77.8% | Profit Factor: 3.48 | Max DD: 1.52%


## Strategy 13: ICT External Liquidity (PDH/PDL + CDH/CDL) + 1H HTF Bias & MSS
- **Source:** SMC + ICT + Price Action Master Guide & Liquidity Masterclass
- **Status:** `VERIFIED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1H (HTF Institutional Bias) / 5m (Execution)
- **Indicators & Parameters:**
  - Higher-Timeframe Narrative: `1H Close vs EMA(10)` (strictly closed prior 1H candle bias)
  - External Liquidity Pools: Previous Day High/Low (`PDH`/`PDL`) + Current Day High/Low (`CDH`/`CDL`)
  - Market Structure Shift (`MSS`), `Session VWAP`, `RVOL_TOD >= 1.0`, plus ICT `Breaker Block`, `Displacement`, `OTE (0.618–0.786)`, & `FVG/OB` tools (`core/smc.py`)
- **Entry Rules (Long):**
  1. `1H` HTF Bias is Bullish (`Close_1H > EMA10_1H`).
  2. Price sweeps Sell-Side Liquidity below `PDL` or `CDL` and closes back inside (`Low[s] < SSL <= Close[s]`).
  3. Bullish `MSS` closes above the 4-bar pre-sweep high while `Close > VWAP` and `RVOL_TOD >= 1.0`.
- **Entry Rules (Short):**
  1. `1H` HTF Bias is Bearish (`Close_1H < EMA10_1H`).
  2. Price sweeps Buy-Side Liquidity above `PDH` or `CDH` and closes back inside (`High[s] > BSL >= Close[s]`).
  3. Bearish `MSS` closes below the 4-bar pre-sweep low while `Close < VWAP` and `RVOL_TOD >= 1.0`.
- **Stop-Loss:** Sweep wick extreme `± 0.1 * ATR(14)` (`0.2%–1.2%` structural risk bound).
- **Target / Exit:** `1:2` Risk-to-Reward (`opposing liquidity`); max 1 setup/day per stock; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** `9:30 AM – 2:30 PM IST` NSE active liquidity window.
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 31 | Win Rate: 67.7% | Profit Factor: 4.37 | Max DD: 0.90%


## Strategy 14: SMC Equal High/Low (EQH/EQL) Liquidity Sweep + OB/FVG & 1H HTF Rejection
- **Source:** SMC + ICT + Price Action Master Guide & Liquidity Masterclass
- **Status:** `VERIFIED`
- **Market:** NSE Equities (Intraday)
- **Timeframe:** 1H (HTF Institutional Bias) / 5m (Execution)
- **Indicators & Parameters:**
  - Equal High/Low Liquidity Pools (`EQH` / `EQL`, 22-bar lookback, `0.12%` tolerance)
  - Higher-Timeframe Narrative: `1H Close vs EMA(10)` (strictly closed prior 1H candle bias)
  - Institutional Imbalance & Volume: Unmitigated `Order Block` or `FVG` (`core/smc.py`), `Session VWAP`, `RVOL_TOD >= 1.2`, strong rejection candle body (`>= 50%` range)
- **Entry Rules (Long):**
  1. `1H` HTF Bias is Bullish (`Close_1H > EMA10_1H`).
  2. Previous 5m candle sweeps Equal Lows (`Low[t-1] < EQL <= Close[t-1]`).
  3. Current strong bullish 5m candle breaks `High[t-1]` while `Close > VWAP`, `RVOL_TOD >= 1.2`, and recent `Order Block` or `FVG` supports the move.
- **Entry Rules (Short):**
  1. `1H` HTF Bias is Bearish (`Close_1H < EMA10_1H`).
  2. Previous 5m candle sweeps Equal Highs (`High[t-1] > EQH >= Close[t-1]`).
  3. Current strong bearish 5m candle breaks `Low[t-1]` while `Close < VWAP`, `RVOL_TOD >= 1.2`, and recent `Order Block` or `FVG` confirms supply.
- **Stop-Loss:** Sweep wick extreme `± 0.1 * ATR(14)` (`0.45%–1.2%` structural risk bound).
- **Target / Exit:** `1:2` Risk-to-Reward (`opposing liquidity`); max 1 setup/day per stock; intraday square-off at `3:15 PM IST`.
- **Time / Regime Filters:** `9:45 AM – 2:30 PM IST` NSE intraday liquidity window.
- **Backtest Result (NSE 5m, after 0.08% costs):**
  - Trades: 90 | Win Rate: 52.2% | Profit Factor: 1.72 | OOS PF: 1.30 (OOS WR: 50.0%) | Stress 2x PF: 1.30



