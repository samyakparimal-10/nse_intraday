## Strategy 01: Double Inverted Hammer Absorption Reversal
- **Source:** `video_20261207_171807.mp4` (@GAUTAMJHATREDAR)
- **Status:** `VERIFIED`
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
- **Status:** `VERIFIED`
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