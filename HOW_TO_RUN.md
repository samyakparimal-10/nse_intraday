# How to Run — Daily Operations Guide

Complete daily workflow for running the **NSE Intraday AI Helper**, viewing the **P&L Dashboard**, and safely testing new strategies from `knowledge_base.md`.

*(If you haven't installed dependencies or configured `.env` yet, complete [SETUP.md](SETUP.md) first.)*

---

## 1. Daily Market Workflow (Monday–Friday, IST)

### Step A — Start the Live Bot (Terminal 1)
Run this around **9:00 AM – 9:30 AM IST** (or any time during market hours `09:15–15:15 IST`):

```bash
# macOS (keeps your Mac awake while the bot is running)
caffeinate -i .venv/bin/python main.py --run-now

# Standard Mac/Linux (or Windows: .\.venv\Scripts\python.exe main.py --run-now)
.venv/bin/python main.py --run-now
```

**What happens automatically when `--run-now` starts:**
1. **Silent Background Tester:** If any strategy in `knowledge_base.md` has `Status: TESTING`, `core/silent_tester.py` tests it silently on a background thread without blocking live signals or sending Telegram alerts.
2. **Fresh Pre-Market AI Watchlist + Reserve Pool (No Stale Cache):** Always fetches fresh RSS + YouTube news at startup (no stale watchlist caching), builds your top directional watchlist (`BULLISH` / `BEARISH`), saves remaining researched stocks in `reserve_pool`, and sends the morning summary to Telegram.
3. **Shoonya Login & Warm-Up:** Reuses today's cached token (`data/shoonya_token.json`) or opens OAuth login, resolves NSE `-EQ` tokens, filters stocks within `MIN_STOCK_PRICE`–`MAX_STOCK_PRICE` (`₹0–₹2,000`), backfills any filtered-out slots from `reserve_pool`, and downloads recent `5m` bars.
4. **Opening Levels Overview:** Sends a startup levels snapshot to Telegram once the WebSocket stream connects.
5. **Live Monitoring (`09:30–15:15 IST`) + 1-Hour Auto-Rotation:**
   - Evaluates closed `5m` candles for every stock in `data/watchlist_today.json` using the core ORB/VWAP confluence strategy + any `VERIFIED` strategies in `knowledge_base.md`.
   - **1-Hour No-Signal Rotation (`STOCK_STALE_MINUTES=60`):** If any active stock has generated **zero signals after 60 minutes** of live market watching (`09:30+`), automatically swaps it live on the WebSocket with the next eligible stock from `reserve_pool` matching your `₹0–₹2,000` price filter and sends a rotation notice to Telegram.
   - Sends clean Telegram Trade Cards with Entry, Stop-Loss, Target, and **5x Intraday Qty**.
   - Watches every closed `1m`/`5m` candle for `TARGET_HIT` or `SL_HIT` and sends instant outcome alerts.
6. **End of Day (`15:15–15:30 IST`):** Marks any open intraday signals `EXPIRED`, exports updated CSV reports, and sends your daily **EOD Scorecard** (Win Rate, Avg R:R, Net Paper P&L) to Telegram.

---

### Useful `main.py` Flags

| Command / Flag | Description |
|---|---|
| `python main.py --run-now` | Immediate live session until `15:15 IST` (or `Ctrl+C` to pause safely) |
| `python main.py --run-now --exclude-previous` | Force a brand-new stock shortlist excluding symbols from the prior watchlist |
| `python main.py --run-now --use-cached-watchlist` | Opt in to reusing an existing `data/watchlist_today.json` instead of fresh research |
| `python main.py --run-now --mode balanced` | Adds `VWAP + EMA20` trend continuation entries in addition to `ORB` |
| `python main.py --run-now --pulse-minutes 30` | Sends a Telegram Market Pulse status snapshot every 30 minutes |
| `python main.py --run-now --max-price 2000` | Override max stock share price (`0` disables price cap) |
| `python main.py` | Continuous daemon scheduler (waits daily for `08:45` premarket & `09:10` feed) |
| `python main.py --simulate` | Offline end-to-end simulation test (add `--send-telegram` to test Telegram delivery) |

---

## 2. Open the Daily P&L Dashboard & Excel CSVs (Terminal 2)

You can run the dashboard anytime (during market hours, after market close, or on weekends):

```bash
.venv/bin/python dashboard.py --open
```

- Opens **`http://127.0.0.1:8000`** in your browser *(note: port `8000` is intentionally separate from Shoonya's `8080` OAuth callback)*.
- **Click any date** in the **Trading Days** sidebar or any row in the **Daily P&L** table to inspect that exact day's trades, win rate, equity curve, and net P&L.
- Use the **Download Daily CSV** / **Download Trades CSV** buttons (or read directly from disk):
  - `data/reports/daily_pnl.csv`
  - `data/reports/trades_history.csv`

*(Optional dashboard flags: `--port 8001` or `--host 0.0.0.0`.)*

To regenerate CSV reports manually without launching the web server:
```bash
.venv/bin/python -m core.exporter
```

---

## 3. Testing New Strategies Offline (`knowledge_base.md`)

You can backtest new candidate strategies against **49 cached Nifty 50 stocks** in `data/historical/` without touching the live bot or sending Telegram messages.

1. Add a new `## Strategy XX: ...` section to `knowledge_base.md` with `- **Status:** \`TESTING\``.
2. Run the standalone silent tester:
   ```bash
   .venv/bin/python core/silent_tester.py
   ```
3. `core/silent_tester.py` deducts `0.08%` per trade for NSE costs/slippage and assigns one of three statuses automatically:
   - **`VERIFIED`**: `Trades >= 30`, `Profit Factor >= 1.25`, and `Win Rate >= 40%`. Automatically enabled for live alerts in `core/strategy.py` (for watchlist stocks).
   - **`NEEDS_TUNING`**: `Trades < 30` or `Profit Factor` between `1.05` and `1.24` (or `Win Rate < 40%` with `PF >= 1.05`). Saved in `knowledge_base.md` with metrics for later parameter tuning; does not send live alerts.
   - **`REJECTED`**: `Trades >= 30` **and** `Profit Factor < 1.05`. Marked `REJECTED` and logged as a 1-line summary in `rejected_log.csv`.

*(If you ever want to refresh or clear the offline `5m` cache, run `.venv/bin/python core/silent_tester.py --no-cache` during an active Shoonya session.)*

---

## 4. Running Tests Before Making Changes

Whenever you or a teammate modify any code, run the full test suite first:

```bash
.venv/bin/python -m pytest -v
```

---

## 5. Quick Troubleshooting

- **Shoonya asks to login again:** Tokens expire daily at midnight IST; complete the browser OAuth flow when prompted, or run `.venv/bin/python -m core.shoonya_auth` before market open.
- **No stocks matched price filter:** Check your watchlist prices or override `--max-price` (`0` disables filtering) in `main.py` / `.env`.
- **Telegram cards not arriving:** Verify `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` and test with `.venv/bin/python main.py --simulate --send-telegram`.
- **Mac went to sleep mid-day:** Launch `main.py` with `caffeinate -i .venv/bin/python main.py --run-now` so WebSocket ticks stay uninterrupted until `15:30 IST`.
