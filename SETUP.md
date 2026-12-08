# Setup Guide — NSE Intraday AI Helper

First-time installation and configuration guide so anyone on your team can run the project locally.

> **Important Scope:** This tool is **strictly read-only** for NSE Cash Equities (`-EQ`). It generates live analysis, Telegram trade cards, and paper-trading P&L reports—it **never** places or modifies broker orders.

---

## 1. Prerequisites

1. **Python 3.11+** (tested on Python 3.13)
2. **Finvasia Shoonya Account + Developer API App**
   - Required for live WebSocket market data (`1m`/`5m` candles) and historical `5m` backtest candles.
   - Set your Shoonya OAuth Redirect URL to `http://127.0.0.1:8080/callback`.
3. **At least one AI API key** (used only for Pre-Market news/YouTube analysis):
   - **Gemini API Key** (`GEMINI_API_KEY`) and/or **Groq API Key** (`GROQ_API_KEY`).
4. **Telegram Bot + Chat ID** *(optional for offline tests, required for live alerts)*
   - Create a bot via `@BotFather` to get `TELEGRAM_BOT_TOKEN`.
   - Get your `TELEGRAM_CHAT_ID` (for example via `https://api.telegram.org/bot<TOKEN>/getUpdates` after messaging your bot).

---

## 2. Clone & Install Dependencies

### macOS / Linux
```bash
git clone <your-repo-url>
cd nse-intraday-ai

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)
```powershell
git clone <your-repo-url>
cd nse-intraday-ai

py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

*(Note: Every command in `HOW_TO_RUN.md` can be run directly with `.venv/bin/python` on Mac/Linux or `.venv\Scripts\python.exe` on Windows even without activating the virtual environment.)*

---

## 3. Configure `.env`

Copy the example environment file and fill in your own keys (**never** commit `.env` to Git — it is already in `.gitignore`):

```bash
cp .env.example .env
```

Edit `.env`:

```ini
# --- 1. Shoonya OAuth 2.0 Credentials (Required for Live Feed & Candle Download) ---
SHOONYA_UID=your_shoonya_login_user_id
SHOONYA_API_KEY=your_client_id_from_shoonya_portal
SHOONYA_SECRET_KEY=your_secret_code_from_shoonya_portal

# --- 2. Pre-Market AI Brain (Provide at least one) ---
GEMINI_API_KEY=your_gemini_api_key
# GROQ_API_KEY=your_groq_api_key
# GEMINI_MODEL=gemini-3.8-flash
# GROQ_MODEL=openai/gpt-oss-120b

# --- 3. Telegram Alerts (Required for Live Notifications) ---
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
TELEGRAM_CHAT_ID=your_telegram_chat_id

# --- 4. Capital, Price Filter & 5x Intraday Leverage ---
MIN_STOCK_PRICE=0
MAX_STOCK_PRICE=2000
MAX_CAPITAL_PER_TRADE=2000
INTRADAY_LEVERAGE=5
```

### What the Capital & Price Variables Mean
- `MIN_STOCK_PRICE=0` & `MAX_STOCK_PRICE=2000`: Filters out stocks trading above ₹2,000 per share (`0` disables a bound).
- `MAX_CAPITAL_PER_TRADE=2000` & `INTRADAY_LEVERAGE=5`: Uses **₹10,000 buying power** (`₹2,000 × 5`) per trade to size share quantity (`qty = int((capital * leverage) // entry_price)`) and track paper P&L in SQLite and Telegram trade cards.

---

## 4. Verify Installation (Offline Test + Simulation)

Run these two checks before opening the market feed:

```bash
# 1. Run all unit & integration tests (should pass 100%)
.venv/bin/python -m pytest -v

# 2. Run an end-to-end offline simulation (safe on weekends; sends no Telegram messages)
.venv/bin/python main.py --simulate
```

---

## 5. Test Shoonya OAuth Login (Trading Hours / Before First Live Run)

Shoonya issues a **daily** access token cached at `data/shoonya_token.json`:

```bash
.venv/bin/python -m core.shoonya_auth
```

1. Your browser opens Shoonya's OAuth login page.
2. Log in with your Shoonya credentials/OTP.
3. After redirecting, copy the `code=...` parameter (or the whole redirect URL) and paste it into the terminal prompt.
4. Confirm you see `Session valid: True` and resolved NSE `-EQ` equity tokens.

---

## 6. Project Layout Overview

| Path | Purpose |
|---|---|
| `main.py` | Main orchestrator (Pre-Market AI -> Shoonya Feed -> Strategy -> Risk -> Tracker -> Telegram) |
| `dashboard.py` | Local web dashboard server (`http://127.0.0.1:8000`) & CSV exporter |
| `config/settings.py` | Market hours (IST), strategy & 5x leverage defaults, env loading |
| `config/sources.json` | RSS & YouTube channels monitored by the Pre-Market AI Brain |
| `core/premarket_ai.py` | Phase 2 RSS/YouTube sentiment analysis -> `data/watchlist_today.json` |
| `core/strategy.py` | Live `5m` strategy engine (ORB/VWAP + any `VERIFIED` entries in `knowledge_base.md`) |
| `core/risk_manager.py` | Stop-loss, `1:2` target calculation, and 1-alert-per-stock-per-day deduping |
| `core/tracker.py` | SQLite trade lifecycle tracker (`data/signals.db`) & `3:30 PM` accuracy report |
| `core/exporter.py` | Exports `data/reports/daily_pnl.csv` & `data/reports/trades_history.csv` |
| `core/silent_tester.py` | Non-blocking Nifty 50 historical backtester for strategies in `knowledge_base.md` |
| `knowledge_base.md` | Strategy library (`VERIFIED`, `NEEDS_TUNING`, `REJECTED`, `TESTING`) |
| `web/dashboard.html` | Interactive Bento-style daily P&L dashboard UI |
