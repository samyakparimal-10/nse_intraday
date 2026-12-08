# NSE Intraday AI Helper (Shoonya OAuth + Cloud LLM + Azure for Students)

## Core Rules
- **Market:** Indian Equities (NSE) ONLY. No indices, no F&O.
- **Mode:** Read-only analysis, signal generation, and accuracy ("trueness") tracking. **NEVER place, modify, or execute live orders.**
- **Zero-Mac-Load:** No local LLMs (no Ollama). Use free cloud LLM APIs (Gemini API Free Tier or Groq) for text/news analysis.
- **Deployment Target:** Develop locally on macOS; deploy to **Azure for Students** (Ubuntu Linux VM — `B1s` / `B2pts v2` / `B2ats v2`, 750 free hours/month) or **Railway** as fallback.

## Tech Stack
- **Broker Data Feed:** Shoonya Official OAuth 2.0 Python SDK (`Shoonya-API-OAuth-Python/Shoonya_API_OAuth`) — REST (`api.shoonya.com`) + live WebSocket feed.
- **Pre-Market AI Brain:** `feedparser` (RSS news) + `youtube-transcript-api` + Gemini/Groq API (sentiment scoring & catalyst summaries).
- **Strategy & Math:** `pandas`, `numpy` (1m/5m candle aggregation, VWAP, 15m Opening Range Breakout, EMA, ATR, Volume spikes).
- **Trueness Tracker:** `sqlite3` (`data/signals.db`).
- **Alerts:** Telegram Bot API (`requests`).

## Folder Structure
```text
nse-intraday-ai/
├── config/
│   ├── settings.py          # Market hours (9:15-15:15 IST), risk rules (1:2 RR), env vars
│   └── sources.json         # Curated RSS feeds & finance YouTube channel IDs
├── data/
│   └── signals.db           # SQLite DB for logged signals & win-rate tracking
├── core/
│   ├── shoonya_auth.py      # Shoonya OAuth 2.0 login & daily access token manager
│   ├── shoonya_feed.py      # WebSocket live tick streamer + 1m/5m OHLCV candle builder
│   ├── premarket_ai.py      # 8:45 AM runner: RSS + YouTube + Gemini/Groq -> Top 15 stocks
│   ├── strategy.py          # Intraday setups (ORB, VWAP bounce, Volume confirmation)
│   ├── risk_manager.py      # Entry, Stop-Loss (1.5x ATR), Target (1:2 RR), deduping
│   ├── tracker.py           # Logs OPEN signals & auto-marks TARGET_HIT / SL_HIT / EXPIRED
│   └── notifier.py          # Sends formatted trade cards & EOD scorecard to Telegram
├── deploy/
│   ├── nse-bot.service      # systemd unit file for Azure Ubuntu VM
│   └── Procfile             # Optional fallback for Railway deployment
├── main.py                  # Orchestrator (Pre-market -> Live WebSocket -> EOD Report)
├── .env.example             # SHOONYA_UID, SHOONYA_API_KEY, SHOONYA_SECRET_KEY, GEMINI_API_KEY, TELEGRAM_BOT_TOKEN
├── .gitignore               # Ignore .env, cred.yml, data/, __pycache__/, .venv/
└── requirements.txt