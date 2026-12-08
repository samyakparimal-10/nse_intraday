# Render Free Deployment Guide (Zero Credit Card)

Deploy **NSE Intraday AI Helper** (`dashboard.py` + live `main.py` Start/Stop controls) completely free on **Render** with persistent **Neon PostgreSQL** storage (no credit card required for either service).

---

## Step 1 — Create Free Persistent PostgreSQL (Neon, ~2 mins)

Render Free Web Services wipe local files when sleeping/restarting, so your P&L and Shoonya daily token are saved in **Neon Free Postgres**:

1. Go to https://neon.tech and sign up free with GitHub (**no credit card required**).
2. Create a project (e.g., `nse-intraday-ai`, region **Singapore** for low India latency).
3. Copy the **Connection String** (looks like `postgresql://user:pass@ep-xxx.aws.neon.tech/neondb?sslmode=require`).

---

## Step 2 — Push Repo & Deploy to Render Free (~3 mins)

1. Push this repository to a **private GitHub repo** (keep `.env` out of Git — `.gitignore` already excludes `.env` and `data/`).
2. Sign up at https://dashboard.render.com with GitHub (**no credit card needed for Free Web Service**).
3. Click **New + → Blueprint** (uses [render.yaml](render.yaml) automatically) or **New + → Web Service** pointing to your repo:
   - **Runtime:** Python 3
   - **Plan:** Free
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python dashboard.py`
   - **Health Check Path:** `/health`
4. Add these **Environment Variables** in Render:
   - `DATABASE_URL` = your Neon `postgresql://...` URI
   - `DASHBOARD_PIN` = a secret PIN/password to lock your public dashboard
   - `SHOONYA_UID`, `SHOONYA_API_KEY`, `SHOONYA_SECRET_KEY`
   - `GEMINI_API_KEY` and/or `GROQ_API_KEY`
   - `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
   - `MIN_STOCK_PRICE=0`, `MAX_STOCK_PRICE=2000`, `MAX_CAPITAL_PER_TRADE=2000`, `INTRADAY_LEVERAGE=5`, `STOCK_STALE_MINUTES=60`
5. Deploy! Once live, open `https://<your-app>.onrender.com` and unlock with your `DASHBOARD_PIN`.

---

## Step 3 — Optional External Keep-Alive (Recommended for Reliable Market Hours)

While the bot is running, `dashboard.py` automatically pings your `RENDER_EXTERNAL_URL/health` every 4 minutes between `08:40` and `15:35 IST` (Mon–Fri), then stops pinging overnight to save your 750 free hours/month.

For extra reliability against Render router idle detection, you can also add a **free monitor** at https://uptimerobot.com or https://cron-job.org hitting `https://<your-app>.onrender.com/health` every **5–10 minutes**.

---

## Step 4 — Your 15-Second Morning Phone Routine (`~9:00 AM IST`)

1. Open `https://<your-app>.onrender.com` on your phone browser and enter your `DASHBOARD_PIN`.
2. Tap **🔑 Shoonya Login → 1. Open Shoonya OAuth** and log in with OTP/TOTP.
   - *(Tip: If you update Shoonya Developer Portal's Redirect URL to `https://<your-app>.onrender.com/shoonya/callback`, it logs in automatically and redirects back! Otherwise, simply copy the browser redirect URL `http://127.0.0.1:8080/callback?code=...`, paste it into box 2, and tap **Connect Today**.)*
3. Select **Balanced Mode** (or **Strict ORB Mode**) and tap **▶ Start Bot**.
4. Lock your phone — the bot runs pre-market research, live `5m` signals, 1-hour auto stock rotation, Telegram alerts, and the `3:30 PM` EOD scorecard on Render, saving all trades into Neon PostgreSQL!
