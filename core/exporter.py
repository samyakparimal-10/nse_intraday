"""Daily P&L & Trade Ledger Exporter (CSV for Excel / Apple Numbers / Google Sheets).

Reads data/signals.db directly and generates unified reports:
  - data/reports/daily_pnl.csv      (per-day summary + cumulative P&L)
  - data/reports/trades_history.csv (per-trade ledger using stored qty & P&L)
"""

from __future__ import annotations

import csv
import io
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from config.settings import Settings
from core.db import SignalDatabase, resolve_database_url

logger = logging.getLogger(__name__)

DEFAULT_REPORTS_DIR = Path("data/reports")

TRADES_CSV_COLUMNS = [
    "id",
    "date_ist",
    "signal_time_ist",
    "symbol",
    "direction",
    "setup_type",
    "status",
    "entry_price",
    "stop_loss",
    "target_price",
    "exit_price",
    "exit_time_ist",
    "pnl_per_share",
    "r_multiple",
    "qty",
    "net_pnl",
    "vwap",
    "orb_high",
    "volume_ratio",
    "atr",
    "premarket_score",
    "catalyst",
]

DAILY_CSV_COLUMNS = [
    "date_ist",
    "total_signals",
    "target_hits",
    "sl_hits",
    "expired",
    "still_open",
    "win_rate_pct",
    "avg_rr",
    "daily_pnl",
    "cumulative_pnl",
]


def load_all_signals(
    db_path: str | Path | None = None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Load all rows from SQLite or PostgreSQL signals table using stored qty and net_pnl."""
    eff_path = Path(db_path) if db_path is not None else Path("data/signals.db")
    eff_url = database_url if database_url is not None else resolve_database_url(explicit_path=db_path)
    db = SignalDatabase(db_path=eff_path, database_url=eff_url)
    rows = db.fetch_signals(order_desc=True)
    if not rows:
        return []

    result: list[dict[str, Any]] = []
    for row in rows:
        entry = float(row["entry_price"])
        pnl_ps = float(row["pnl_per_share"]) if row["pnl_per_share"] is not None else None
        qty = int(row["simulated_qty"])
        net_pnl = (
            round(float(row["simulated_pnl"]), 2)
            if row["simulated_pnl"] is not None
            else 0.0
        )
        setup_type = str(row.get("setup_type") or "ORB_BREAKOUT")

        result.append(
            {
                "id": int(row["id"]),
                "date_ist": str(row["date_ist"]),
                "signal_time_ist": str(row["signal_time_ist"]),
                "symbol": str(row["symbol"]),
                "direction": str(row["direction"]),
                "setup_type": setup_type,
                "status": str(row["status"]),
                "entry_price": round(entry, 2),
                "stop_loss": round(float(row["stop_loss"]), 2),
                "target_price": round(float(row["target_price"]), 2),
                "exit_price": round(float(row["exit_price"]), 2)
                if row["exit_price"] is not None
                else None,
                "exit_time_ist": str(row["exit_time_ist"])
                if row["exit_time_ist"] is not None
                else "",
                "pnl_per_share": round(pnl_ps, 2) if pnl_ps is not None else None,
                "r_multiple": round(float(row["r_multiple"]), 2)
                if row["r_multiple"] is not None
                else None,
                "qty": qty,
                "net_pnl": net_pnl,
                "vwap": round(float(row["vwap"]), 2),
                "orb_high": round(float(row["orb_high"]), 2),
                "volume_ratio": round(float(row["volume_ratio"]), 2),
                "atr": round(float(row["atr"]), 2),
                "premarket_score": round(float(row["premarket_score"]), 2),
                "catalyst": str(row["catalyst"]),
            }
        )
    return result


def compute_daily_summaries(signals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-day statistics + cumulative P&L (ordered newest date first)."""
    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sig in signals:
        by_date[sig["date_ist"]].append(sig)

    chronological: list[dict[str, Any]] = []
    cum_pnl = 0.0

    for date_str in sorted(by_date.keys()):
        day_sigs = by_date[date_str]
        target_hits = sum(1 for s in day_sigs if s["status"] == "TARGET_HIT")
        trail_profits = sum(1 for s in day_sigs if s["status"] == "TRAIL_PROFIT")
        sl_hits = sum(1 for s in day_sigs if s["status"] == "SL_HIT")
        expired = sum(1 for s in day_sigs if s["status"] == "EXPIRED")
        still_open = sum(1 for s in day_sigs if s["status"] == "OPEN")

        decided = target_hits + trail_profits + sl_hits
        win_rate = round(((target_hits + trail_profits) / decided) * 100.0, 2) if decided > 0 else 0.0

        resolved = [s for s in day_sigs if s["status"] != "OPEN" and s["r_multiple"] is not None]
        avg_rr = (
            round(sum(float(s["r_multiple"]) for s in resolved) / len(resolved), 2)
            if resolved
            else 0.0
        )
        daily_pnl = round(sum(float(s["net_pnl"]) for s in resolved), 2)
        cum_pnl = round(cum_pnl + daily_pnl, 2)

        chronological.append(
            {
                "date_ist": date_str,
                "total_signals": len(day_sigs),
                "target_hits": target_hits,
                "sl_hits": sl_hits,
                "expired": expired,
                "still_open": still_open,
                "win_rate_pct": win_rate,
                "avg_rr": avg_rr,
                "daily_pnl": daily_pnl,
                "cumulative_pnl": cum_pnl,
            }
        )

    chronological.reverse()
    return chronological


def render_csv_bytes(rows: list[dict[str, Any]], columns: list[str]) -> bytes:
    """Render rows as UTF-8 with BOM CSV bytes for clean Excel & Numbers import."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})
    return buf.getvalue().encode("utf-8-sig")


def export_all_reports(
    db_path: str | Path | None = None,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    database_url: str | None = None,
) -> dict[str, Path]:
    """Write daily_pnl.csv and trades_history.csv from signals storage."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    signals = load_all_signals(db_path=db_path, database_url=database_url)
    daily = compute_daily_summaries(signals)

    daily_path = out_dir / "daily_pnl.csv"
    trades_path = out_dir / "trades_history.csv"

    daily_path.write_bytes(render_csv_bytes(daily, DAILY_CSV_COLUMNS))
    trades_path.write_bytes(render_csv_bytes(signals, TRADES_CSV_COLUMNS))

    logger.info(
        "Exported %d daily row(s) -> %s and %d trade(s) -> %s.",
        len(daily),
        daily_path,
        len(signals),
        trades_path,
    )
    return {"daily_pnl": daily_path, "trades_history": trades_path}


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = Settings.from_env()
    paths = export_all_reports(
        db_path=settings.signals_db_path,
        database_url=settings.database_url,
    )
    for name, path in paths.items():
        print(f"Exported {name}: {path}")


if __name__ == "__main__":
    _main()
