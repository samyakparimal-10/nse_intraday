"""Unified read/write storage backend supporting local SQLite and PostgreSQL (DATABASE_URL).

Locally, uses SQLite at `data/signals.db` with zero extra setup.
On Render Free Web Services (ephemeral local filesystem), setting `DATABASE_URL`
(e.g., Neon or Supabase free PostgreSQL) persists all signals, P&L history,
dedup state, and daily Shoonya OAuth tokens across container restarts/sleep.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import IST

logger = logging.getLogger(__name__)

_DB_LOCKS: dict[str, threading.RLock] = {}
_DB_LOCKS_GUARD = threading.Lock()


def is_postgres_url(url: str | None) -> bool:
    """Return True if URL points to a PostgreSQL instance."""
    if not url:
        return False
    norm = url.strip().lower()
    return norm.startswith("postgres://") or norm.startswith("postgresql://")


def _normalize_pg_url(url: str) -> str:
    stripped = url.strip()
    if stripped.startswith("postgres://"):
        return "postgresql://" + stripped[len("postgres://") :]
    return stripped


def _get_lock(key: str) -> threading.RLock:
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DB_LOCKS[key] = lock
        return lock


class SignalDatabase:
    """Dual SQLite / PostgreSQL store for signals and lightweight bot KV state."""

    def __init__(
        self,
        db_path: str | Path = Path("data/signals.db"),
        database_url: str = "",
    ) -> None:
        self.db_path = Path(db_path)
        self.database_url = (database_url or "").strip()
        self.is_postgres = is_postgres_url(self.database_url)
        self._ph = "%s" if self.is_postgres else "?"
        self._lock = _get_lock(
            self.database_url if self.is_postgres else str(self.db_path.resolve())
        )

    def _connect_sqlite(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _connect_postgres(self) -> Any:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(_normalize_pg_url(self.database_url), row_factory=dict_row)

    def _row_to_dict(self, row: Any) -> dict[str, Any]:
        if isinstance(row, dict):
            return dict(row)
        return {k: row[k] for k in row.keys()}

    def init_schema(self) -> None:
        """Create `signals` and `bot_kv_state` tables if missing."""
        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS signals (
                                id SERIAL PRIMARY KEY,
                                symbol TEXT NOT NULL,
                                direction TEXT NOT NULL,
                                date_ist TEXT NOT NULL,
                                signal_time_ist TEXT NOT NULL,
                                entry_price DOUBLE PRECISION NOT NULL,
                                stop_loss DOUBLE PRECISION NOT NULL,
                                target_price DOUBLE PRECISION NOT NULL,
                                risk_per_share DOUBLE PRECISION NOT NULL,
                                reward_per_share DOUBLE PRECISION NOT NULL,
                                atr DOUBLE PRECISION NOT NULL,
                                vwap DOUBLE PRECISION NOT NULL,
                                orb_high DOUBLE PRECISION NOT NULL,
                                volume_ratio DOUBLE PRECISION NOT NULL,
                                premarket_score DOUBLE PRECISION NOT NULL,
                                catalyst TEXT NOT NULL,
                                status TEXT NOT NULL DEFAULT 'OPEN',
                                exit_price DOUBLE PRECISION,
                                exit_time_ist TEXT,
                                pnl_per_share DOUBLE PRECISION,
                                r_multiple DOUBLE PRECISION,
                                simulated_qty INTEGER NOT NULL DEFAULT 1,
                                simulated_pnl DOUBLE PRECISION,
                                setup_type TEXT NOT NULL DEFAULT 'ORB_BREAKOUT',
                                created_at_ist TEXT NOT NULL
                            )
                            """
                        )
                        cur.execute(
                            "ALTER TABLE signals DROP CONSTRAINT IF EXISTS signals_symbol_date_ist_key"
                        )
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_signals_sym_date ON signals (symbol, date_ist)"
                        )
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS bot_kv_state (
                                key TEXT PRIMARY KEY,
                                value_json TEXT NOT NULL,
                                updated_at_ist TEXT NOT NULL
                            )
                            """
                        )
                    conn.commit()
                return

            with self._connect_sqlite() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS signals (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        direction TEXT NOT NULL,
                        date_ist TEXT NOT NULL,
                        signal_time_ist TEXT NOT NULL,
                        entry_price REAL NOT NULL,
                        stop_loss REAL NOT NULL,
                        target_price REAL NOT NULL,
                        risk_per_share REAL NOT NULL,
                        reward_per_share REAL NOT NULL,
                        atr REAL NOT NULL,
                        vwap REAL NOT NULL,
                        orb_high REAL NOT NULL,
                        volume_ratio REAL NOT NULL,
                        premarket_score REAL NOT NULL,
                        catalyst TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'OPEN',
                        exit_price REAL,
                        exit_time_ist TEXT,
                        pnl_per_share REAL,
                        r_multiple REAL,
                        simulated_qty INTEGER NOT NULL DEFAULT 1,
                        simulated_pnl REAL,
                        setup_type TEXT NOT NULL DEFAULT 'ORB_BREAKOUT',
                        created_at_ist TEXT NOT NULL
                    )
                    """
                )
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(signals)").fetchall()}
                if "setup_type" not in cols:
                    conn.execute(
                        "ALTER TABLE signals ADD COLUMN setup_type TEXT NOT NULL DEFAULT 'ORB_BREAKOUT'"
                    )
                ddl_row = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='signals'"
                ).fetchone()
                if ddl_row and ddl_row[0] and "UNIQUE" in ddl_row[0].upper():
                    conn.execute("ALTER TABLE signals RENAME TO signals_legacy_unique")
                    conn.execute(
                        """
                        CREATE TABLE signals (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            symbol TEXT NOT NULL,
                            direction TEXT NOT NULL,
                            date_ist TEXT NOT NULL,
                            signal_time_ist TEXT NOT NULL,
                            entry_price REAL NOT NULL,
                            stop_loss REAL NOT NULL,
                            target_price REAL NOT NULL,
                            risk_per_share REAL NOT NULL,
                            reward_per_share REAL NOT NULL,
                            atr REAL NOT NULL,
                            vwap REAL NOT NULL,
                            orb_high REAL NOT NULL,
                            volume_ratio REAL NOT NULL,
                            premarket_score REAL NOT NULL,
                            catalyst TEXT NOT NULL,
                            status TEXT NOT NULL DEFAULT 'OPEN',
                            exit_price REAL,
                            exit_time_ist TEXT,
                            pnl_per_share REAL,
                            r_multiple REAL,
                            simulated_qty INTEGER NOT NULL DEFAULT 1,
                            simulated_pnl REAL,
                            setup_type TEXT NOT NULL DEFAULT 'ORB_BREAKOUT',
                            created_at_ist TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        INSERT INTO signals (
                            id, symbol, direction, date_ist, signal_time_ist,
                            entry_price, stop_loss, target_price,
                            risk_per_share, reward_per_share, atr, vwap, orb_high,
                            volume_ratio, premarket_score, catalyst, status,
                            exit_price, exit_time_ist, pnl_per_share, r_multiple,
                            simulated_qty, simulated_pnl, setup_type, created_at_ist
                        )
                        SELECT
                            id, symbol, direction, date_ist, signal_time_ist,
                            entry_price, stop_loss, target_price,
                            risk_per_share, reward_per_share, atr, vwap, orb_high,
                            volume_ratio, premarket_score, catalyst, status,
                            exit_price, exit_time_ist, pnl_per_share, r_multiple,
                            simulated_qty, simulated_pnl, setup_type, created_at_ist
                        FROM signals_legacy_unique
                        """
                    )
                    conn.execute("DROP TABLE signals_legacy_unique")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_signals_sym_date ON signals (symbol, date_ist)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS bot_kv_state (
                        key TEXT PRIMARY KEY,
                        value_json TEXT NOT NULL,
                        updated_at_ist TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    def exists_signals_table(self) -> bool:
        """Return True if the target database exists and contains `signals`."""
        if not self.is_postgres and not self.db_path.exists():
            return False
        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute(
                        "SELECT to_regclass('public.signals') AS tbl"
                    )
                    row = cur.fetchone()
                    return bool(row and row.get("tbl"))
            with self._connect_sqlite() as conn:
                row = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='signals'"
                ).fetchone()
                return row is not None

    def insert_signal(self, values: tuple[Any, ...]) -> dict[str, Any] | None:
        """Insert a signal row, returning None on unique (symbol, date_ist) conflict."""
        ph = self._ph
        placeholders = ", ".join([ph] * 19)
        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute(
                        f"""
                        INSERT INTO signals (
                            symbol, direction, date_ist, signal_time_ist,
                            entry_price, stop_loss, target_price,
                            risk_per_share, reward_per_share,
                            atr, vwap, orb_high, volume_ratio,
                            premarket_score, catalyst, status,
                            simulated_qty, setup_type, created_at_ist
                        ) VALUES ({placeholders})
                        RETURNING *
                        """,
                        values,
                    )
                    row = cur.fetchone()
                    conn.commit()
                    return self._row_to_dict(row) if row else None

            with self._connect_sqlite() as conn:
                try:
                    cur = conn.execute(
                        f"""
                        INSERT INTO signals (
                            symbol, direction, date_ist, signal_time_ist,
                            entry_price, stop_loss, target_price,
                            risk_per_share, reward_per_share,
                            atr, vwap, orb_high, volume_ratio,
                            premarket_score, catalyst, status,
                            simulated_qty, setup_type, created_at_ist
                        ) VALUES ({placeholders})
                        """,
                        values,
                    )
                    conn.commit()
                    row = conn.execute(
                        "SELECT * FROM signals WHERE id = ?",
                        (cur.lastrowid,),
                    ).fetchone()
                    return self._row_to_dict(row) if row else None
                except sqlite3.IntegrityError:
                    return None

    def update_signal_stop_loss(
        self,
        signal_id: int,
        stop_loss: float,
    ) -> dict[str, Any]:
        """Persist updated stop-loss (e.g. breakeven lock or trailing stop) on an OPEN signal."""
        ph = self._ph
        sql = f"UPDATE signals SET stop_loss = {ph} WHERE id = {ph}"
        params = (stop_loss, signal_id)

        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute(sql, params)
                    cur.execute("SELECT * FROM signals WHERE id = %s", (signal_id,))
                    row = cur.fetchone()
                    conn.commit()
                    return self._row_to_dict(row)

            with self._connect_sqlite() as conn:
                conn.execute(sql, params)
                conn.commit()
                row = conn.execute("SELECT * FROM signals WHERE id = ?", (signal_id,)).fetchone()
                return self._row_to_dict(row)

    def update_signal_close(
        self,
        signal_id: int,
        status: str,
        exit_price: float,
        exit_time_ist: str,
        pnl_per_share: float,
        r_multiple: float,
        simulated_pnl: float,
    ) -> dict[str, Any]:
        """Update closed signal outcome columns and return updated row dict."""
        ph = self._ph
        sql = f"""
            UPDATE signals
            SET status = {ph}, exit_price = {ph}, exit_time_ist = {ph},
                pnl_per_share = {ph}, r_multiple = {ph}, simulated_pnl = {ph}
            WHERE id = {ph}
        """
        params = (status, exit_price, exit_time_ist, pnl_per_share, r_multiple, simulated_pnl, signal_id)

        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute(sql, params)
                    cur.execute("SELECT * FROM signals WHERE id = %s", (signal_id,))
                    row = cur.fetchone()
                    conn.commit()
                    return self._row_to_dict(row)

            with self._connect_sqlite() as conn:
                conn.execute(sql, params)
                conn.commit()
                row = conn.execute("SELECT * FROM signals WHERE id = ?", (signal_id,)).fetchone()
                return self._row_to_dict(row)

    def fetch_signals(
        self,
        status: str | None = None,
        date_ist: str | None = None,
        symbol: str | None = None,
        order_desc: bool = False,
    ) -> list[dict[str, Any]]:
        """Query rows from signals with optional filters."""
        if not self.exists_signals_table():
            return []

        clauses: list[str] = []
        params: list[Any] = []
        ph = self._ph
        if status is not None:
            clauses.append(f"status = {ph}")
            params.append(status)
        if date_ist is not None:
            clauses.append(f"date_ist = {ph}")
            params.append(date_ist)
        if symbol is not None:
            clauses.append(f"symbol = {ph}")
            params.append(symbol)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = "ORDER BY date_ist DESC, id DESC" if order_desc else "ORDER BY id"
        sql = f"SELECT * FROM signals {where_sql} {order_sql}"

        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute(sql, tuple(params))
                    return [self._row_to_dict(r) for r in cur.fetchall()]

            with self._connect_sqlite() as conn:
                rows = conn.execute(sql, tuple(params)).fetchall()
                return [self._row_to_dict(r) for r in rows]

    def fetch_symbol_date_pairs(self) -> list[tuple[str, str]]:
        """Return all (symbol, date_ist) pairs for dedup hydration."""
        if not self.exists_signals_table():
            return []
        sql = "SELECT symbol, date_ist FROM signals"
        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute(sql)
                    return [(str(r["symbol"]), str(r["date_ist"])) for r in cur.fetchall()]
            with self._connect_sqlite() as conn:
                return [(str(r[0]), str(r[1])) for r in conn.execute(sql).fetchall()]

    def save_kv(self, key: str, value_json: str) -> None:
        """Persist JSON state blob (e.g. daily Shoonya OAuth token) in bot_kv_state."""
        now_str = datetime.now(IST).isoformat(timespec="seconds")
        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO bot_kv_state (key, value_json, updated_at_ist)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (key) DO UPDATE
                        SET value_json = EXCLUDED.value_json,
                            updated_at_ist = EXCLUDED.updated_at_ist
                        """,
                        (key, value_json, now_str),
                    )
                    conn.commit()
                return

            with self._connect_sqlite() as conn:
                conn.execute(
                    """
                    INSERT INTO bot_kv_state (key, value_json, updated_at_ist)
                    VALUES (?, ?, ?)
                    ON CONFLICT (key) DO UPDATE
                    SET value_json = excluded.value_json,
                        updated_at_ist = excluded.updated_at_ist
                    """,
                    (key, value_json, now_str),
                )
                conn.commit()

    def load_kv(self, key: str) -> str | None:
        """Load JSON state blob by key from bot_kv_state."""
        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute(
                        "SELECT to_regclass('public.bot_kv_state') AS tbl"
                    )
                    tbl = cur.fetchone()
                    if not (tbl and tbl.get("tbl")):
                        return None
                    cur.execute("SELECT value_json FROM bot_kv_state WHERE key = %s", (key,))
                    row = cur.fetchone()
                    return str(row["value_json"]) if row else None

            if not self.db_path.exists():
                return None
            with self._connect_sqlite() as conn:
                exists = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='bot_kv_state'"
                ).fetchone()
                if not exists:
                    return None
                row = conn.execute(
                    "SELECT value_json FROM bot_kv_state WHERE key = ?", (key,)
                ).fetchone()
                return str(row["value_json"]) if row else None

    def delete_kv(self, key: str) -> None:
        """Delete a key from bot_kv_state."""
        with self._lock:
            if self.is_postgres:
                with self._connect_postgres() as conn, conn.cursor() as cur:
                    cur.execute("DELETE FROM bot_kv_state WHERE key = %s", (key,))
                    conn.commit()
                return

            if not self.db_path.exists():
                return
            with self._connect_sqlite() as conn:
                exists = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='bot_kv_state'"
                ).fetchone()
                if exists:
                    conn.execute("DELETE FROM bot_kv_state WHERE key = ?", (key,))
                    conn.commit()


def resolve_database_url(
    explicit_path: str | Path | None = None,
    settings: Any = None,
) -> str:
    """Use Postgres DATABASE_URL unless caller explicitly passed a custom SQLite path."""
    if explicit_path is not None:
        return ""
    if settings is not None and getattr(settings, "database_url", ""):
        return str(settings.database_url).strip()
    return os.getenv("DATABASE_URL", "").strip()
