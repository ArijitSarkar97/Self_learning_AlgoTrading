"""SQLite database wrapper with WAL mode for safe concurrent access."""

import sqlite3
import json
from pathlib import Path
from contextlib import contextmanager
from typing import Generator, Optional

import pandas as pd

from config.settings import DB_PATH
from config.logging_config import get_logger

logger = get_logger(__name__)

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def _get_raw_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    """Create all tables if they don't exist."""
    schema = _SCHEMA_PATH.read_text(encoding="utf-8")
    with _get_raw_connection() as conn:
        conn.executescript(schema)
    logger.info("Database initialised at %s", DB_PATH)


@contextmanager
def get_connection() -> Generator[sqlite3.Connection, None, None]:
    conn = _get_raw_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── raw_prices ──────────────────────────────────────────────────────────────

def upsert_prices(df: pd.DataFrame, ticker: str, interval: str) -> int:
    """
    Insert OHLCV rows from a DataFrame. Skips duplicates (UNIQUE constraint).
    Returns the number of rows inserted.
    """
    from datetime import datetime as dt
    fetched_at = dt.now().isoformat()
    rows = [
        (
            ticker,
            str(row["datetime"]),
            float(row["open"]),
            float(row["high"]),
            float(row["low"]),
            float(row["close"]),
            int(row["volume"]),
            interval,
            fetched_at,
        )
        for _, row in df.iterrows()
    ]
    sql = """
        INSERT OR IGNORE INTO raw_prices
            (ticker, datetime, open, high, low, close, volume, interval, fetched_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with get_connection() as conn:
        conn.executemany(sql, rows)
        inserted = conn.execute("SELECT changes()").fetchone()[0]
    logger.debug("Upserted %d price rows for %s [%s]", inserted, ticker, interval)
    return inserted


def get_prices(ticker: str, interval: str, limit: Optional[int] = None) -> pd.DataFrame:
    """Return OHLCV DataFrame sorted ascending by datetime."""
    sql = """
        SELECT datetime, open, high, low, close, volume
        FROM raw_prices
        WHERE ticker = ? AND interval = ?
        ORDER BY datetime ASC
    """
    params: list = [ticker, interval]
    if limit:
        sql += " LIMIT ?"
        params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    if not rows:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df["datetime"])

    # Deduplicate daily/weekly data — multiple sources may store the same
    # trading day with different timestamps (yfinance: 00:00 UTC, Fyers: 05:30 IST).
    # Keep the latest entry per date (most recently fetched = most accurate).
    if interval in ("1d", "D", "1w", "W", "1wk", "1M"):
        df["_date"] = df["datetime"].dt.date
        df = df.drop_duplicates(subset="_date", keep="last").drop(columns="_date")
        df = df.reset_index(drop=True)

    return df


# ── engineered_features ─────────────────────────────────────────────────────

def upsert_features(df: pd.DataFrame, ticker: str, interval: str) -> int:
    """Insert engineered feature rows. Skips duplicates."""
    from datetime import datetime as dt
    created_at = dt.now().isoformat()

    feature_cols = [
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_mid", "bb_lower",
        "ema_9", "ema_21", "ema_50",
        "vwap", "atr_14", "volume_ratio",
        "mom_3", "mom_5", "mom_10",
    ]

    rows = []
    for _, row in df.iterrows():
        vals = [row.get(c) for c in feature_cols]
        rows.append((ticker, str(row["datetime"]), interval, *vals, created_at))

    placeholders = ", ".join(["?"] * (3 + len(feature_cols) + 1))
    col_names = ", ".join(feature_cols)
    sql = f"""
        INSERT OR IGNORE INTO engineered_features
            (ticker, datetime, interval, {col_names}, created_at)
        VALUES ({placeholders})
    """
    with get_connection() as conn:
        conn.executemany(sql, rows)
        inserted = conn.execute("SELECT changes()").fetchone()[0]
    logger.debug("Upserted %d feature rows for %s [%s]", inserted, ticker, interval)
    return inserted


def get_features(ticker: str, interval: str, limit: Optional[int] = None) -> pd.DataFrame:
    """Return feature DataFrame sorted ascending."""
    sql = """
        SELECT *
        FROM engineered_features
        WHERE ticker = ? AND interval = ?
        ORDER BY datetime ASC
    """
    params: list = [ticker, interval]
    if limit:
        sql += " LIMIT ?"
        params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=list(rows[0].keys()))
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


# ── signals ─────────────────────────────────────────────────────────────────

def insert_signal(
    ticker: str,
    interval: str,
    signal: str,
    confidence: float,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    position_size_pct: float,
    model_version: dict,
    rationale: dict,
) -> int:
    from datetime import datetime as dt
    sql = """
        INSERT INTO signals
            (ticker, datetime_generated, interval, signal, confidence,
             entry_price, stop_loss, take_profit, position_size_pct,
             model_version, rationale_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with get_connection() as conn:
        cur = conn.execute(sql, (
            ticker,
            dt.now().isoformat(),
            interval,
            signal,
            confidence,
            entry_price,
            stop_loss,
            take_profit,
            position_size_pct,
            json.dumps(model_version),
            json.dumps(rationale),
        ))
        return cur.lastrowid


def get_open_signals(ticker: Optional[str] = None) -> list[dict]:
    """Return signals not yet resolved in performance_log."""
    sql = """
        SELECT s.*
        FROM signals s
        LEFT JOIN performance_log p ON s.id = p.signal_id
        WHERE p.id IS NULL
    """
    params: list = []
    if ticker:
        sql += " AND s.ticker = ?"
        params.append(ticker)
    sql += " ORDER BY s.datetime_generated DESC"

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


# ── model_registry ──────────────────────────────────────────────────────────

def register_model(
    ticker: str,
    model_type: str,
    version: int,
    file_path: str,
    sharpe: float,
    win_rate: float,
    max_drawdown: float,
) -> None:
    from datetime import datetime as dt
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO model_registry
                (ticker, model_type, version, file_path, sharpe_ratio,
                 win_rate, max_drawdown, trained_at, is_champion)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (ticker, model_type, version, file_path, sharpe, win_rate, max_drawdown,
             dt.now().isoformat()),
        )
    logger.info("Registered %s %s v%d for %s", model_type, "model", version, ticker)


def promote_champion(ticker: str, model_type: str, version: int) -> None:
    """Mark a model version as champion; demote previous champion."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE model_registry SET is_champion = 0 WHERE ticker = ? AND model_type = ?",
            (ticker, model_type),
        )
        conn.execute(
            "UPDATE model_registry SET is_champion = 1 WHERE ticker = ? AND model_type = ? AND version = ?",
            (ticker, model_type, version),
        )
    logger.info("Promoted %s v%d as champion for %s", model_type, version, ticker)


def get_champion_info(ticker: str, model_type: str) -> Optional[dict]:
    """Return metadata dict for the current champion model, or None."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT * FROM model_registry
            WHERE ticker = ? AND model_type = ? AND is_champion = 1
            ORDER BY trained_at DESC LIMIT 1
            """,
            (ticker, model_type),
        ).fetchone()
    return dict(row) if row else None


def next_model_version(ticker: str, model_type: str) -> int:
    """Return the next version number for a model."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT MAX(version) FROM model_registry WHERE ticker = ? AND model_type = ?",
            (ticker, model_type),
        ).fetchone()
    return (row[0] or 0) + 1


# ── performance_log ──────────────────────────────────────────────────────────

def log_performance(
    ticker: str,
    signal_id: int,
    outcome: str,
    pnl_pct: float,
    bars_held: int,
) -> None:
    from datetime import datetime as dt
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO performance_log (ticker, signal_id, outcome, pnl_pct, bars_held, closed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ticker, signal_id, outcome, pnl_pct, bars_held, dt.now().isoformat()),
        )
