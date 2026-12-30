"""SQLite storage: the usage, runs and stories tables."""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from config import DB_PATH

PACIFIC = ZoneInfo("America/Los_Angeles")  # Gemini's free day resets at Pacific midnight


def pacific_date(now: datetime) -> str:
    """Return the Pacific-time date for a UTC moment, as YYYY-MM-DD."""
    return now.astimezone(PACIFIC).date().isoformat()


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the database and make sure the tables exist."""
    db_path = db_path or DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            used_at TEXT NOT NULL,
            pacific_date TEXT NOT NULL,
            service TEXT NOT NULL CHECK (service IN ('gemini', 'tavily', 'currents')),
            purpose TEXT NOT NULL
        )"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            status TEXT NOT NULL,
            fetched INTEGER NOT NULL DEFAULT 0,
            kept INTEGER NOT NULL DEFAULT 0,
            searches INTEGER NOT NULL DEFAULT 0,
            llm_calls INTEGER NOT NULL DEFAULT 0,
            error_type TEXT
        )"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS stories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES runs (id),
            rank INTEGER NOT NULL,
            title TEXT NOT NULL,
            publisher TEXT NOT NULL,
            url TEXT NOT NULL,
            published_at TEXT NOT NULL,
            importance_score REAL NOT NULL,
            editor_reason TEXT NOT NULL,
            brief TEXT NOT NULL,
            sources_json TEXT NOT NULL,
            review_reason TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    return connection


def start_run(db_path: Path | None = None) -> int:
    """Add a row for a new run and return its id."""
    with closing(connect(db_path)) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO runs (started_at, status) VALUES (?, 'running')",
            (datetime.now(timezone.utc).isoformat(),),
        )
        return cursor.lastrowid


def finish_run(
    run_id: int,
    status: str,
    fetched: int = 0,
    kept: int = 0,
    searches: int = 0,
    llm_calls: int = 0,
    error_type: str | None = None,
    db_path: Path | None = None,
) -> None:
    """Record how a run ended."""
    with closing(connect(db_path)) as connection, connection:
        connection.execute(
            """UPDATE runs SET finished_at = ?, status = ?, fetched = ?, kept = ?,
               searches = ?, llm_calls = ?, error_type = ? WHERE id = ?""",
            (datetime.now(timezone.utc).isoformat(), status, fetched, kept,
             searches, llm_calls, error_type, run_id),
        )


def delete_expired_stories(retention_days: int, db_path: Path | None = None) -> int:
    """Delete stories older than the retention period and return how many."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    with closing(connect(db_path)) as connection, connection:
        return connection.execute("DELETE FROM stories WHERE created_at < ?", (cutoff,)).rowcount


def record_usage(service: str, purpose: str, db_path: Path | None = None) -> None:
    """Save one API call."""
    now = datetime.now(timezone.utc)
    with closing(connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO usage (used_at, pacific_date, service, purpose) VALUES (?, ?, ?, ?)",
            (now.isoformat(), pacific_date(now), service, purpose),
        )


def count_usage_today(service: str, db_path: Path | None = None) -> int:
    """Count today's calls (Pacific day) for one service."""
    today = pacific_date(datetime.now(timezone.utc))
    with closing(connect(db_path)) as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM usage WHERE service = ? AND pacific_date = ?",
            (service, today),
        ).fetchone()
    return row[0]


STORY_FIELDS = (
    "rank", "title", "publisher", "url", "published_at",
    "importance_score", "editor_reason", "brief", "sources_json", "review_reason",
)


def save_stories(run_id: int, stories: list[dict], db_path: Path | None = None) -> None:
    """Save the finished stories of one run. Each dict has the STORY_FIELDS keys."""
    now = datetime.now(timezone.utc).isoformat()
    with closing(connect(db_path)) as connection, connection:
        for story in stories:
            connection.execute(
                """INSERT INTO stories (run_id, rank, title, publisher, url, published_at,
                   importance_score, editor_reason, brief, sources_json, review_reason, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, *(story[field] for field in STORY_FIELDS), now),
            )


def saved_stories(db_path: Path | None = None) -> list[dict]:
    """Return every story still kept, from all runs."""
    with closing(connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute("SELECT * FROM stories ORDER BY id")]


def latest_digest(db_path: Path | None = None) -> tuple[dict | None, list[dict]]:
    """Return the last successful run and its stories (None and [] if there is none)."""
    with closing(connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        run = connection.execute(
            "SELECT * FROM runs WHERE status = 'success' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if run is None:
            return None, []
        rows = connection.execute(
            "SELECT * FROM stories WHERE run_id = ? ORDER BY rank", (run["id"],)
        ).fetchall()
    return dict(run), [dict(row) for row in rows]
