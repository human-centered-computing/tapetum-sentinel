"""Idempotent SQLite migration runner for Tapetum Sentinel."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def connect_sqlite(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection configured for local-first durability and concurrent workers."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    return conn


def apply_migrations(
    db_path: str | Path,
    migrations_dir: Path | None = None,
) -> list[str]:
    """Apply all pending `.sql` migrations in lexical order and return applied versions."""
    directory = migrations_dir or MIGRATIONS_DIR
    applied: list[str] = []

    conn = connect_sqlite(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                applied_at TEXT NOT NULL
            )
            """
        )
        conn.commit()

        existing = {
            row["version"]
            for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
        }

        migration_files = sorted(directory.glob("*.sql"))
        for sql_file in migration_files:
            version = sql_file.stem
            if version in existing:
                continue
            sql = sql_file.read_text(encoding="utf-8")
            with conn:
                conn.executescript(sql)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, datetime.now(timezone.utc).isoformat()),
                )
            applied.append(version)
    finally:
        conn.close()

    return applied
