"""Versioned SQL migration runner for PostgreSQL + pgvector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from src.config import DatabaseConfig, load_config
from src.db.connection import DatabaseManager

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

_SCHEMA_MIGRATIONS_DDL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     TEXT PRIMARY KEY,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def list_migration_files(migrations_dir: Optional[Path] = None) -> list[Path]:
    """Return all `.sql` migration scripts sorted lexicographically."""
    root = migrations_dir or MIGRATIONS_DIR
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix == ".sql")


def apply_migrations(
    conn: Any,
    migrations_dir: Optional[Path] = None,
) -> list[str]:
    """Apply all pending SQL migration scripts inside a transaction-safe loop.

    Returns the list of newly applied migration filenames.
    """
    files = list_migration_files(migrations_dir)
    applied_now: list[str] = []

    with conn.cursor() as cur:
        cur.execute(_SCHEMA_MIGRATIONS_DDL)
        cur.execute("SELECT version FROM schema_migrations;")
        rows = cur.fetchall() or []
        already_applied = {
            (r["version"] if isinstance(r, dict) else r[0]) for r in rows
        }

        for sql_file in files:
            version = sql_file.name
            if version in already_applied:
                logger.debug("Skipping already-applied migration: %s", version)
                continue

            sql_text = sql_file.read_text(encoding="utf-8")
            logger.info("Applying database migration: %s", version)
            cur.execute(sql_text)
            cur.execute(
                "INSERT INTO schema_migrations (version) VALUES (%s);",
                (version,),
            )
            applied_now.append(version)

    return applied_now


def run_migrations(
    config: Optional[DatabaseConfig] = None,
    migrations_dir: Optional[Path] = None,
) -> list[str]:
    """Connect to PostgreSQL using config and apply any pending migrations."""
    db_cfg = config or load_config().database
    manager = DatabaseManager(db_cfg)
    with manager.connection() as conn:
        return apply_migrations(conn, migrations_dir=migrations_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    applied = run_migrations()
    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Database schema is already up to date.")
