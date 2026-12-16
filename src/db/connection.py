"""PostgreSQL connection management and pgvector availability checks."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import psycopg
from psycopg.rows import dict_row

from src.config import DatabaseConfig, load_config

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Thin connection manager wrapping psycopg v3 for PostgreSQL + pgvector."""

    def __init__(self, config: Optional[DatabaseConfig] = None) -> None:
        self.config = config or load_config().database

    def connect(self, autocommit: bool = False) -> psycopg.Connection[dict[str, Any]]:
        """Open a new psycopg v3 connection configured with dict rows."""
        return psycopg.connect(
            self.config.dsn,
            autocommit=autocommit,
            row_factory=dict_row,
            connect_timeout=2,
        )

    @contextmanager
    def connection(self, autocommit: bool = False) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        """Yield a managed PostgreSQL connection with automatic commit/rollback."""
        conn = self.connect(autocommit=autocommit)
        try:
            yield conn
            if not autocommit:
                conn.commit()
        except Exception:
            if not autocommit:
                conn.rollback()
            raise
        finally:
            conn.close()

    def is_available(self) -> tuple[bool, str]:
        """Check whether PostgreSQL is reachable and pgvector extension is installed."""
        try:
            with self.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT version() AS ver;")
                    row = cur.fetchone()
                    cur.execute(
                        "SELECT 1 FROM pg_available_extensions WHERE name = 'vector';"
                    )
                    has_vector = cur.fetchone() is not None
                    if not has_vector:
                        return (
                            False,
                            "PostgreSQL reachable, but pgvector extension is not installed. "
                            "Start the pgvector container via `docker compose up -d`.",
                        )
                    ver = row["ver"] if row else "PostgreSQL"
                    return True, f"Connected ({ver}) with pgvector available"
        except Exception as exc:
            return False, f"PostgreSQL unavailable: {exc}"


__all__ = ["DatabaseManager"]
