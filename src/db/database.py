"""SQLite connection and transaction management."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.config import resolve_db_path
from src.errors import ApplicationError

# Increment when schema.sql changes in a way that needs an explicit migration.
# Phase 5 adds the attendance tables via idempotent CREATE IF NOT EXISTS.
SCHEMA_VERSION = 1


class Database:
    """Small SQLite wrapper with security-focused PRAGMAs.

    Every connection enables foreign keys, a busy timeout and secure deletion.
    The database file is created with owner-only permissions.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = resolve_db_path(path)

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            # Non-POSIX filesystems may not support chmod; do not hide the DB.
            pass

        schema_path = Path(__file__).with_name("schema.sql")
        schema = schema_path.read_text(encoding="utf-8")
        with self.connect() as conn:
            current = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if current > SCHEMA_VERSION:
                raise ApplicationError(
                    "The database schema is newer than this application "
                    f"(database version {current}, supported {SCHEMA_VERSION}). "
                    "Use a matching application version; do not downgrade the "
                    "database in place."
                )
            conn.executescript(schema)
            # Every table is created with IF NOT EXISTS, so applying this to a
            # Phase 2/3 database only adds missing attendance objects.
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.commit()

        if self.path.exists():
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA secure_delete = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run a write transaction; rollback on any exception."""
        with self.connect() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def backup_to(self, destination: str | os.PathLike[str]) -> Path:
        """Create a consistent SQLite backup without stopping the app.

        The destination is written with owner-only permissions. Existing
        files are replaced by SQLite's backup API.
        """
        target = Path(destination).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            raise ApplicationError(f"Database does not exist: {self.path}")
        try:
            with self.connect() as source:
                with sqlite3.connect(str(target)) as destination_conn:
                    source.backup(destination_conn)
            os.chmod(target, 0o600)
        except (sqlite3.Error, OSError) as exc:
            raise ApplicationError(f"Database backup failed: {exc}") from exc
        return target

    def vacuum(self) -> None:
        """Rebuild the DB so deleted pages are not left behind.

        VACUUM needs an exclusive lock, so it can fail while another reader is
        active. The error is translated to a normal application error; callers
        that have already committed a deletion can treat it as best-effort.
        """
        try:
            with self.connect() as conn:
                conn.execute("VACUUM")
        except sqlite3.Error as exc:
            raise ApplicationError(f"Database vacuum failed: {exc}") from exc

    def table_names(self) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            ).fetchall()
        return [str(row["name"]) for row in rows]

    def schema_version(self) -> int:
        """Return the applied schema version stored in SQLite user_version."""
        with self.connect() as conn:
            row = conn.execute("PRAGMA user_version").fetchone()
        return int(row[0])


def ensure_database(path: str | os.PathLike[str] | None = None) -> Database:
    db = Database(path)
    db.initialize()
    return db


def safe_db_error(exc: sqlite3.Error) -> ApplicationError:
    """Convert low-level SQLite errors to a user-safe application error."""
    return ApplicationError(f"Database operation failed: {exc}")
