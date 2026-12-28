"""Connections to the state database: a local SQLite file or Postgres.

Every store takes a *location*: a filesystem path for SQLite, the local
default, or a ``postgresql://`` URL so several API replicas share state.
SQL is written once with ``?`` placeholders; :func:`connect` adapts it to
the backend.
"""

from __future__ import annotations

import atexit
import json
import os
import sqlite3
import threading
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:  # File locks serialize local processes on POSIX systems.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None


POSTGRES_SCHEMES = ("postgresql://", "postgres://")

# Connections each process keeps open to one Postgres database. Opening a
# connection costs about 10 ms; reusing one costs well under 1 ms.
POOL_MAX_SIZE = 4
POOL_TIMEOUT_SECONDS = 10.0


def is_postgres(location: str | Path) -> bool:
    """Whether ``location`` names a Postgres database rather than a file."""

    return isinstance(location, str) and location.startswith(POSTGRES_SCHEMES)


def database_exists(location: str | Path) -> bool:
    """Whether reading can find any data: a Postgres server always may."""

    return is_postgres(location) or Path(location).exists()


@dataclass
class Connection:
    """A backend connection that accepts SQL with ``?`` placeholders."""

    raw: Any
    postgres: bool

    def execute(self, sql: str, parameters: Sequence[Any] = ()):
        if self.postgres:
            sql = sql.replace("?", "%s")
        return self.raw.execute(sql, parameters)


_pools_lock = threading.Lock()
_pools: dict[str, Any] = {}


def _pool(url: str):
    with _pools_lock:
        pool = _pools.get(url)
        if pool is None:
            from psycopg_pool import ConnectionPool

            pool = ConnectionPool(
                url,
                min_size=1,
                max_size=POOL_MAX_SIZE,
                timeout=POOL_TIMEOUT_SECONDS,
                kwargs={"connect_timeout": 10},
                # Replace connections a database restart has closed.
                check=ConnectionPool.check_connection,
                open=True,
            )
            _pools[url] = pool
        return pool


def close_pools() -> None:
    """Close every Postgres connection pool this process opened."""

    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()


atexit.register(close_pools)


@contextmanager
def connect(location: str | Path) -> Iterator[Connection]:
    """Run one transaction: commit on success, roll back on error.

    SQLite opens and closes a connection each time. Postgres borrows a
    connection from this process's pool for the URL and returns it.
    """

    if is_postgres(location):
        with _pool(str(location)).connection() as raw:
            yield Connection(raw, postgres=True)
        return

    path = Path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    # ``sqlite3.Connection`` used as a context manager only ends the
    # transaction; it leaves the connection open.
    raw = sqlite3.connect(path, timeout=10)
    try:
        with raw:
            yield Connection(raw, postgres=False)
    finally:
        raw.close()


def advisory_key(name: str) -> int:
    """A stable 32-bit key for a Postgres advisory lock."""

    return zlib.crc32(name.encode("utf-8"))


_schema_lock = threading.Lock()
_ready_schemas: set[tuple[str, str]] = set()


def ensure_schema_once(connection: Connection, location: str | Path,
                       name: str, create) -> None:
    """Run ``create(connection)`` once per process and location.

    On Postgres a transaction-scoped advisory lock serializes schema
    changes, so replicas starting together do not race on ``CREATE``.
    SQLite runs ``create`` on every connection, as before.
    """

    if not connection.postgres:
        create(connection)
        return
    key = (str(location), name)
    with _schema_lock:
        if key in _ready_schemas:
            return
    # Postgres DDL is transactional: create the schema in its own committed
    # transaction, so a later rollback cannot undo what was marked ready.
    with connect(location) as schema_connection:
        schema_connection.execute(
            "SELECT pg_advisory_xact_lock(?)",
            (advisory_key(f"schema:{name}"),),
        )
        create(schema_connection)
    with _schema_lock:
        _ready_schemas.add(key)


# Small JSON documents, such as approval requests and safeguard history,
# read and rewritten whole under a lock. On Postgres each is a row of
# ``state_documents``; locally each is its own JSON file.


def _create_documents(connection: Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS state_documents (
            name TEXT PRIMARY KEY,
            body JSONB NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )


def _document_lock_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".lock")


@contextmanager
def locked_document(location: str | Path, name: str) -> Iterator[dict]:
    """Yield a JSON document to change, holding its lock, and save it.

    ``location`` is a JSON file, or a Postgres URL where ``name`` picks the
    row. The lock is a file lock or a Postgres advisory lock, so API
    processes, replicas, and command-line tools take turns. The document
    is written back only when it changed.
    """

    if is_postgres(location):
        from psycopg.types.json import Jsonb

        with connect(location) as connection:
            ensure_schema_once(
                connection, location, "state_documents", _create_documents
            )
            connection.execute(
                "SELECT pg_advisory_xact_lock(?)",
                (advisory_key(f"document:{name}"),),
            )
            row = connection.execute(
                "SELECT body FROM state_documents WHERE name = ?", (name,)
            ).fetchone()
            document = row[0] if row else {}
            original = json.dumps(document, sort_keys=True)
            yield document
            if json.dumps(document, sort_keys=True) != original:
                connection.execute(
                    """
                    INSERT INTO state_documents (name, body, updated_at)
                    VALUES (?, ?, now())
                    ON CONFLICT (name)
                    DO UPDATE SET body = EXCLUDED.body, updated_at = now()
                    """,
                    (name, Jsonb(document)),
                )
        return

    path = Path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(_document_lock_path(path), "w", encoding="utf-8") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        document = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )
        original = json.dumps(document, sort_keys=True)
        yield document
        if json.dumps(document, sort_keys=True) != original:
            # Readers that take no lock see the old or the new file whole.
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(document, indent=2) + "\n", encoding="utf-8"
            )
            os.replace(temporary, path)


def read_document(location: str | Path, name: str) -> dict:
    """Read a JSON document without locking or creating anything."""

    if is_postgres(location):
        with connect(location) as connection:
            ensure_schema_once(
                connection, location, "state_documents", _create_documents
            )
            row = connection.execute(
                "SELECT body FROM state_documents WHERE name = ?", (name,)
            ).fetchone()
        return row[0] if row else {}
    path = Path(location)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# Audit events: appended, never changed. A JSON Lines file locally, or the
# ``decision_events`` table on Postgres.


def _create_events(connection: Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS decision_events (
            id BIGSERIAL PRIMARY KEY,
            recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            event JSONB NOT NULL
        )
        """
    )


def append_event(location: str | Path, event: dict) -> None:
    """Append one audit event."""

    if is_postgres(location):
        from psycopg.types.json import Jsonb

        with connect(location) as connection:
            ensure_schema_once(
                connection, location, "decision_events", _create_events
            )
            connection.execute(
                "INSERT INTO decision_events (event) VALUES (?)",
                (Jsonb(event),),
            )
        return
    path = Path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\n")


def recent_events(location: str | Path, limit: int = 20) -> list[dict]:
    """Return up to ``limit`` most recent audit events, oldest first."""

    if limit < 1:
        raise ValueError("limit must be at least one.")
    if is_postgres(location):
        with connect(location) as connection:
            ensure_schema_once(
                connection, location, "decision_events", _create_events
            )
            rows = connection.execute(
                "SELECT event FROM decision_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [row[0] for row in reversed(rows)]
    path = Path(location)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        lines = [line for line in file if line.strip()]
    return [json.loads(line) for line in lines[-limit:]]
