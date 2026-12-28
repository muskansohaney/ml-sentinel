"""Connections to the state database: a local SQLite file or Postgres.

Every store takes a *location*: a filesystem path for SQLite, the local
default, or a ``postgresql://`` URL so several API replicas share state.
SQL is written once with ``?`` placeholders; :func:`connect` adapts it to
the backend.
"""

from __future__ import annotations

import atexit
import sqlite3
import threading
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
