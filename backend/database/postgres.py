"""Pooled Supabase PostgreSQL connection manager for the FastAPI backend.

- Enforces SSL (`sslmode=require`) unless already specified in the DSN.
- Disables server-side prepared statements (`prepare_threshold=None`) so both
  Supabase Session Pooler and Transaction Pooler (PgBouncer) work cleanly.
- Never logs connection strings or credentials.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from backend import config


class DatabaseConnectionError(RuntimeError):
    """Raised when the PostgreSQL database cannot be reached or queried."""


def ensure_ssl_dsn(dsn: str) -> str:
    """Ensure `sslmode=require` is present in the PostgreSQL connection string."""
    parsed = urlparse(dsn)
    query_params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query_params.setdefault("sslmode", "require")
    new_query = urlencode(query_params)
    return urlunparse(parsed._replace(query=new_query))


_POOL: ConnectionPool | None = None
_POOL_DSN: str | None = None


def get_postgres_pool(dsn: str | None = None) -> ConnectionPool:
    """Return a lazily initialized `ConnectionPool` for Supabase PostgreSQL."""
    global _POOL, _POOL_DSN
    raw_dsn = (dsn or config.get_supabase_db_url() or "").strip()
    if not raw_dsn:
        raise DatabaseConnectionError("SUPABASE_DB_URL is not configured.")

    safe_dsn = ensure_ssl_dsn(raw_dsn)
    if _POOL is not None and _POOL_DSN == safe_dsn and not _POOL.closed:
        return _POOL

    if _POOL is not None and not _POOL.closed:
        _POOL.close()

    try:
        pool = ConnectionPool(
            conninfo=safe_dsn,
            min_size=1,
            max_size=5,
            timeout=float(config.DB_CONNECT_TIMEOUT),
            kwargs={
                "row_factory": dict_row,
                "connect_timeout": config.DB_CONNECT_TIMEOUT,
                "prepare_threshold": None,
            },
            open=True,
        )
    except Exception as exc:
        raise DatabaseConnectionError(
            "Failed to initialize PostgreSQL connection pool."
        ) from exc

    _POOL = pool
    _POOL_DSN = safe_dsn
    return _POOL


@contextmanager
def get_pg_connection(dsn: str | None = None) -> Iterator:
    """Yield a pooled PostgreSQL connection with automatic rollback on error."""
    pool = get_postgres_pool(dsn=dsn)
    try:
        with pool.connection(timeout=float(config.DB_CONNECT_TIMEOUT)) as conn:
            yield conn
    except DatabaseConnectionError:
        raise
    except Exception as exc:
        raise DatabaseConnectionError(
            f"PostgreSQL database operation failed: {type(exc).__name__}"
        ) from exc


def close_postgres_pool() -> None:
    """Close the active PostgreSQL pool on application shutdown."""
    global _POOL, _POOL_DSN
    if _POOL is not None and not _POOL.closed:
        _POOL.close()
    _POOL = None
    _POOL_DSN = None
