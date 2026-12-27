"""Tests for Supabase PostgreSQL DSN/SSL, UserStore PG mode, and SQLite migration."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import bcrypt
import pytest

from backend.database.postgres import DatabaseConnectionError, ensure_ssl_dsn
from backend.security.auth import AuthError, InvalidCredentialsError, UserStore
from scripts.migrate_sqlite_to_supabase import backup_sqlite_db, migrate_users


def test_ensure_ssl_dsn_adds_sslmode_require():
    dsn = "postgresql://postgres:secret@db.example.supabase.co:5432/postgres"
    secured = ensure_ssl_dsn(dsn)
    assert "sslmode=require" in secured

    already_set = "postgresql://postgres:secret@db.example.supabase.co:5432/postgres?sslmode=verify-full"
    assert "sslmode=verify-full" in ensure_ssl_dsn(already_set)
    assert "sslmode=require" not in ensure_ssl_dsn(already_set)


def test_user_store_postgres_queries_and_bcrypt_verification():
    fake_rows: dict[str, dict] = {}

    class _FakeCursor:
        def __init__(self):
            self._result = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            q = " ".join(sql.split()).upper()
            if q.startswith("CREATE TABLE"):
                self._result = None
            elif q.startswith("INSERT INTO USERS"):
                uid, uname, email, pw_hash, created_at = params
                for existing in fake_rows.values():
                    if existing["username"] == uname or existing["email"] == email:
                        from psycopg.errors import UniqueViolation

                        raise UniqueViolation("duplicate key")
                fake_rows[uid] = {
                    "user_id": uid,
                    "username": uname,
                    "email": email,
                    "password_hash": pw_hash,
                    "created_at": datetime.fromisoformat(created_at),
                    "is_active": True,
                }
            elif "WHERE USERNAME = %S OR EMAIL = %S" in q:
                ident = params[0]
                self._result = next(
                    (r for r in fake_rows.values() if r["username"] == ident or r["email"] == ident),
                    None,
                )
            elif "WHERE USER_ID = %S" in q:
                self._result = fake_rows.get(params[0])

        def fetchone(self):
            return self._result

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

        def commit(self):
            pass

    @contextmanager
    def _fake_get_pg(dsn=None):
        yield _FakeConn()

    with patch("backend.security.auth.get_pg_connection", side_effect=_fake_get_pg):
        store = UserStore(postgres_dsn="postgresql://user:pass@localhost:5432/db")
        assert store.backend == "postgresql"

        user = store.register_user("pguser", "pg@example.com", "StrongPass123!")
        assert user.username == "pguser"

        with pytest.raises(AuthError):
            store.register_user("pguser", "other@example.com", "StrongPass123!")

        authed = store.authenticate_user("pguser", "StrongPass123!")
        assert authed.user_id == user.user_id

        with pytest.raises(InvalidCredentialsError):
            store.authenticate_user("pguser", "WrongPass!")

        fetched = store.get_user_by_id(user.user_id)
        assert fetched is not None and fetched.email == "pg@example.com"


def test_sqlite_backup_and_idempotent_migration(tmp_path: Path):
    # Create isolated SQLite DB with a real bcrypt user
    sqlite_path = tmp_path / "users.db"
    sq_store = UserStore(db_path=sqlite_path)
    created = sq_store.register_user("migrated_user", "mig@example.com", "KeepMyPass99!")

    backup_file = backup_sqlite_db(sqlite_path)
    try:
        assert backup_file.is_file()
        assert backup_file.read_bytes() == sqlite_path.read_bytes()
    finally:
        # Clean up backup directory created in backups/
        if backup_file.parent.exists():
            import shutil

            shutil.rmtree(backup_file.parent, ignore_errors=True)

    # Simulate idempotent PostgreSQL target
    pg_table: dict[str, dict] = {}

    class _MigCursor:
        def __init__(self):
            self.rowcount = 0
            self._one = None
            self._all = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            q = " ".join(sql.split()).upper()
            if q.startswith("INSERT INTO USERS"):
                uid, uname, email, pw_hash, created_at, is_active = params
                if uid in pg_table:
                    self.rowcount = 0
                else:
                    pg_table[uid] = {
                        "user_id": uid,
                        "username": uname,
                        "email": email,
                        "password_hash": pw_hash,
                        "created_at": created_at,
                        "is_active": is_active,
                    }
                    self.rowcount = 1
            elif "SELECT COUNT(*) AS CNT FROM USERS" in q:
                self._one = {"cnt": len(pg_table)}
            elif "SELECT USER_ID, USERNAME, EMAIL, IS_ACTIVE FROM USERS" in q:
                self._all = list(pg_table.values())

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._all

    class _MigConn:
        def cursor(self):
            return _MigCursor()

        def commit(self):
            pass

    @contextmanager
    def _fake_pg(dsn=None):
        yield _MigConn()

    with patch("scripts.migrate_sqlite_to_supabase.get_pg_connection", side_effect=_fake_pg):
        first = migrate_users(sqlite_path, "postgresql://fake")
        assert first == {
            "source_count": 1,
            "inserted_count": 1,
            "skipped_existing": 0,
            "target_total": 1,
        }
        # Rerun must skip existing without creating duplicates
        second = migrate_users(sqlite_path, "postgresql://fake")
        assert second == {
            "source_count": 1,
            "inserted_count": 0,
            "skipped_existing": 1,
            "target_total": 1,
        }

    # Verify original bcrypt hash was preserved verbatim
    migrated_hash = pg_table[created.user_id]["password_hash"].encode("utf-8")
    assert bcrypt.checkpw(b"KeepMyPass99!", migrated_hash)


def test_api_returns_503_on_postgres_connection_error(api_client):
    from backend.api.dependencies import get_user_store
    from backend.api.main import app

    class _BrokenStore:
        def authenticate_user(self, *_, **__):
            raise DatabaseConnectionError("Database unavailable")

    app.dependency_overrides[get_user_store] = lambda: _BrokenStore()
    resp = api_client.post(
        "/auth/login",
        json={"username_or_email": "alice", "password": "Password123!"},
    )
    assert resp.status_code == 503
