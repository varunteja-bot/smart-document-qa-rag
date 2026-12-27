"""Tests for Supabase PostgreSQL DSN/SSL, UserStore PG mode, and atomic SQLite migration."""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import bcrypt
import pytest

from backend.database.postgres import DatabaseConnectionError, ensure_ssl_dsn
from backend.security.auth import AuthError, InvalidCredentialsError, UserStore
from scripts.migrate_sqlite_to_supabase import (
    MigrationConflictError,
    MigrationValidationError,
    backup_sqlite_db,
    migrate_users,
)


def _create_sqlite_db_with_rows(db_path: Path, rows: list[tuple]) -> None:
    """Create a SQLite `users` table directly to test edge cases like collisions."""
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE users (
            user_id TEXT PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO users (user_id, username, email, password_hash, created_at, is_active)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()


class _TransactionalFakePG:
    """In-memory transactional fake simulating PostgreSQL commit/rollback semantics."""

    def __init__(self, initial_rows: dict[str, dict] | None = None, fail_on_insert_num: int | None = None):
        self.committed_rows: dict[str, dict] = {k: dict(v) for k, v in (initial_rows or {}).items()}
        self.working_rows: dict[str, dict] = {k: dict(v) for k, v in self.committed_rows.items()}
        self.commit_count = 0
        self.rollback_count = 0
        self.insert_attempts = 0
        self.fail_on_insert_num = fail_on_insert_num

    @contextmanager
    def connect(self, dsn=None):
        self.working_rows = {k: dict(v) for k, v in self.committed_rows.items()}
        fake = self

        class _Cursor:
            def __init__(self):
                self.rowcount = 0
                self._all: list[dict] = []

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None):
                q = " ".join(sql.split()).upper()
                if q.startswith("CREATE TABLE"):
                    self.rowcount = 0
                elif q.startswith("SELECT USER_ID, USERNAME, EMAIL, PASSWORD_HASH, CREATED_AT, IS_ACTIVE FROM USERS"):
                    self._all = [dict(r) for r in fake.working_rows.values()]
                elif q.startswith("INSERT INTO USERS"):
                    fake.insert_attempts += 1
                    if fake.fail_on_insert_num is not None and fake.insert_attempts == fake.fail_on_insert_num:
                        raise RuntimeError("simulated mid-migration database failure")
                    uid, uname, email, pw_hash, created_at, is_active = params
                    if uid in fake.working_rows:
                        raise RuntimeError("duplicate user_id")
                    fake.working_rows[uid] = {
                        "user_id": uid,
                        "username": uname,
                        "email": email,
                        "password_hash": pw_hash,
                        "created_at": datetime.fromisoformat(created_at),
                        "is_active": bool(is_active),
                    }
                    self.rowcount = 1

            def fetchall(self):
                return self._all

        class _Conn:
            def cursor(self):
                return _Cursor()

            def commit(self):
                fake.committed_rows = {k: dict(v) for k, v in fake.working_rows.items()}
                fake.commit_count += 1

            def rollback(self):
                fake.working_rows = {k: dict(v) for k, v in fake.committed_rows.items()}
                fake.rollback_count += 1

        yield _Conn()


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


def test_successful_repeated_migration_preserves_all_fields_and_hashes(tmp_path: Path):
    sqlite_path = tmp_path / "users.db"
    sq_store = UserStore(db_path=sqlite_path)
    created_users = [
        sq_store.register_user(f"user{i}", f"user{i}@example.com", f"PassWord{i}!")
        for i in range(1, 5)
    ]

    # Verify timestamped backup works without altering source SQLite file
    backup_file = backup_sqlite_db(sqlite_path)
    try:
        assert backup_file.is_file()
        assert backup_file.read_bytes() == sqlite_path.read_bytes()
    finally:
        if backup_file.parent.exists():
            shutil.rmtree(backup_file.parent, ignore_errors=True)

    # Read original hashes directly for exact comparison
    conn = sqlite3.connect(str(sqlite_path))
    orig_hashes = dict(conn.execute("SELECT user_id, password_hash FROM users").fetchall())
    conn.close()

    fake_pg = _TransactionalFakePG()
    with patch("scripts.migrate_sqlite_to_supabase.get_pg_connection", side_effect=fake_pg.connect):
        first = migrate_users(sqlite_path, "postgresql://fake")
        assert first == {
            "source_count": 4,
            "inserted_count": 4,
            "skipped_existing": 0,
            "target_total": 4,
        }
        assert fake_pg.commit_count == 1
        assert fake_pg.rollback_count == 0

        # Idempotent rerun must insert 0 rows and leave total at 4
        second = migrate_users(sqlite_path, "postgresql://fake")
        assert second == {
            "source_count": 4,
            "inserted_count": 0,
            "skipped_existing": 4,
            "target_total": 4,
        }
        assert fake_pg.commit_count == 2
        assert fake_pg.rollback_count == 0

    for i, u in enumerate(created_users, start=1):
        pg_row = fake_pg.committed_rows[u.user_id]
        assert pg_row["user_id"] == u.user_id
        assert pg_row["username"] == u.username
        assert pg_row["email"] == u.email
        assert pg_row["password_hash"] == orig_hashes[u.user_id]
        assert pg_row["created_at"] == datetime.fromisoformat(u.created_at)
        assert pg_row["is_active"] is True
        assert bcrypt.checkpw(f"PassWord{i}!".encode("utf-8"), pg_row["password_hash"].encode("utf-8"))


def test_duplicate_username_and_email_normalization_collisions_in_sqlite(tmp_path: Path):
    pw_hash = bcrypt.hashpw(b"Secret123!", bcrypt.gensalt()).decode("utf-8")
    ts = datetime.now(timezone.utc).isoformat()

    # Case-folding username collision: "Alice" vs "alice"
    db_user_col = tmp_path / "user_collision.db"
    _create_sqlite_db_with_rows(
        db_user_col,
        [
            ("usr_1", "Alice", "a1@example.com", pw_hash, ts, 1),
            ("usr_2", "alice", "a2@example.com", pw_hash, ts, 1),
        ],
    )
    fake_pg = _TransactionalFakePG()
    with patch("scripts.migrate_sqlite_to_supabase.get_pg_connection", side_effect=fake_pg.connect):
        with pytest.raises(MigrationConflictError) as exc_info:
            migrate_users(db_user_col, "postgresql://fake")
    assert "alice" in str(exc_info.value).lower()
    assert pw_hash not in str(exc_info.value)

    # Case-folding email collision: "User@Example.com" vs "user@example.com"
    db_email_col = tmp_path / "email_collision.db"
    _create_sqlite_db_with_rows(
        db_email_col,
        [
            ("usr_1", "userone", "User@Example.com", pw_hash, ts, 1),
            ("usr_2", "usertwo", "user@example.com", pw_hash, ts, 1),
        ],
    )
    with patch("scripts.migrate_sqlite_to_supabase.get_pg_connection", side_effect=fake_pg.connect):
        with pytest.raises(MigrationConflictError) as exc_info:
            migrate_users(db_email_col, "postgresql://fake")
    assert "user@example.com" in str(exc_info.value).lower()
    assert pw_hash not in str(exc_info.value)


def test_conflicts_against_existing_postgres_rows_abort_without_hash_leak(tmp_path: Path):
    pw_hash_src = bcrypt.hashpw(b"SourcePass1!", bcrypt.gensalt()).decode("utf-8")
    pw_hash_pg = bcrypt.hashpw(b"PgPass1!", bcrypt.gensalt()).decode("utf-8")
    ts = datetime.now(timezone.utc).isoformat()

    sqlite_path = tmp_path / "users.db"
    _create_sqlite_db_with_rows(
        sqlite_path,
        [("usr_src", "alice", "alice@example.com", pw_hash_src, ts, 1)],
    )

    # Duplicate user_id with mismatched password_hash
    pg_diff_id = _TransactionalFakePG(
        initial_rows={
            "usr_src": {
                "user_id": "usr_src",
                "username": "alice",
                "email": "alice@example.com",
                "password_hash": pw_hash_pg,
                "created_at": datetime.fromisoformat(ts),
                "is_active": True,
            }
        }
    )
    with patch("scripts.migrate_sqlite_to_supabase.get_pg_connection", side_effect=pg_diff_id.connect):
        with pytest.raises(MigrationConflictError) as exc_info:
            migrate_users(sqlite_path, "postgresql://fake")
    assert "password_hash" in str(exc_info.value)
    assert pw_hash_src not in str(exc_info.value)
    assert pw_hash_pg not in str(exc_info.value)
    assert pg_diff_id.commit_count == 0 and pg_diff_id.rollback_count == 1

    # Duplicate username under a different user_id
    pg_dup_user = _TransactionalFakePG(
        initial_rows={
            "usr_other": {
                "user_id": "usr_other",
                "username": "alice",
                "email": "other@example.com",
                "password_hash": pw_hash_pg,
                "created_at": datetime.fromisoformat(ts),
                "is_active": True,
            }
        }
    )
    with patch("scripts.migrate_sqlite_to_supabase.get_pg_connection", side_effect=pg_dup_user.connect):
        with pytest.raises(MigrationConflictError) as exc_info:
            migrate_users(sqlite_path, "postgresql://fake")
    assert "username conflict" in str(exc_info.value).lower()
    assert pw_hash_src not in str(exc_info.value)
    assert pg_dup_user.commit_count == 0 and pg_dup_user.rollback_count == 1

    # Duplicate email under a different user_id
    pg_dup_email = _TransactionalFakePG(
        initial_rows={
            "usr_other": {
                "user_id": "usr_other",
                "username": "different",
                "email": "alice@example.com",
                "password_hash": pw_hash_pg,
                "created_at": datetime.fromisoformat(ts),
                "is_active": True,
            }
        }
    )
    with patch("scripts.migrate_sqlite_to_supabase.get_pg_connection", side_effect=pg_dup_email.connect):
        with pytest.raises(MigrationConflictError) as exc_info:
            migrate_users(sqlite_path, "postgresql://fake")
    assert "email conflict" in str(exc_info.value).lower()
    assert pw_hash_src not in str(exc_info.value)
    assert pg_dup_email.commit_count == 0 and pg_dup_email.rollback_count == 1


def test_transaction_rolls_back_completely_on_mid_migration_failure(tmp_path: Path):
    sqlite_path = tmp_path / "users.db"
    sq_store = UserStore(db_path=sqlite_path)
    sq_store.register_user("firstuser", "first@example.com", "FirstPass1!")
    sq_store.register_user("seconduser", "second@example.com", "SecondPass2!")

    fake_pg = _TransactionalFakePG(fail_on_insert_num=2)
    with patch("scripts.migrate_sqlite_to_supabase.get_pg_connection", side_effect=fake_pg.connect):
        with pytest.raises(RuntimeError, match="simulated mid-migration"):
            migrate_users(sqlite_path, "postgresql://fake")

    assert fake_pg.commit_count == 0
    assert fake_pg.rollback_count == 1
    assert fake_pg.committed_rows == {}, "First inserted row must be rolled back"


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
