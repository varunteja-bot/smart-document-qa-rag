"""Safe, atomic, idempotent migration: SQLite (`users.db`) -> Supabase PostgreSQL.

Usage:
    python -m scripts.migrate_sqlite_to_supabase

Key safety guarantees:
- Creates a timestamped backup of `users.db` under `backups/` before touching Postgres.
- Uses a single PostgreSQL transaction for DDL, inserts, and full field validation.
- Commits ONLY after every record is inserted and validated; rolls back on ANY error.
- Normalizes `username` and `email` with `.strip().lower()` to match `UserStore`
  (`backend/security/auth.py`), while explicitly detecting and aborting on
  normalization collisions inside SQLite or conflicts with existing Postgres rows.
- Preserves exact `user_id`, `bcrypt` `password_hash`, `created_at`, and `is_active`.
- Never prints credentials, DSNs, or password hashes.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend import config
from backend.database.postgres import get_pg_connection


class MigrationConflictError(RuntimeError):
    """Raised when source or destination rows conflict on user_id, username, or email."""


class MigrationValidationError(RuntimeError):
    """Raised when post-insert field or count validation fails before commit."""


def _normalize_ident(value: Any) -> str:
    """Match `backend/security/auth.py` normalization (`.strip().lower()`)."""
    return str(value or "").strip().lower()


def _normalize_timestamp(value: Any) -> str:
    """Compare SQLite ISO text timestamps and PostgreSQL TIMESTAMPTZ values consistently."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    raw = str(value or "").strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        return raw


def backup_sqlite_db(sqlite_path: Path) -> Path:
    """Create a timestamped backup of `users.db` under `backups/`."""
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {sqlite_path}")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_dir = config.BASE_DIR / "backups" / f"sqlite_backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_file = backup_dir / sqlite_path.name
    shutil.copy2(sqlite_path, backup_file)
    return backup_file


def _load_sqlite_users(sqlite_path: Path) -> list[dict[str, Any]]:
    """Read source rows from SQLite without modifying the database."""
    conn_sq = sqlite3.connect(str(sqlite_path))
    conn_sq.row_factory = sqlite3.Row
    try:
        rows = conn_sq.execute(
            """
            SELECT user_id, username, email, password_hash, created_at, is_active
            FROM users
            ORDER BY created_at ASC
            """
        ).fetchall()
    finally:
        conn_sq.close()

    return [
        {
            "user_id": str(row["user_id"]),
            "username": _normalize_ident(row["username"]),
            "email": _normalize_ident(row["email"]),
            "raw_username": str(row["username"]),
            "raw_email": str(row["email"]),
            "password_hash": str(row["password_hash"]),
            "created_at": str(row["created_at"]),
            "is_active": bool(row["is_active"]),
        }
        for row in rows
    ]


def _check_source_collisions(source_rows: list[dict[str, Any]]) -> None:
    """Abort if normalization creates duplicate user_id, username, or email inside SQLite."""
    seen_ids: dict[str, dict[str, Any]] = {}
    seen_usernames: dict[str, dict[str, Any]] = {}
    seen_emails: dict[str, dict[str, Any]] = {}

    for row in source_rows:
        uid = row["user_id"]
        uname = row["username"]
        email = row["email"]

        if uid in seen_ids:
            raise MigrationConflictError(
                f"Duplicate user_id in SQLite source: '{uid}' "
                f"(usernames '{seen_ids[uid]['username']}' vs '{uname}')."
            )
        if uname in seen_usernames:
            prev = seen_usernames[uname]
            raise MigrationConflictError(
                f"Username collision in SQLite source after normalization ('{uname}'): "
                f"user_id '{prev['user_id']}' ('{prev['raw_username']}') vs "
                f"user_id '{uid}' ('{row['raw_username']}')."
            )
        if email in seen_emails:
            prev = seen_emails[email]
            raise MigrationConflictError(
                f"Email collision in SQLite source after normalization ('{email}'): "
                f"user_id '{prev['user_id']}' ('{prev['raw_email']}') vs "
                f"user_id '{uid}' ('{row['raw_email']}')."
            )

        seen_ids[uid] = row
        seen_usernames[uname] = row
        seen_emails[email] = row


def _partition_conflicts(
    source_rows: list[dict[str, Any]],
    existing_pg_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare source rows against Postgres rows before inserting.

    Returns `(to_insert, already_matching)`. Raises `MigrationConflictError`
    safely (no password hashes) on any username/email conflict or field mismatch.
    """
    pg_by_id = {str(r["user_id"]): r for r in existing_pg_rows}
    pg_by_username = {_normalize_ident(r["username"]): r for r in existing_pg_rows}
    pg_by_email = {_normalize_ident(r["email"]): r for r in existing_pg_rows}

    to_insert: list[dict[str, Any]] = []
    already_matching: list[dict[str, Any]] = []

    for src in source_rows:
        uid = src["user_id"]
        uname = src["username"]
        email = src["email"]

        if uid in pg_by_id:
            pg = pg_by_id[uid]
            mismatches: list[str] = []
            if _normalize_ident(pg["username"]) != uname:
                mismatches.append("username")
            if _normalize_ident(pg["email"]) != email:
                mismatches.append("email")
            if str(pg["password_hash"]) != src["password_hash"]:
                mismatches.append("password_hash")
            if _normalize_timestamp(pg["created_at"]) != _normalize_timestamp(src["created_at"]):
                mismatches.append("created_at")
            if bool(pg["is_active"]) != src["is_active"]:
                mismatches.append("is_active")

            if mismatches:
                raise MigrationConflictError(
                    f"Existing PostgreSQL record for user_id '{uid}' "
                    f"(username='{uname}', email='{email}') differs on fields: "
                    f"{', '.join(mismatches)}. Aborting without overwriting."
                )
            already_matching.append(src)
            continue

        if uname in pg_by_username:
            other = pg_by_username[uname]
            raise MigrationConflictError(
                f"Username conflict for '{uname}': SQLite user_id='{uid}' collides with "
                f"PostgreSQL user_id='{other['user_id']}'."
            )
        if email in pg_by_email:
            other = pg_by_email[email]
            raise MigrationConflictError(
                f"Email conflict for '{email}': SQLite user_id='{uid}' collides with "
                f"PostgreSQL user_id='{other['user_id']}'."
            )

        to_insert.append(src)

    return to_insert, already_matching


def _validate_target_rows(
    source_rows: list[dict[str, Any]],
    target_rows: list[dict[str, Any]],
) -> None:
    """Validate target row count and exact equality of every migrated field."""
    if len(target_rows) < len(source_rows):
        raise MigrationValidationError(
            f"Validation failed: PostgreSQL row count ({len(target_rows)}) "
            f"is less than SQLite source count ({len(source_rows)})."
        )

    pg_by_id = {str(r["user_id"]): r for r in target_rows}
    for src in source_rows:
        uid = src["user_id"]
        if uid not in pg_by_id:
            raise MigrationValidationError(
                f"Validation failed: missing user_id '{uid}' in PostgreSQL."
            )
        pg = pg_by_id[uid]
        if _normalize_ident(pg["username"]) != src["username"]:
            raise MigrationValidationError(
                f"Validation failed: username mismatch for user_id '{uid}'."
            )
        if _normalize_ident(pg["email"]) != src["email"]:
            raise MigrationValidationError(
                f"Validation failed: email mismatch for user_id '{uid}'."
            )
        if str(pg["password_hash"]) != src["password_hash"]:
            raise MigrationValidationError(
                f"Validation failed: password_hash mismatch for user_id '{uid}'."
            )
        if _normalize_timestamp(pg["created_at"]) != _normalize_timestamp(src["created_at"]):
            raise MigrationValidationError(
                f"Validation failed: created_at mismatch for user_id '{uid}'."
            )
        if bool(pg["is_active"]) != src["is_active"]:
            raise MigrationValidationError(
                f"Validation failed: is_active mismatch for user_id '{uid}'."
            )


def migrate_users(sqlite_path: Path, postgres_dsn: str) -> dict[str, int]:
    """Migrate all SQLite `users` rows into PostgreSQL in a single atomic transaction."""
    ddl_path = config.BASE_DIR / "migrations" / "001_create_users.sql"
    ddl_sql = ddl_path.read_text(encoding="utf-8")

    source_rows = _load_sqlite_users(sqlite_path)
    _check_source_collisions(source_rows)

    source_count = len(source_rows)
    inserted_count = 0

    with get_pg_connection(postgres_dsn) as conn_pg:
        try:
            with conn_pg.cursor() as cur:
                cur.execute(ddl_sql)

                cur.execute(
                    """
                    SELECT user_id, username, email, password_hash, created_at, is_active
                    FROM users
                    """
                )
                existing_rows = list(cur.fetchall())

                to_insert, already_matching = _partition_conflicts(source_rows, existing_rows)

                for row in to_insert:
                    cur.execute(
                        """
                        INSERT INTO users (user_id, username, email, password_hash, created_at, is_active)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            row["user_id"],
                            row["username"],
                            row["email"],
                            row["password_hash"],
                            row["created_at"],
                            row["is_active"],
                        ),
                    )
                    if cur.rowcount != 1:
                        raise MigrationValidationError(
                            f"Insert failed for user_id '{row['user_id']}' (rowcount={cur.rowcount})."
                        )
                    inserted_count += 1

                cur.execute(
                    """
                    SELECT user_id, username, email, password_hash, created_at, is_active
                    FROM users
                    """
                )
                target_rows = list(cur.fetchall())
                _validate_target_rows(source_rows, target_rows)

            # Commit ONLY after DDL, all inserts, and every validation check succeed.
            conn_pg.commit()
        except Exception:
            conn_pg.rollback()
            raise

    return {
        "source_count": source_count,
        "inserted_count": inserted_count,
        "skipped_existing": len(already_matching),
        "target_total": len(target_rows),
    }


def main() -> int:
    dsn = config.get_supabase_db_url()
    if not dsn:
        print(
            "ERROR: SUPABASE_DB_URL is not set. Add it to .env or environment first.",
            file=sys.stderr,
        )
        return 1

    sqlite_path = config.USERS_DB_PATH
    backup_file = backup_sqlite_db(sqlite_path)
    print(f"SQLite backup created: {backup_file}")

    stats = migrate_users(sqlite_path, dsn)
    print(
        f"Migration complete: source={stats['source_count']}, "
        f"inserted={stats['inserted_count']}, "
        f"skipped_existing={stats['skipped_existing']}, "
        f"target_total={stats['target_total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
