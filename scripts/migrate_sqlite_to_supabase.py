"""Idempotent migration script: SQLite (`users.db`) -> Supabase PostgreSQL.

Usage:
    python -m scripts.migrate_sqlite_to_supabase

Requires `SUPABASE_DB_URL` to be set in environment or `.env`.
Preserves existing `user_id`s, `bcrypt` password hashes, and timestamps without
rehashing or duplicating rows. Never prints credentials or password hashes.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from backend import config
from backend.database.postgres import get_pg_connection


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


def migrate_users(sqlite_path: Path, postgres_dsn: str) -> dict[str, int]:
    """Migrate all rows from SQLite `users` into PostgreSQL `users` safely."""
    ddl_path = config.BASE_DIR / "migrations" / "001_create_users.sql"
    ddl_sql = ddl_path.read_text(encoding="utf-8")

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

    source_count = len(rows)
    inserted_count = 0

    with get_pg_connection(postgres_dsn) as conn_pg:
        with conn_pg.cursor() as cur:
            cur.execute(ddl_sql)
            for row in rows:
                cur.execute(
                    """
                    INSERT INTO users (user_id, username, email, password_hash, created_at, is_active)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (user_id) DO NOTHING
                    """,
                    (
                        str(row["user_id"]),
                        str(row["username"]).strip().lower(),
                        str(row["email"]).strip().lower(),
                        str(row["password_hash"]),
                        str(row["created_at"]),
                        bool(row["is_active"]),
                    ),
                )
                if cur.rowcount == 1:
                    inserted_count += 1
        conn_pg.commit()

        # Validation: verify every source user exists with matching username & email
        with conn_pg.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM users")
            target_total = int(cur.fetchone()["cnt"])

            cur.execute("SELECT user_id, username, email, is_active FROM users")
            pg_by_id = {r["user_id"]: r for r in cur.fetchall()}

    for row in rows:
        uid = str(row["user_id"])
        if uid not in pg_by_id:
            raise RuntimeError(f"Validation failed: missing user_id {uid} in PostgreSQL")
        pg_row = pg_by_id[uid]
        if pg_row["username"] != str(row["username"]).strip().lower():
            raise RuntimeError(f"Validation failed: username mismatch for {uid}")
        if pg_row["email"] != str(row["email"]).strip().lower():
            raise RuntimeError(f"Validation failed: email mismatch for {uid}")

    return {
        "source_count": source_count,
        "inserted_count": inserted_count,
        "skipped_existing": source_count - inserted_count,
        "target_total": target_total,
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
