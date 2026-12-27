"""User registration, bcrypt password hashing, and signed bearer tokens.

Supports:
- Supabase PostgreSQL (`SUPABASE_DB_URL`) as the primary production database.
- SQLite (`USERS_DB_PATH` / explicit `db_path`) for isolated tests & offline dev.
"""

from __future__ import annotations

import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from backend import config
from backend.database.postgres import DatabaseConnectionError, get_pg_connection

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_PG_USERS_DDL = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE INDEX IF NOT EXISTS idx_users_username ON users (username);
CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);
"""


@dataclass(frozen=True)
class UserRecord:
    user_id: str
    username: str
    email: str
    created_at: str
    is_active: bool = True


class AuthError(ValueError):
    """Raised on invalid registration, login, or token errors."""


class InvalidCredentialsError(AuthError):
    """Raised when username/password or bearer token fails verification."""


def _format_created_at(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return str(value)


class UserStore:
    """Relational user store backed by Supabase PostgreSQL or SQLite fallback."""

    def __init__(
        self,
        db_path: Path | None = None,
        postgres_dsn: str | None = None,
    ) -> None:
        resolved_dsn = (postgres_dsn or "").strip() or (
            None if db_path is not None else config.get_supabase_db_url()
        )
        self._postgres_dsn: str | None = resolved_dsn
        self.backend: str = "postgresql" if resolved_dsn else "sqlite"
        self.db_path: Path | None = (
            None if resolved_dsn else Path(db_path or config.USERS_DB_PATH).resolve()
        )
        self._init_schema()

    def _connect_sqlite(self) -> sqlite3.Connection:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        if self.backend == "postgresql":
            with get_pg_connection(self._postgres_dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(_PG_USERS_DDL)
                conn.commit()
            return

        with self._connect_sqlite() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            conn.commit()

    def register_user(self, username: str, email: str, password: str) -> UserRecord:
        clean_user = (username or "").strip().lower()
        clean_email = (email or "").strip().lower()

        if not _USERNAME_RE.match(clean_user):
            raise AuthError(
                "Username must be 3-32 characters (letters, digits, '.', '_', '-')."
            )
        if not _EMAIL_RE.match(clean_email):
            raise AuthError("Please provide a valid email address.")
        if not password or len(password) < 8:
            raise AuthError("Password must be at least 8 characters long.")

        pw_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc).isoformat()

        if self.backend == "postgresql":
            from psycopg.errors import UniqueViolation

            try:
                with get_pg_connection(self._postgres_dsn) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO users (user_id, username, email, password_hash, created_at, is_active)
                            VALUES (%s, %s, %s, %s, %s, TRUE)
                            """,
                            (user_id, clean_user, clean_email, pw_hash, created_at),
                        )
                    conn.commit()
            except DatabaseConnectionError as exc:
                if isinstance(exc.__cause__, UniqueViolation):
                    raise AuthError("Username or email is already registered.") from exc
                raise
            except UniqueViolation as exc:
                raise AuthError("Username or email is already registered.") from exc
        else:
            try:
                with self._connect_sqlite() as conn:
                    conn.execute(
                        """
                        INSERT INTO users (user_id, username, email, password_hash, created_at, is_active)
                        VALUES (?, ?, ?, ?, ?, 1)
                        """,
                        (user_id, clean_user, clean_email, pw_hash, created_at),
                    )
                    conn.commit()
            except sqlite3.IntegrityError as exc:
                raise AuthError("Username or email is already registered.") from exc

        return UserRecord(
            user_id=user_id,
            username=clean_user,
            email=clean_email,
            created_at=created_at,
            is_active=True,
        )

    def authenticate_user(self, username_or_email: str, password: str) -> UserRecord:
        identifier = (username_or_email or "").strip().lower()
        if not identifier or not password:
            raise InvalidCredentialsError("Username/email and password are required.")

        if self.backend == "postgresql":
            with get_pg_connection(self._postgres_dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT user_id, username, email, password_hash, created_at, is_active
                        FROM users
                        WHERE username = %s OR email = %s
                        """,
                        (identifier, identifier),
                    )
                    row = cur.fetchone()
        else:
            with self._connect_sqlite() as conn:
                row = conn.execute(
                    """
                    SELECT user_id, username, email, password_hash, created_at, is_active
                    FROM users
                    WHERE username = ? OR email = ?
                    """,
                    (identifier, identifier),
                ).fetchone()

        if row is None or not bool(row["is_active"]):
            raise InvalidCredentialsError("Invalid username or password.")

        stored_hash = str(row["password_hash"]).encode("utf-8")
        if not bcrypt.checkpw(password.encode("utf-8"), stored_hash):
            raise InvalidCredentialsError("Invalid username or password.")

        return UserRecord(
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            email=str(row["email"]),
            created_at=_format_created_at(row["created_at"]),
            is_active=bool(row["is_active"]),
        )

    def get_user_by_id(self, user_id: str) -> UserRecord | None:
        if not user_id:
            return None

        if self.backend == "postgresql":
            with get_pg_connection(self._postgres_dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT user_id, username, email, created_at, is_active
                        FROM users
                        WHERE user_id = %s
                        """,
                        (user_id,),
                    )
                    row = cur.fetchone()
        else:
            with self._connect_sqlite() as conn:
                row = conn.execute(
                    """
                    SELECT user_id, username, email, created_at, is_active
                    FROM users
                    WHERE user_id = ?
                    """,
                    (user_id,),
                ).fetchone()

        if row is None or not bool(row["is_active"]):
            return None
        return UserRecord(
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            email=str(row["email"]),
            created_at=_format_created_at(row["created_at"]),
            is_active=bool(row["is_active"]),
        )


def _get_serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(config.get_auth_secret_key(), salt="rag-auth-v1")


def create_access_token(user: UserRecord) -> str:
    """Create an HMAC-SHA256 signed bearer token for `user`."""
    serializer = _get_serializer()
    return serializer.dumps({"sub": user.user_id, "username": user.username})


def verify_access_token(
    token: str,
    max_age: int | None = None,
) -> dict[str, str]:
    """Validate signature and expiration of a bearer token."""
    if not token or not token.strip():
        raise InvalidCredentialsError("Missing authentication token.")
    ttl = max_age if max_age is not None else config.AUTH_TOKEN_TTL_SECONDS
    serializer = _get_serializer()
    try:
        payload = serializer.loads(token.strip(), max_age=ttl)
    except SignatureExpired as exc:
        raise InvalidCredentialsError("Authentication token has expired.") from exc
    except BadSignature as exc:
        raise InvalidCredentialsError("Invalid authentication token.") from exc

    if not isinstance(payload, dict) or "sub" not in payload:
        raise InvalidCredentialsError("Malformed authentication token.")
    return {"user_id": str(payload["sub"]), "username": str(payload.get("username", ""))}
