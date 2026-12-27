"""Centralized configuration loaded from environment variables.

Using a single config module prevents hardcoded paths, duplicated model names,
and accidental exposure of secrets across the codebase.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

# Resolve paths relative to the project root so scripts work from any CWD.
BASE_DIR = Path(__file__).resolve().parent.parent

# Load variables from .env without overriding already-set system env vars.
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

# Process-local fallback secret used only when AUTH_SECRET_KEY is not set in env.
_EPHEMERAL_AUTH_SECRET = secrets.token_urlsafe(32)


def _resolve_path(env_var: str, default_relative: str) -> Path:
    raw = os.getenv(env_var, default_relative).strip()
    path = Path(raw)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def _get_int(env_var: str, default: int) -> int:
    raw = os.getenv(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(env_var: str, default: float) -> float:
    raw = os.getenv(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_optional_float(env_var: str, default: float | None = None) -> float | None:
    raw = os.getenv(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# Storage paths
CHROMA_DB_DIR: Path = _resolve_path("CHROMA_DB_DIR", "chroma_db")
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "documents").strip() or "documents"
DATA_DIR: Path = _resolve_path("DATA_DIR", "data")

# Model identifiers (preserve embedding model for existing 384-d ChromaDB vectors!)
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
RERANKER_MODEL: str = (
    os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
)
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# Retrieval & chunking defaults
DEFAULT_TOP_K: int = _get_int("DEFAULT_TOP_K", 5)
DEFAULT_FINAL_K: int = _get_int("DEFAULT_FINAL_K", 3)
DISTANCE_THRESHOLD: float = _get_float("DISTANCE_THRESHOLD", 1.5)
# RRF smoothing constant (Cormack et al., 2009): dampens extreme rank #1 bias so
# chunks consistently ranked high by multiple retrievers float to the top.
RRF_K: int = _get_int("RRF_K", 60)
BM25_TOP_K: int = _get_int("BM25_TOP_K", 10)
MULTI_QUERY_COUNT: int = _get_int("MULTI_QUERY_COUNT", 3)
DEFAULT_RETRIEVAL_MODE: str = os.getenv("DEFAULT_RETRIEVAL_MODE", "hybrid_rrf").strip()
CHUNK_SIZE: int = _get_int("CHUNK_SIZE", 500)
CHUNK_OVERLAP_SENTENCES: int = _get_int("CHUNK_OVERLAP_SENTENCES", 1)

# Security & generation limits
MAX_UPLOAD_MB: int = _get_int("MAX_UPLOAD_MB", 25)
MAX_UPLOAD_BYTES: int = MAX_UPLOAD_MB * 1024 * 1024
MAX_CHAT_HISTORY_TURNS: int = _get_int("MAX_CHAT_HISTORY_TURNS", 6)
MAX_CONTEXT_CHARS: int = _get_int("MAX_CONTEXT_CHARS", 8000)
MIN_RERANK_SCORE: float | None = _get_optional_float("MIN_RERANK_SCORE", None)

# Supported document extensions
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt", ".csv", ".xlsx", ".pptx")
TABULAR_ROWS_PER_CHUNK: int = _get_int("TABULAR_ROWS_PER_CHUNK", 15)

# Optional FastAPI backend URL (e.g., http://127.0.0.1:8000)
API_BASE_URL: str = os.getenv("API_BASE_URL", "").strip().rstrip("/")

# Authentication, security, caching & observability (Phase 8)
USERS_DB_PATH: Path = _resolve_path("USERS_DB_PATH", "users.db")
DB_CONNECT_TIMEOUT: int = _get_int("DB_CONNECT_TIMEOUT", 10)
AUTH_TOKEN_TTL_SECONDS: int = _get_int("AUTH_TOKEN_TTL_SECONDS", 86400)
QUERY_CACHE_TTL_SECONDS: int = _get_int("QUERY_CACHE_TTL_SECONDS", 300)
QUERY_CACHE_MAX_SIZE: int = _get_int("QUERY_CACHE_MAX_SIZE", 128)
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"


def get_supabase_db_url() -> str | None:
    """Return SUPABASE_DB_URL (or DATABASE_URL fallback) without ever logging it."""
    raw = os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL") or ""
    cleaned = raw.strip()
    return cleaned if cleaned else None


def is_postgres_enabled() -> bool:
    """Return True when a PostgreSQL connection string is configured."""
    return get_supabase_db_url() is not None


def get_auth_secret_key() -> str:
    """Return AUTH_SECRET_KEY from env, or an ephemeral per-process secret."""
    configured = os.getenv("AUTH_SECRET_KEY", "").strip()
    return configured if configured else _EPHEMERAL_AUTH_SECRET


def get_gemini_api_key() -> str | None:
    """Return GEMINI_API_KEY (or GOOGLE_API_KEY fallback) without logging it."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return key.strip() if key else None
