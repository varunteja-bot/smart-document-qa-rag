"""FastAPI dependency providers (overridable in tests)."""

from __future__ import annotations

from chromadb.api.models.Collection import Collection
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.database.chroma_client import get_collection
from backend.security.auth import (
    InvalidCredentialsError,
    UserRecord,
    UserStore,
    verify_access_token,
)

_BEARER_SCHEME = HTTPBearer(auto_error=False)


def get_active_collection() -> Collection:
    """Provide the active ChromaDB collection for request handlers."""
    return get_collection()


def get_user_store() -> UserStore:
    """Provide the SQLite user store (overridable in tests)."""
    return UserStore()


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER_SCHEME),
    user_store: UserStore = Depends(get_user_store),
) -> UserRecord:
    """Authenticate Bearer token and return the active `UserRecord`."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide a Bearer access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        claims = verify_access_token(credentials.credentials)
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = user_store.get_user_by_id(claims["user_id"])
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or inactive.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
