"""Shared pytest fixtures providing isolated temp ChromaDB, DATA_DIR, and UserStore."""

from __future__ import annotations

import os
from pathlib import Path

# Keep Hugging Face / Transformers offline during tests so local cached models load fast.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.api.dependencies import get_active_collection, get_user_store
from backend.api.main import app
from backend.security.auth import UserStore
from backend.services.cache import QUERY_CACHE


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated temp ChromaDB collection, DATA_DIR, and UserStore per test."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir = tmp_path / "chroma"
    users_db = tmp_path / "users.db"

    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "USERS_DB_PATH", users_db)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(name="documents")
    user_store = UserStore(db_path=users_db)
    QUERY_CACHE.clear()

    yield {
        "tmp_path": tmp_path,
        "data_dir": data_dir,
        "collection": collection,
        "user_store": user_store,
    }

    QUERY_CACHE.clear()


@pytest.fixture()
def api_client(isolated_env):
    """FastAPI TestClient wired to isolated temp storage and user database."""
    app.dependency_overrides[get_active_collection] = lambda: isolated_env["collection"]
    app.dependency_overrides[get_user_store] = lambda: isolated_env["user_store"]
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
