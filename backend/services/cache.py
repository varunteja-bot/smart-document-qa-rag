"""Thread-safe TTL query result cache with per-user invalidation."""

from __future__ import annotations

import threading
import time
from typing import Any

from backend import config


class TTLCache:
    """In-memory TTL cache safe against cross-user reads and stale post-ingest data."""

    def __init__(self, max_size: int | None = None, ttl_seconds: int | None = None) -> None:
        self.max_size = max_size if max_size is not None else config.QUERY_CACHE_MAX_SIZE
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else config.QUERY_CACHE_TTL_SECONDS
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        if self.ttl_seconds <= 0 or self.max_size <= 0:
            return
        now = time.monotonic()
        with self._lock:
            if len(self._store) >= self.max_size and key not in self._store:
                # Evict oldest expiring entry first.
                oldest_key = min(self._store, key=lambda k: self._store[k][0])
                del self._store[oldest_key]
            self._store[key] = (now + self.ttl_seconds, value)

    def invalidate_prefix(self, prefix: str) -> None:
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for key in keys:
                del self._store[key]

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


QUERY_CACHE = TTLCache()
