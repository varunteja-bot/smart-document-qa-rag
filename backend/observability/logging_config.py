"""Structured JSON logging and per-request trace ID propagation."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from backend import config

_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)


def set_request_id(request_id: str) -> contextvars.Token[str]:
    """Bind a request ID to the current execution context."""
    return _REQUEST_ID_CTX.set(request_id or "-")


def reset_request_id(token: contextvars.Token[str]) -> None:
    """Restore the previous request ID context."""
    _REQUEST_ID_CTX.reset(token)


def get_request_id() -> str:
    """Return the active request ID for the current context."""
    return _REQUEST_ID_CTX.get()


class _JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": get_request_id(),
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str = "rag_platform") -> logging.Logger:
    """Return a configured structured logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
        logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a structured JSON event while never logging secrets."""
    sanitized = {
        k: v
        for k, v in fields.items()
        if all(secret not in k.lower() for secret in ("password", "secret", "token", "api_key"))
    }
    logger.log(level, event, extra={"extra_fields": {"event": event, **sanitized}})
