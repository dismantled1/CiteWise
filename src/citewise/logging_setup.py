"""Structured logging configuration with secret redaction and query fingerprinting."""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from typing import Any

from citewise.config import get_settings

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{12,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\btvly-[A-Za-z0-9_\-]{8,}"), "[REDACTED_TAVILY_KEY]"),
    (re.compile(r"(?i)([?&](?:api_?key|key|token)=)[^&\s'\"]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(x-api-key['\"]?\s*[:=]\s*['\"]?)[^\s,'\"]+"), r"\1[REDACTED]"),
)


def redact_secrets(text: str) -> str:
    """Mask common API key, token, and Authorization header patterns in log output."""
    masked = text
    for pattern, repl in _SECRET_PATTERNS:
        masked = pattern.sub(repl, masked)
    return masked


def query_fingerprint(text: str) -> str:
    """Return a non-reversible fingerprint (length + SHA-256 prefix) safe for logs."""
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"len={len(text)} sha256={digest}"


class _StructuredFormatter(logging.Formatter):
    """JSON-like structured log formatter with secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_secrets(record.getMessage()),
        }
        if record.exc_info and record.exc_info[0] is not None:
            base["exception"] = redact_secrets(self.formatException(record.exc_info))
        return str(base)


def setup_logging() -> None:
    """Configure root logger with structured output to stderr."""
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_StructuredFormatter())

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers on repeated calls
    if not root.handlers:
        root.addHandler(handler)
