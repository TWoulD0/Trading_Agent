"""Logging setup: UTC timestamps and secret redaction.

Every record goes through a redaction filter so that values after words like
``password``, ``login``, ``account`` or ``api_key`` never reach a log.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

_SECRET_KEYS = r"password|passwd|pwd|login|account|api[_-]?key|token|secret"
_SECRET_RE = re.compile(rf"(?i)\b({_SECRET_KEYS})(\s*[=:]\s*|\s+)(['\"]?)([^\s'\",;]+)")
REDACTED = "***REDACTED***"


def redact(text: str) -> str:
    """Replace values that follow secret-like keys with a fixed marker."""
    return _SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}{REDACTED}", text)


class RedactingFilter(logging.Filter):
    """Redact secrets from the final message of every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        record.msg = redact(message)
        record.args = None
        return True


class UTCFormatter(logging.Formatter):
    converter = time.gmtime

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s.%(msecs)03dZ %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )


class JsonLinesFormatter(logging.Formatter):
    """One JSON object per line, UTC time."""

    converter = time.gmtime

    def format(self, record: logging.LogRecord) -> str:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S", self.converter(record.created))
        payload = {
            "ts": f"{ts}.{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure the ``ai_trader`` logger. Safe to call more than once."""
    root = logging.getLogger("ai_trader")
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.propagate = False

    console = logging.StreamHandler()
    console.setFormatter(UTCFormatter())
    console.addFilter(RedactingFilter())
    root.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(JsonLinesFormatter())
        file_handler.addFilter(RedactingFilter())
        root.addHandler(file_handler)
    return root
