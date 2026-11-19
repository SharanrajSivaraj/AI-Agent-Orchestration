"""Write local JSON-lines execution events with basic secret redaction.

Each log line is one JSON object, which is easy to inspect manually or process
later. The logger creates its destination folder if needed and protects common
credential patterns before recording user/model/tool data.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SECRET_KEY_PARTS = ("api_key", "apikey", "token", "password", "secret", "authorization")
_SECRET_VALUE_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|token|password|secret|authorization)(\s*[:=]\s*)([^\s,;]+)"
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")


class StructuredLogger:
    """Append sanitized structured events to a private local log file."""

    def __init__(self, path: str | Path) -> None:
        """Create the log directory and prepare a lock for concurrent writes."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()

    def log(self, event: str, *, execution_id: str | None = None, **details: Any) -> None:
        """Write one timestamped event after recursively removing secret values."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "execution_id": execution_id,
            "event": event,
            "details": _redact(details),
        }
        line = json.dumps(entry, ensure_ascii=False, default=_json_fallback)
        # A single lock keeps each JSON object on its own line if multiple UI
        # sessions append events at the same time.
        with self._write_lock, self.path.open("a", encoding="utf-8") as log_file:
            log_file.write(line + "\n")


def _redact(value: Any) -> Any:
    """Mask common secrets in nested mappings, collections, and plain strings."""
    if isinstance(value, dict):
        safe: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            normalized_key = key_text.lower().replace("-", "_")
            if any(part in normalized_key for part in _SECRET_KEY_PARTS):
                safe[key_text] = "[REDACTED]"
            else:
                safe[key_text] = _redact(item)
        return safe
    if isinstance(value, (list, tuple, set)):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        text = _SECRET_VALUE_PATTERN.sub(r"\1\2[REDACTED]", value)
        return _BEARER_PATTERN.sub("Bearer [REDACTED]", text)
    return value


def _json_fallback(value: Any) -> str:
    """Convert simple dataclasses and other diagnostic values into safe text."""
    if hasattr(value, "__dict__"):
        return repr(value)
    return str(value)
