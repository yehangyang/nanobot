# nanobot/providers/web_session_auth.py
from __future__ import annotations

import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"


class WebSessionExpiredError(RuntimeError):
    """Raised when a web session token is missing or expired."""


class WebSessionAuth:
    """Persist and validate session tokens for web-based providers."""

    def __init__(self, storage_dir: Path = _DEFAULT_STORAGE_DIR) -> None:
        self._dir = storage_dir

    def _path(self, provider: str) -> Path:
        return self._dir / f"{provider}.json"

    def load(self, provider: str) -> dict | None:
        path = self._path(provider)
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def save(self, provider: str, token: dict) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._path(provider)
        path.write_text(json.dumps(token))
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)

    def clear(self, provider: str) -> None:
        path = self._path(provider)
        if path.exists():
            path.unlink()

    def is_expired(self, token: dict) -> bool:
        expires_at = token.get("expires_at")
        if not expires_at:
            return False
        expiry = datetime.fromisoformat(expires_at)
        return datetime.now(timezone.utc) >= expiry
