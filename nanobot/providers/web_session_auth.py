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
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    def save(self, provider: str, token: dict) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._path(provider)
        data = json.dumps(token)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, data.encode())
        finally:
            os.close(fd)

    def clear(self, provider: str) -> None:
        path = self._path(provider)
        if path.exists():
            path.unlink()

    def is_expired(self, token: dict) -> bool:
        expires_at = token.get("expires_at")
        if not expires_at:
            return False
        try:
            expiry = datetime.fromisoformat(expires_at)
        except ValueError:
            return True
        return datetime.now(timezone.utc) >= expiry
