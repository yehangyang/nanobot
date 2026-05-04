# nanobot/providers/doubao_web_provider.py
"""Doubao web provider — connects to doubao.com internal API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"
_API_URL = "https://www.doubao.com/api/chat/stream"  # Verify via DevTools
_DEFAULT_MODEL = "doubao-web/doubao-pro-32k"


class DoubaoWebProvider(WebSessionProvider):
    """Provider using Doubao web session cookie for free-tier access."""

    def __init__(self, default_model: str = _DEFAULT_MODEL, storage_dir: Path = _DEFAULT_STORAGE_DIR) -> None:
        super().__init__(provider_name="doubao_web", default_model=default_model, storage_dir=storage_dir)

    def _build_request(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str,
        token: dict,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None,
        tool_choice: str | dict | None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        model_id = model.removeprefix("doubao-web/")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "Cookie": token["cookie"]}
        body: dict[str, Any] = {"model": model_id, "messages": messages, "stream": True, "max_tokens": max_tokens}
        return _API_URL, headers, body

    def _parse_sse_event(self, event: dict[str, Any]) -> WebSSEChunk | None:
        choices = event.get("choices")
        if not choices:
            return None
        choice = choices[0]
        delta = choice.get("delta") or {}
        content_delta = delta.get("content") or ""
        finish_reason = choice.get("finish_reason")
        if not content_delta and not finish_reason:
            return None
        return WebSSEChunk(
            content_delta=content_delta or None,
            finish_reason=finish_reason,
            is_done=finish_reason is not None,
        )
