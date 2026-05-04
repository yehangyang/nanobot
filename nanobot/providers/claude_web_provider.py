# nanobot/providers/claude_web_provider.py
"""Claude.ai web provider — connects to claude.ai internal API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"

# Endpoint: verify via DevTools at claude.ai before relying on this URL.
_API_URL = "https://claude.ai/api/append_message"
_DEFAULT_MODEL = "claude-web/claude-sonnet-4-5"


class ClaudeWebProvider(WebSessionProvider):
    """Provider using Claude.ai session cookie for free-tier access."""

    def __init__(
        self,
        default_model: str = _DEFAULT_MODEL,
        storage_dir: Path = _DEFAULT_STORAGE_DIR,
    ) -> None:
        super().__init__(
            provider_name="claude_web",
            default_model=default_model,
            storage_dir=storage_dir,
        )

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
        model_id = model.removeprefix("claude-web/")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Cookie": token["cookie"],
        }
        user_messages = [m for m in messages if m["role"] != "system"]
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        body: dict[str, Any] = {
            "model": model_id,
            "messages": user_messages,
            "system": system,
            "stream": True,
            "max_tokens": max_tokens,
        }
        return _API_URL, headers, body

    def _parse_sse_event(self, event: dict[str, Any]) -> WebSSEChunk | None:
        event_type = event.get("type")
        if event_type == "content_block_delta":
            delta = event.get("delta") or {}
            text = delta.get("text") or ""
            return WebSSEChunk(content_delta=text or None)
        if event_type == "message_stop":
            return WebSSEChunk(finish_reason="stop", is_done=True)
        if event_type == "message_delta":
            delta = event.get("delta") or {}
            stop_reason = delta.get("stop_reason")
            if stop_reason:
                return WebSSEChunk(finish_reason=stop_reason, is_done=True)
        return None
