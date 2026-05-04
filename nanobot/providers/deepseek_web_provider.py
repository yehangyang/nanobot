# nanobot/providers/deepseek_web_provider.py
"""DeepSeek web provider — connects to chat.deepseek.com internal API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"

# Endpoint discovered via browser DevTools at chat.deepseek.com.
# Verify and update if the API changes.
_API_URL = "https://chat.deepseek.com/api/v0/chat/completions"
_DEFAULT_MODEL = "deepseek-web/deepseek-chat"


class DeepSeekWebProvider(WebSessionProvider):
    """Provider using DeepSeek's web session cookie for free-tier access."""

    def __init__(
        self,
        default_model: str = _DEFAULT_MODEL,
        storage_dir: Path = _DEFAULT_STORAGE_DIR,
    ) -> None:
        super().__init__(
            provider_name="deepseek_web",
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
        model_id = model.removeprefix("deepseek-web/")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Cookie": token["cookie"],
        }
        body: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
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

        usage_raw = event.get("usage")
        usage = None
        if usage_raw:
            usage = {
                "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
                "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
                "total_tokens": int(usage_raw.get("total_tokens") or 0),
            }

        return WebSSEChunk(
            content_delta=content_delta or None,
            finish_reason=finish_reason,
            usage=usage,
            is_done=finish_reason is not None,
        )
