# nanobot/providers/web_base_provider.py
from __future__ import annotations

import json as _json
from abc import abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from nanobot.providers.openai_responses import iter_sse
from nanobot.providers.web_session_auth import WebSessionAuth, WebSessionExpiredError

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"


@dataclass
class WebSSEChunk:
    """Parsed result from a single SSE event."""

    content_delta: str | None = None
    tool_call_id: str | None = None
    tool_call_name: str | None = None
    tool_call_args_delta: str | None = None
    finish_reason: str | None = None
    usage: dict | None = None
    is_done: bool = False


class WebSessionProvider(LLMProvider):
    """Abstract base for providers that authenticate via browser session tokens."""

    def __init__(
        self,
        provider_name: str,
        default_model: str,
        storage_dir: Path = _DEFAULT_STORAGE_DIR,
    ) -> None:
        super().__init__(api_key=None, api_base=None)
        self._provider_name = provider_name
        self.default_model = default_model
        self._auth = WebSessionAuth(storage_dir=storage_dir)

    def get_default_model(self) -> str:
        return self.default_model

    @abstractmethod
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
        """Return (url, headers, body) for the provider request."""

    @abstractmethod
    def _parse_sse_event(self, event: dict[str, Any]) -> WebSSEChunk | None:
        """Parse one SSE event dict. Return None to skip, WebSSEChunk otherwise."""

    async def _get_token(self) -> dict:
        token = self._auth.load(self._provider_name)
        slug = self._provider_name.replace("_", "-")
        if not token:
            raise WebSessionExpiredError(
                f"Not logged in. Run: nanobot provider login {slug}"
            )
        if self._auth.is_expired(token):
            raise WebSessionExpiredError(
                f"Session expired. Run: nanobot provider login {slug}"
            )
        return token

    async def _do_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None,
        tool_choice: str | dict | None,
        on_content_delta: Callable[[str], Awaitable[None]] | None,
    ) -> LLMResponse:
        token = await self._get_token()
        url, headers, body = self._build_request(
            messages=messages,
            tools=tools,
            model=model,
            token=token,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            tool_choice=tool_choice,
        )

        content = ""
        finish_reason = "stop"
        usage: dict = {}
        tool_call_buffers: dict[str, dict] = {}
        tool_calls: list[ToolCallRequest] = []

        timeout = httpx.Timeout(120.0, connect=30.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            async with client.stream("POST", url, headers=headers, json=body) as response:
                slug = self._provider_name.replace("_", "-")
                if response.status_code == 401:
                    raise WebSessionExpiredError(
                        f"Session expired. Run: nanobot provider login {slug}"
                    )
                response.raise_for_status()

                async for event in iter_sse(response):
                    chunk = self._parse_sse_event(event)
                    if chunk is None:
                        continue

                    if chunk.content_delta:
                        content += chunk.content_delta
                        if on_content_delta:
                            await on_content_delta(chunk.content_delta)

                    if chunk.tool_call_id and chunk.tool_call_name:
                        tool_call_buffers[chunk.tool_call_id] = {
                            "name": chunk.tool_call_name,
                            "args": "",
                        }
                    if chunk.tool_call_id and chunk.tool_call_args_delta:
                        if chunk.tool_call_id in tool_call_buffers:
                            tool_call_buffers[chunk.tool_call_id]["args"] += chunk.tool_call_args_delta

                    if chunk.finish_reason:
                        finish_reason = chunk.finish_reason

                    if chunk.usage:
                        usage = chunk.usage

                    if chunk.is_done:
                        break

        for tc_id, buf in tool_call_buffers.items():
            try:
                args = _json.loads(buf["args"] or "{}")
            except Exception:
                args = {"raw": buf["args"]}
            tool_calls.append(ToolCallRequest(id=tc_id, name=buf["name"], arguments=args))

        return LLMResponse(
            content=content or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict | None = None,
    ) -> LLMResponse:
        return await self._do_request(
            messages=messages,
            tools=tools,
            model=model or self.default_model,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            tool_choice=tool_choice,
            on_content_delta=None,
        )

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict | None = None,
        on_content_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        return await self._do_request(
            messages=messages,
            tools=tools,
            model=model or self.default_model,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            tool_choice=tool_choice,
            on_content_delta=on_content_delta,
        )

    async def login(
        self,
        print_fn: Callable[[str], None] | None = None,
        prompt_fn: Callable[[str], str] | None = None,
    ) -> None:
        raise NotImplementedError(f"Login not implemented for {self._provider_name}")

    def logout(self) -> None:
        self._auth.clear(self._provider_name)
