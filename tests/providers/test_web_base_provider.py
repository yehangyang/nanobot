# tests/providers/test_web_base_provider.py
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk
from nanobot.providers.web_session_auth import WebSessionExpiredError
from nanobot.providers.base import LLMResponse


def _future_token() -> dict:
    expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    return {"cookie": "test-cookie", "saved_at": "2026-01-01T00:00:00+00:00", "expires_at": expires}


def _past_token() -> dict:
    expires = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    return {"cookie": "old-cookie", "saved_at": "2026-01-01T00:00:00+00:00", "expires_at": expires}


def _make_sse_body(events: list[dict]) -> bytes:
    lines = []
    for event in events:
        lines.append(f"data: {json.dumps(event)}")
        lines.append("")
    lines.append("data: [DONE]")
    lines.append("")
    return "\n".join(lines).encode()


class ConcreteProvider(WebSessionProvider):
    """Minimal concrete implementation for testing the base class."""

    def __init__(self, storage_dir, sse_events: list[dict] | None = None):
        super().__init__(provider_name="test_web", default_model="test-model", storage_dir=storage_dir)
        self._sse_events = sse_events or []

    def _build_request(self, *, messages, tools, model, token, **kwargs):
        return "https://example.com/api", {"Authorization": f"Bearer {token['cookie']}"}, {"messages": messages}

    def _parse_sse_event(self, event: dict) -> WebSSEChunk | None:
        if event.get("type") == "content":
            return WebSSEChunk(content_delta=event["text"])
        if event.get("type") == "done":
            return WebSSEChunk(finish_reason="stop", is_done=True)
        return None

    def get_default_model(self) -> str:
        return self.default_model


def _make_response(status_code: int, content: bytes = b"") -> httpx.Response:
    """Create an httpx.Response with a dummy request attached (required for raise_for_status)."""
    request = httpx.Request("POST", "https://example.com/api")
    return httpx.Response(status_code, content=content, request=request)


def _make_async_client_mock(mock_response: httpx.Response):
    """Build a mock httpx.AsyncClient that returns mock_response from client.stream(...)."""
    mock_client = MagicMock()

    @asynccontextmanager
    async def _stream_ctx(*args, **kwargs):
        yield mock_response

    mock_client.stream = MagicMock(side_effect=_stream_ctx)

    mock_client_ctx = AsyncMock()
    mock_client_ctx.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client_ctx.__aexit__ = AsyncMock(return_value=False)
    return mock_client_ctx


async def test_chat_raises_when_no_token(tmp_path):
    provider = ConcreteProvider(storage_dir=tmp_path)
    with pytest.raises(WebSessionExpiredError):
        await provider.chat([{"role": "user", "content": "hi"}])


async def test_chat_raises_when_token_expired(tmp_path):
    provider = ConcreteProvider(storage_dir=tmp_path)
    provider._auth.save("test_web", _past_token())
    with pytest.raises(WebSessionExpiredError):
        await provider.chat([{"role": "user", "content": "hi"}])


async def test_chat_returns_llm_response_on_success(tmp_path):
    provider = ConcreteProvider(storage_dir=tmp_path)
    provider._auth.save("test_web", _future_token())

    sse_events = [
        {"type": "content", "text": "Hello"},
        {"type": "content", "text": " world"},
        {"type": "done"},
    ]

    mock_response = _make_response(200)
    mock_client_ctx = _make_async_client_mock(mock_response)

    async def fake_iter(response):
        for event in sse_events:
            yield event

    with patch("httpx.AsyncClient", return_value=mock_client_ctx), \
         patch("nanobot.providers.web_base_provider.iter_sse", side_effect=fake_iter):
        result = await provider.chat([{"role": "user", "content": "hi"}])

    assert isinstance(result, LLMResponse)
    assert result.content == "Hello world"
    assert result.finish_reason == "stop"


async def test_chat_raises_on_401(tmp_path):
    provider = ConcreteProvider(storage_dir=tmp_path)
    provider._auth.save("test_web", _future_token())

    mock_response = _make_response(401, b"Unauthorized")
    mock_client_ctx = _make_async_client_mock(mock_response)

    async def fake_iter(response):
        return
        yield  # make it a generator

    with patch("httpx.AsyncClient", return_value=mock_client_ctx), \
         patch("nanobot.providers.web_base_provider.iter_sse", side_effect=fake_iter):
        with pytest.raises(WebSessionExpiredError):
            await provider.chat([{"role": "user", "content": "hi"}])


async def test_chat_stream_calls_on_content_delta(tmp_path):
    provider = ConcreteProvider(storage_dir=tmp_path)
    provider._auth.save("test_web", _future_token())

    sse_events = [{"type": "content", "text": "Hi"}, {"type": "done"}]
    mock_response = _make_response(200)
    mock_client_ctx = _make_async_client_mock(mock_response)

    deltas: list[str] = []

    async def fake_iter(response):
        for event in sse_events:
            yield event

    async def capture(text: str) -> None:
        deltas.append(text)

    with patch("httpx.AsyncClient", return_value=mock_client_ctx), \
         patch("nanobot.providers.web_base_provider.iter_sse", side_effect=fake_iter):
        result = await provider.chat_stream(
            [{"role": "user", "content": "hi"}],
            on_content_delta=capture,
        )

    assert deltas == ["Hi"]
    assert result.content == "Hi"


async def test_logout_clears_token(tmp_path):
    provider = ConcreteProvider(storage_dir=tmp_path)
    provider._auth.save("test_web", _future_token())
    provider.logout()
    assert provider._auth.load("test_web") is None
