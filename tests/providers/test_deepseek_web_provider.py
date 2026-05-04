# tests/providers/test_deepseek_web_provider.py
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from nanobot.providers.deepseek_web_provider import DeepSeekWebProvider
from nanobot.providers.web_session_auth import WebSessionExpiredError


def _future_token() -> dict:
    expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    return {"cookie": "ds_session=abc123", "saved_at": "2026-01-01T00:00:00+00:00", "expires_at": expires}


def _make_openai_sse(text: str) -> bytes:
    events = [
        {"choices": [{"delta": {"content": text}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    lines = []
    for event in events:
        lines.append(f"data: {json.dumps(event)}")
        lines.append("")
    lines.append("data: [DONE]")
    lines.append("")
    return "\n".join(lines).encode()


def test_provider_name_and_default_model():
    p = DeepSeekWebProvider()
    assert p._provider_name == "deepseek_web"
    assert "deepseek" in p.get_default_model().lower()


def test_build_request_includes_auth_header(tmp_path):
    p = DeepSeekWebProvider(storage_dir=tmp_path)
    token = {"cookie": "ds_session=abc"}
    url, headers, body = p._build_request(
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        model="deepseek-web/deepseek-chat",
        token=token,
        max_tokens=1024,
        temperature=0.7,
        reasoning_effort=None,
        tool_choice=None,
    )
    assert url.startswith("https://")
    assert "deepseek" in url
    assert "Cookie" in headers or "Authorization" in headers
    assert body["stream"] is True


async def test_chat_returns_content(tmp_path):
    p = DeepSeekWebProvider(storage_dir=tmp_path)
    p._auth.save("deepseek_web", _future_token())

    sse_events = [
        {"choices": [{"delta": {"content": "Hello!"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]

    request = httpx.Request("POST", "https://chat.deepseek.com/api/v0/chat/completions")
    mock_response = httpx.Response(200, content=b"", request=request)

    mock_client = MagicMock()

    @asynccontextmanager
    async def _stream_ctx(*args, **kwargs):
        yield mock_response

    mock_client.stream = MagicMock(side_effect=_stream_ctx)

    mock_client_ctx = AsyncMock()
    mock_client_ctx.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client_ctx.__aexit__ = AsyncMock(return_value=False)

    async def fake_iter(response):
        for event in sse_events:
            yield event

    with patch("httpx.AsyncClient", return_value=mock_client_ctx), \
         patch("nanobot.providers.web_base_provider.iter_sse", side_effect=fake_iter):
        result = await p.chat([{"role": "user", "content": "hi"}])

    assert result.content == "Hello!"
    assert result.finish_reason == "stop"


async def test_chat_raises_on_missing_token(tmp_path):
    p = DeepSeekWebProvider(storage_dir=tmp_path)
    with pytest.raises(WebSessionExpiredError):
        await p.chat([{"role": "user", "content": "hi"}])


def test_deepseek_web_is_registered():
    from nanobot.providers.registry import find_by_name
    spec = find_by_name("deepseek_web")
    assert spec is not None
    assert spec.backend == "web_session"
    assert spec.is_web is True
    assert spec.supports_tool_calls is False
