# tests/providers/test_gemini_web_provider.py
from __future__ import annotations

import pytest

from nanobot.providers.gemini_web_provider import GeminiWebProvider
from nanobot.providers.web_base_provider import WebSSEChunk


def test_provider_name_and_default_model():
    p = GeminiWebProvider()
    assert p._provider_name == "gemini_web"
    assert "gemini" in p.get_default_model().lower()


def test_build_request_uses_bearer_token(tmp_path):
    p = GeminiWebProvider(storage_dir=tmp_path)
    token = {"access_token": "ya29.fake_token", "refresh_token": None, "expires_at": None}
    url, headers, body = p._build_request(
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        model="gemini-web/gemini-2.0-flash",
        token=token,
        max_tokens=1024,
        temperature=0.7,
        reasoning_effort=None,
        tool_choice=None,
    )
    assert "generativelanguage.googleapis.com" in url
    assert headers["Authorization"] == "Bearer ya29.fake_token"
    assert body["stream"] is True
    assert body["model"] == "gemini-2.0-flash"


def test_parse_sse_content_delta():
    p = GeminiWebProvider()
    chunk = p._parse_sse_event({"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]})
    assert chunk is not None
    assert chunk.content_delta == "Hi"
    assert chunk.is_done is False


def test_parse_sse_finish():
    p = GeminiWebProvider()
    chunk = p._parse_sse_event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    assert chunk is not None
    assert chunk.finish_reason == "stop"
    assert chunk.is_done is True


def test_parse_sse_no_choices_returns_none():
    p = GeminiWebProvider()
    assert p._parse_sse_event({}) is None
    assert p._parse_sse_event({"choices": []}) is None


def test_gemini_web_is_registered():
    from nanobot.providers.registry import find_by_name
    spec = find_by_name("gemini_web")
    assert spec is not None
    assert spec.backend == "web_session"
    assert spec.is_web is True
    assert spec.supports_tool_calls is False
