# tests/providers/test_claude_web_provider.py
from __future__ import annotations

import pytest

from nanobot.providers.claude_web_provider import ClaudeWebProvider
from nanobot.providers.web_base_provider import WebSSEChunk


def test_provider_name_and_default_model():
    p = ClaudeWebProvider()
    assert p._provider_name == "claude_web"
    assert "claude" in p.get_default_model().lower()


def test_build_request_splits_system_message(tmp_path):
    p = ClaudeWebProvider(storage_dir=tmp_path)
    token = {"cookie": "session=abc"}
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
    ]
    url, headers, body = p._build_request(
        messages=messages,
        tools=None,
        model="claude-web/claude-sonnet-4-5",
        token=token,
        max_tokens=1024,
        temperature=0.7,
        reasoning_effort=None,
        tool_choice=None,
    )
    assert "claude.ai" in url
    assert headers["Cookie"] == "session=abc"
    assert body["system"] == "You are helpful."
    assert all(m["role"] != "system" for m in body["messages"])
    assert body["stream"] is True


def test_parse_sse_content_block_delta():
    p = ClaudeWebProvider()
    chunk = p._parse_sse_event({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello"}})
    assert chunk is not None
    assert chunk.content_delta == "Hello"
    assert chunk.finish_reason is None
    assert chunk.is_done is False


def test_parse_sse_message_stop():
    p = ClaudeWebProvider()
    chunk = p._parse_sse_event({"type": "message_stop"})
    assert chunk is not None
    assert chunk.finish_reason == "stop"
    assert chunk.is_done is True


def test_parse_sse_message_delta_with_stop_reason():
    p = ClaudeWebProvider()
    chunk = p._parse_sse_event({"type": "message_delta", "delta": {"stop_reason": "end_turn"}})
    assert chunk is not None
    assert chunk.finish_reason == "end_turn"
    assert chunk.is_done is True


def test_parse_sse_unknown_event_returns_none():
    p = ClaudeWebProvider()
    assert p._parse_sse_event({"type": "message_start"}) is None
    assert p._parse_sse_event({"type": "content_block_start"}) is None
    assert p._parse_sse_event({}) is None


def test_claude_web_is_registered():
    from nanobot.providers.registry import find_by_name
    spec = find_by_name("claude_web")
    assert spec is not None
    assert spec.backend == "web_session"
    assert spec.is_web is True
    assert spec.supports_tool_calls is False
