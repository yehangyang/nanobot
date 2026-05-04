# tests/providers/test_remaining_web_providers.py
"""Parametrized smoke tests for the three remaining cookie-based web providers."""
from __future__ import annotations

import pytest


@pytest.mark.parametrize("provider_name,cls_path,prefix,url_fragment", [
    ("kimi_web", "nanobot.providers.kimi_web_provider.KimiWebProvider", "kimi-web/", "kimi"),
    ("doubao_web", "nanobot.providers.doubao_web_provider.DoubaoWebProvider", "doubao-web/", "doubao"),
    ("qwen_web", "nanobot.providers.qwen_web_provider.QwenWebProvider", "qwen-web/", "tongyi"),
])
def test_provider_registration(provider_name, cls_path, prefix, url_fragment):
    from nanobot.providers.registry import find_by_name
    spec = find_by_name(provider_name)
    assert spec is not None
    assert spec.backend == "web_session"
    assert spec.is_web is True
    assert spec.supports_tool_calls is False


@pytest.mark.parametrize("cls_path,provider_name,prefix,url_fragment", [
    ("nanobot.providers.kimi_web_provider.KimiWebProvider", "kimi_web", "kimi-web/", "kimi"),
    ("nanobot.providers.doubao_web_provider.DoubaoWebProvider", "doubao_web", "doubao-web/", "doubao"),
    ("nanobot.providers.qwen_web_provider.QwenWebProvider", "qwen_web", "qwen-web/", "tongyi"),
])
def test_build_request(tmp_path, cls_path, provider_name, prefix, url_fragment):
    from importlib import import_module
    module_path, class_name = cls_path.rsplit(".", 1)
    cls = getattr(import_module(module_path), class_name)
    p = cls(storage_dir=tmp_path)
    token = {"cookie": "session=test"}
    model = f"{prefix}model-name"
    url, headers, body = p._build_request(
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        model=model,
        token=token,
        max_tokens=512,
        temperature=0.7,
        reasoning_effort=None,
        tool_choice=None,
    )
    assert url_fragment in url
    assert headers["Cookie"] == "session=test"
    assert body["stream"] is True
    assert body["model"] == "model-name"


@pytest.mark.parametrize("cls_path", [
    "nanobot.providers.kimi_web_provider.KimiWebProvider",
    "nanobot.providers.doubao_web_provider.DoubaoWebProvider",
    "nanobot.providers.qwen_web_provider.QwenWebProvider",
])
def test_parse_sse_content(cls_path):
    from importlib import import_module
    module_path, class_name = cls_path.rsplit(".", 1)
    cls = getattr(import_module(module_path), class_name)
    p = cls()
    chunk = p._parse_sse_event({"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]})
    assert chunk is not None
    assert chunk.content_delta == "Hi"
    assert chunk.is_done is False
    stop_chunk = p._parse_sse_event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    assert stop_chunk is not None
    assert stop_chunk.is_done is True
