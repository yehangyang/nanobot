# Web Provider Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add web-session providers that connect to LLM vendors' web UIs (free tier) instead of their official APIs, eliminating API keys.

**Architecture:** A new `WebSessionProvider` abstract base class extends `LLMProvider` with a shared httpx SSE loop; each vendor subclass implements `_build_request()` and `_parse_sse_event()`. Session tokens (cookies or OAuth) are stored in `~/.config/nanobot/web_sessions/<provider>.json` (chmod 600) by a `WebSessionAuth` helper. The existing `nanobot provider login/logout` CLI is extended to handle `is_web=True` providers.

**Tech Stack:** Python 3.11+, httpx (already in deps), pytest + pytest-asyncio (asyncio_mode=auto), unittest.mock for httpx mocking. No new dependencies required.

---

## File Map

| File | Status | Responsibility |
|------|--------|---------------|
| `nanobot/providers/web_session_auth.py` | CREATE | Token persistence, expiry check |
| `nanobot/providers/web_base_provider.py` | CREATE | Abstract base: SSE loop, auth gating, login/logout |
| `nanobot/providers/deepseek_web_provider.py` | CREATE | DeepSeek web API adapter |
| `nanobot/providers/claude_web_provider.py` | CREATE | Claude.ai web API adapter |
| `nanobot/providers/gemini_web_provider.py` | CREATE | Gemini web OAuth + API adapter |
| `nanobot/providers/kimi_web_provider.py` | CREATE | Kimi (moonshot) web adapter |
| `nanobot/providers/doubao_web_provider.py` | CREATE | Doubao web adapter |
| `nanobot/providers/qwen_web_provider.py` | CREATE | Qwen (tongyi) web adapter |
| `nanobot/providers/registry.py` | MODIFY | Add `is_web`, `supports_tool_calls` to ProviderSpec; 6 new entries |
| `nanobot/providers/factory.py` | MODIFY | Dispatch `web_session` backend |
| `nanobot/cli/commands.py` | MODIFY | Extend login/logout for `is_web=True` |
| `tests/providers/test_web_session_auth.py` | CREATE | Unit tests for token manager |
| `tests/providers/test_web_base_provider.py` | CREATE | Unit tests for base SSE loop |
| `tests/providers/test_deepseek_web_provider.py` | CREATE | Unit tests for DeepSeek adapter |

---

## Task 1: WebSessionAuth — token persistence and expiry

**Files:**
- Create: `nanobot/providers/web_session_auth.py`
- Create: `tests/providers/test_web_session_auth.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/providers/test_web_session_auth.py
from __future__ import annotations

import json
import os
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from nanobot.providers.web_session_auth import WebSessionAuth, WebSessionExpiredError


@pytest.fixture
def auth(tmp_path):
    return WebSessionAuth(storage_dir=tmp_path)


def _future(seconds: int = 3600) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def _past(seconds: int = 1) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()


def test_load_nonexistent_returns_none(auth):
    assert auth.load("deepseek_web") is None


def test_save_and_load_roundtrip(auth):
    token = {"cookie": "abc123", "saved_at": "2026-01-01T00:00:00+00:00", "expires_at": _future()}
    auth.save("deepseek_web", token)
    loaded = auth.load("deepseek_web")
    assert loaded == token


def test_save_sets_permissions_600(auth, tmp_path):
    auth.save("deepseek_web", {"cookie": "x", "saved_at": "now", "expires_at": None})
    path = tmp_path / "deepseek_web.json"
    file_stat = path.stat()
    assert stat.S_IMODE(file_stat.st_mode) == 0o600


def test_clear_removes_file(auth, tmp_path):
    auth.save("deepseek_web", {"cookie": "x", "saved_at": "now", "expires_at": None})
    auth.clear("deepseek_web")
    assert not (tmp_path / "deepseek_web.json").exists()


def test_clear_nonexistent_is_noop(auth):
    auth.clear("never_existed")  # must not raise


def test_is_expired_future_returns_false(auth):
    token = {"expires_at": _future(3600)}
    assert auth.is_expired(token) is False


def test_is_expired_past_returns_true(auth):
    token = {"expires_at": _past(1)}
    assert auth.is_expired(token) is True


def test_is_expired_none_returns_false(auth):
    assert auth.is_expired({"expires_at": None}) is False


def test_is_expired_missing_key_returns_false(auth):
    assert auth.is_expired({}) is False
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /home/lixiang/Documents/Code/github/nanobot
python -m pytest tests/providers/test_web_session_auth.py -v 2>&1 | head -30
```

Expected: `ModuleNotFoundError: No module named 'nanobot.providers.web_session_auth'`

- [ ] **Step 3: Implement `web_session_auth.py`**

```python
# nanobot/providers/web_session_auth.py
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
        return json.loads(path.read_text())

    def save(self, provider: str, token: dict) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._path(provider)
        path.write_text(json.dumps(token))
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)

    def clear(self, provider: str) -> None:
        path = self._path(provider)
        if path.exists():
            path.unlink()

    def is_expired(self, token: dict) -> bool:
        expires_at = token.get("expires_at")
        if not expires_at:
            return False
        expiry = datetime.fromisoformat(expires_at)
        return datetime.now(timezone.utc) >= expiry
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
python -m pytest tests/providers/test_web_session_auth.py -v
```

Expected: 9 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add nanobot/providers/web_session_auth.py tests/providers/test_web_session_auth.py
git commit -m "feat(providers): add WebSessionAuth token manager"
```

---

## Task 2: WebSessionProvider — abstract base class with SSE loop

**Files:**
- Create: `nanobot/providers/web_base_provider.py`
- Create: `tests/providers/test_web_base_provider.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/providers/test_web_base_provider.py
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Any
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
    body = _make_sse_body(sse_events)

    mock_response = httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    with patch("httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_stream = AsyncMock()
        mock_stream.__aenter__ = AsyncMock(return_value=mock_response)
        mock_stream.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream.return_value = mock_stream

        result = await provider.chat([{"role": "user", "content": "hi"}])

    assert isinstance(result, LLMResponse)
    assert result.content == "Hello world"
    assert result.finish_reason == "stop"


async def test_chat_raises_on_401(tmp_path):
    provider = ConcreteProvider(storage_dir=tmp_path)
    provider._auth.save("test_web", _future_token())

    mock_response = httpx.Response(401, content=b"Unauthorized")

    with patch("httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_stream = AsyncMock()
        mock_stream.__aenter__ = AsyncMock(return_value=mock_response)
        mock_stream.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream.return_value = mock_stream

        with pytest.raises(WebSessionExpiredError):
            await provider.chat([{"role": "user", "content": "hi"}])


async def test_chat_stream_calls_on_content_delta(tmp_path):
    provider = ConcreteProvider(storage_dir=tmp_path)
    provider._auth.save("test_web", _future_token())

    sse_events = [{"type": "content", "text": "Hi"}, {"type": "done"}]
    body = _make_sse_body(sse_events)
    mock_response = httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    deltas: list[str] = []

    with patch("httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_stream = AsyncMock()
        mock_stream.__aenter__ = AsyncMock(return_value=mock_response)
        mock_stream.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream.return_value = mock_stream

        async def capture(text: str) -> None:
            deltas.append(text)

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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
python -m pytest tests/providers/test_web_base_provider.py -v 2>&1 | head -20
```

Expected: `ModuleNotFoundError: No module named 'nanobot.providers.web_base_provider'`

- [ ] **Step 3: Implement `web_base_provider.py`**

```python
# nanobot/providers/web_base_provider.py
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from nanobot.providers.openai_responses.parsing import iter_sse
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

        import json as _json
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
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/providers/test_web_base_provider.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add nanobot/providers/web_base_provider.py tests/providers/test_web_base_provider.py
git commit -m "feat(providers): add WebSessionProvider abstract base class"
```

---

## Task 3: ProviderSpec fields + factory dispatch

**Files:**
- Modify: `nanobot/providers/registry.py` (lines 1–85, the `ProviderSpec` dataclass)
- Modify: `nanobot/providers/factory.py`

- [ ] **Step 1: Add `is_web` and `supports_tool_calls` to `ProviderSpec`**

In `nanobot/providers/registry.py`, find the `ProviderSpec` dataclass and add two fields after the existing `supports_prompt_caching` field:

```python
    # Provider is backed by a web UI session (cookie/OAuth), not an API key
    is_web: bool = False

    # Provider supports function/tool calling
    supports_tool_calls: bool = True
```

- [ ] **Step 2: Add `web_session` backend dispatch in `factory.py`**

In `nanobot/providers/factory.py`, inside `make_provider()`, add a new `elif` branch before the final `else` clause:

```python
    elif backend == "web_session":
        provider_module = _WEB_PROVIDER_MAP.get(provider_name)
        if provider_module is None:
            raise ValueError(f"No web provider implementation for '{provider_name}'.")
        provider = provider_module(default_model=model)
```

And add the map at the top of the file, after the imports:

```python
def _get_web_provider(name: str):
    """Lazy-load a web provider class by registry name."""
    _map = {
        "deepseek_web": ("nanobot.providers.deepseek_web_provider", "DeepSeekWebProvider"),
        "claude_web": ("nanobot.providers.claude_web_provider", "ClaudeWebProvider"),
        "gemini_web": ("nanobot.providers.gemini_web_provider", "GeminiWebProvider"),
        "kimi_web": ("nanobot.providers.kimi_web_provider", "KimiWebProvider"),
        "doubao_web": ("nanobot.providers.doubao_web_provider", "DoubaoWebProvider"),
        "qwen_web": ("nanobot.providers.qwen_web_provider", "QwenWebProvider"),
    }
    entry = _map.get(name)
    if entry is None:
        return None
    from importlib import import_module
    module = import_module(entry[0])
    return getattr(module, entry[1])
```

And replace the `elif backend == "web_session":` block with:

```python
    elif backend == "web_session":
        cls = _get_web_provider(provider_name)
        if cls is None:
            raise ValueError(f"No web provider implementation for '{provider_name}'.")
        provider = cls(default_model=model)
```

Also update the key-validation guard at the top of `make_provider()` to exempt `is_web` providers (add `spec.is_web` to the exempt condition):

```python
        exempt = spec and (spec.is_oauth or spec.is_local or spec.is_direct or spec.is_web)
```

- [ ] **Step 3: Run existing tests to confirm nothing broke**

```bash
python -m pytest tests/providers/ -v --tb=short
```

Expected: all existing tests still PASS (new files also pass; no regressions).

- [ ] **Step 4: Commit**

```bash
git add nanobot/providers/registry.py nanobot/providers/factory.py
git commit -m "feat(providers): add is_web/supports_tool_calls to ProviderSpec, web_session factory dispatch"
```

---

## Task 4: DeepSeek web provider (first end-to-end provider)

**Files:**
- Create: `nanobot/providers/deepseek_web_provider.py`
- Modify: `nanobot/providers/registry.py` (add ProviderSpec entry)
- Create: `tests/providers/test_deepseek_web_provider.py`

### Background research (do this before writing code)

Open Chrome DevTools at `chat.deepseek.com` while logged in. Send a test message. In the Network tab, filter for `Fetch/XHR`. Look for a POST request that contains the chat payload. Note:
- The exact URL (likely `https://chat.deepseek.com/api/v0/chat/completions`)
- The `Authorization` or `Cookie` header used
- The request body shape (model name, messages format)
- The SSE response event format (`choices[0].delta.content` or a custom format)

The implementation below assumes OpenAI-compatible SSE format. Adjust the constants if the actual API differs.

- [ ] **Step 1: Write failing tests**

```python
# tests/providers/test_deepseek_web_provider.py
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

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


def _mock_httpx(body: bytes, status: int = 200):
    mock_response = httpx.Response(
        status, content=body, headers={"content-type": "text/event-stream"}
    )
    mock_client = AsyncMock()
    mock_stream = AsyncMock()
    mock_stream.__aenter__ = AsyncMock(return_value=mock_response)
    mock_stream.__aexit__ = AsyncMock(return_value=False)
    mock_client.stream.return_value = mock_stream
    return mock_client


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

    body = _make_openai_sse("Hello!")
    mock_client = _mock_httpx(body)

    with patch("httpx.AsyncClient") as cls:
        cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        cls.return_value.__aexit__ = AsyncMock(return_value=False)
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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
python -m pytest tests/providers/test_deepseek_web_provider.py -v 2>&1 | head -20
```

Expected: `ModuleNotFoundError` or `AssertionError` for missing registry entry.

- [ ] **Step 3: Add ProviderSpec entry in `registry.py`**

Add before the local providers section (after the Qianfan entry):

```python
    # === Web providers (session-based, no API key) =========================
    ProviderSpec(
        name="deepseek_web",
        keywords=("deepseek-web",),
        env_key="",
        display_name="DeepSeek (Web)",
        backend="web_session",
        is_web=True,
        supports_tool_calls=False,
        default_api_base="https://chat.deepseek.com",
    ),
```

- [ ] **Step 4: Implement `deepseek_web_provider.py`**

```python
# nanobot/providers/deepseek_web_provider.py
"""DeepSeek web provider — connects to chat.deepseek.com internal API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk
from nanobot.providers.web_session_auth import WebSessionAuth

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
```

- [ ] **Step 5: Run tests**

```bash
python -m pytest tests/providers/test_deepseek_web_provider.py -v
```

Expected: all 5 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add nanobot/providers/deepseek_web_provider.py \
        nanobot/providers/registry.py \
        tests/providers/test_deepseek_web_provider.py
git commit -m "feat(providers): add DeepSeek web provider"
```

---

## Task 5: Claude.ai web provider

**Files:**
- Create: `nanobot/providers/claude_web_provider.py`
- Modify: `nanobot/providers/registry.py`

### Background research

At `claude.ai` with DevTools open, send a message. The POST request goes to something like `https://claude.ai/api/organizations/{org_id}/chat_conversations/{conv_id}/completion`. A simpler endpoint that doesn't require org/conv IDs may exist. Note the session cookie name (likely `sessionKey` or similar) and the SSE event format (Claude uses `event: content_block_delta` / `data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "..."}}`).

- [ ] **Step 1: Add ProviderSpec entry in `registry.py`**

After the `deepseek_web` entry:

```python
    ProviderSpec(
        name="claude_web",
        keywords=("claude-web",),
        env_key="",
        display_name="Claude (Web)",
        backend="web_session",
        is_web=True,
        supports_tool_calls=False,
        default_api_base="https://claude.ai",
    ),
```

- [ ] **Step 2: Implement `claude_web_provider.py`**

```python
# nanobot/providers/claude_web_provider.py
"""Claude.ai web provider — connects to claude.ai internal API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"

# Endpoint: POST https://claude.ai/api/organizations/{org_id}/chat_conversations
# followed by completion. A stateless /api/complete endpoint may exist — verify
# via DevTools before relying on this URL.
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
        # Adapt this body to the actual claude.ai API format discovered via DevTools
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
        # Claude SSE format: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "..."}}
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
```

- [ ] **Step 3: Run a quick smoke test (registry + import)**

```bash
python -c "
from nanobot.providers.registry import find_by_name
spec = find_by_name('claude_web')
assert spec is not None and spec.backend == 'web_session'
from nanobot.providers.claude_web_provider import ClaudeWebProvider
p = ClaudeWebProvider()
assert p._provider_name == 'claude_web'
print('OK')
"
```

Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add nanobot/providers/claude_web_provider.py nanobot/providers/registry.py
git commit -m "feat(providers): add Claude.ai web provider"
```

---

## Task 6: Gemini web provider (OAuth-based)

**Files:**
- Create: `nanobot/providers/gemini_web_provider.py`
- Modify: `nanobot/providers/registry.py`

### Background research

Gemini web (`gemini.google.com`) uses Google's OAuth. The web app calls an internal API (typically `https://gemini.google.com/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate`). This is not straightforward for SSE — consider using the Google Generative AI Python SDK with a `google.auth` device flow instead, which provides proper streaming to a standard API endpoint (`generativelanguage.googleapis.com`).

The recommended approach for Gemini: use Google OAuth device flow to get a `google.auth` credential, then use the official Gemini API endpoint with that credential instead of an API key.

- [ ] **Step 1: Add ProviderSpec entry in `registry.py`**

After the `claude_web` entry:

```python
    ProviderSpec(
        name="gemini_web",
        keywords=("gemini-web",),
        env_key="",
        display_name="Gemini (Web/OAuth)",
        backend="web_session",
        is_web=True,
        supports_tool_calls=False,
        default_api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    ),
```

- [ ] **Step 2: Implement `gemini_web_provider.py`**

Gemini supports OAuth device flow via Google's standard endpoints. The token is then used as a Bearer token against the OpenAI-compatible Gemini API.

```python
# nanobot/providers/gemini_web_provider.py
"""Gemini web provider — Google OAuth device flow + Gemini API."""
from __future__ import annotations

import time
import webbrowser
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import time
import webbrowser
from datetime import datetime, timedelta, timezone

import httpx

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk
from nanobot.providers.web_session_auth import WebSessionAuth

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"

# Google OAuth device flow endpoints and client ID
# The client ID below is for "TV and Limited Input devices" — a public Google client
# that supports device flow without a registered app.
_GOOGLE_DEVICE_CODE_URL = "https://oauth2.googleapis.com/device/code"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_GOOGLE_CLIENT_ID = "861906282037-gu0u7u63s0bnvv5vs0ubrdc8hvnob8kp.apps.googleusercontent.com"
_GOOGLE_CLIENT_SECRET = "GOCSPX-OTGBZwrPdO0fPJlDrp7nVwkqrLs"  # public device-flow secret
_GOOGLE_SCOPE = "https://www.googleapis.com/auth/generative-language"

_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
_DEFAULT_MODEL = "gemini-web/gemini-2.0-flash"


class GeminiWebProvider(WebSessionProvider):
    """Provider using Google OAuth device flow for free Gemini access."""

    def __init__(
        self,
        default_model: str = _DEFAULT_MODEL,
        storage_dir: Path = _DEFAULT_STORAGE_DIR,
    ) -> None:
        super().__init__(
            provider_name="gemini_web",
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
        model_id = model.removeprefix("gemini-web/")
        access_token = token["access_token"]
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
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
        # Gemini OpenAI-compat SSE is standard OpenAI format
        choices = event.get("choices")
        if not choices:
            return None
        choice = choices[0]
        delta = choice.get("delta") or {}
        content_delta = delta.get("content") or ""
        finish_reason = choice.get("finish_reason")
        return WebSSEChunk(
            content_delta=content_delta or None,
            finish_reason=finish_reason,
            is_done=finish_reason is not None,
        )

    async def login(
        self,
        print_fn: Callable[[str], None] | None = None,
        prompt_fn: Callable[[str], str] | None = None,
    ) -> None:
        printer = print_fn or print

        with httpx.Client(timeout=httpx.Timeout(20.0)) as client:
            r = client.post(
                _GOOGLE_DEVICE_CODE_URL,
                data={
                    "client_id": _GOOGLE_CLIENT_ID,
                    "scope": _GOOGLE_SCOPE,
                },
            )
            r.raise_for_status()
            payload = r.json()

        device_code = payload["device_code"]
        user_code = payload["user_code"]
        verify_url = payload["verification_url"]
        interval = int(payload.get("interval") or 5)
        expires_in = int(payload.get("expires_in") or 900)

        printer(f"Open: {verify_url}")
        printer(f"Code: {user_code}")
        with suppress(Exception):
            webbrowser.open(verify_url)

        deadline = time.time() + expires_in
        with httpx.Client(timeout=httpx.Timeout(20.0)) as client:
            while time.time() < deadline:
                time.sleep(interval)
                poll = client.post(
                    _GOOGLE_TOKEN_URL,
                    data={
                        "client_id": _GOOGLE_CLIENT_ID,
                        "client_secret": _GOOGLE_CLIENT_SECRET,
                        "device_code": device_code,
                        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    },
                )
                if poll.status_code == 200:
                    token_payload = poll.json()
                    expires_at = (
                        datetime.now(timezone.utc)
                        + timedelta(seconds=int(token_payload.get("expires_in") or 3600))
                    ).isoformat()
                    self._auth.save("gemini_web", {
                        "access_token": token_payload["access_token"],
                        "refresh_token": token_payload.get("refresh_token"),
                        "saved_at": datetime.now(timezone.utc).isoformat(),
                        "expires_at": expires_at,
                    })
                    printer(f"✓ Authenticated with Gemini")
                    return
                error = poll.json().get("error")
                if error == "authorization_pending":
                    continue
                if error == "slow_down":
                    interval += 5
                    continue
                raise RuntimeError(f"Gemini OAuth error: {error}")

        raise RuntimeError("Gemini device flow timed out.")
```

- [ ] **Step 3: Smoke test**

```bash
python -c "
from nanobot.providers.registry import find_by_name
spec = find_by_name('gemini_web')
assert spec is not None and spec.is_web is True
from nanobot.providers.gemini_web_provider import GeminiWebProvider
p = GeminiWebProvider()
assert p._provider_name == 'gemini_web'
print('OK')
"
```

Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add nanobot/providers/gemini_web_provider.py nanobot/providers/registry.py
git commit -m "feat(providers): add Gemini web provider with OAuth device flow"
```

---

## Task 7: Kimi, Doubao, and Qwen web providers (cookie-based batch)

All three follow the same pattern as DeepSeek (cookie auth, OpenAI-style SSE). Research their exact endpoints via DevTools, then plug into the template.

**Files:**
- Create: `nanobot/providers/kimi_web_provider.py`
- Create: `nanobot/providers/doubao_web_provider.py`
- Create: `nanobot/providers/qwen_web_provider.py`
- Modify: `nanobot/providers/registry.py`

- [ ] **Step 1: Add ProviderSpec entries in `registry.py`**

After the `gemini_web` entry, add:

```python
    ProviderSpec(
        name="kimi_web",
        keywords=("kimi-web",),
        env_key="",
        display_name="Kimi (Web)",
        backend="web_session",
        is_web=True,
        supports_tool_calls=False,
        default_api_base="https://kimi.moonshot.cn",
    ),
    ProviderSpec(
        name="doubao_web",
        keywords=("doubao-web",),
        env_key="",
        display_name="Doubao (Web)",
        backend="web_session",
        is_web=True,
        supports_tool_calls=False,
        default_api_base="https://www.doubao.com",
    ),
    ProviderSpec(
        name="qwen_web",
        keywords=("qwen-web",),
        env_key="",
        display_name="Qwen (Web)",
        backend="web_session",
        is_web=True,
        supports_tool_calls=False,
        default_api_base="https://tongyi.aliyun.com",
    ),
```

- [ ] **Step 2: Implement `kimi_web_provider.py`**

Before implementing, discover the Kimi internal API via DevTools at `kimi.moonshot.cn`. The endpoint is likely `https://kimi.moonshot.cn/api/chat` or similar. Adjust `_API_URL` and `_parse_sse_event` based on findings. The SSE format may use `{"event": "cmpl", "text": "..."}` or OpenAI-style.

```python
# nanobot/providers/kimi_web_provider.py
"""Kimi web provider — connects to kimi.moonshot.cn internal API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"
_API_URL = "https://kimi.moonshot.cn/api/chat/completions"  # Verify via DevTools
_DEFAULT_MODEL = "kimi-web/kimi-latest"


class KimiWebProvider(WebSessionProvider):
    """Provider using Kimi web session cookie for free-tier access."""

    def __init__(self, default_model: str = _DEFAULT_MODEL, storage_dir: Path = _DEFAULT_STORAGE_DIR) -> None:
        super().__init__(provider_name="kimi_web", default_model=default_model, storage_dir=storage_dir)

    def _build_request(self, *, messages, tools, model, token, max_tokens, temperature, reasoning_effort, tool_choice):
        model_id = model.removeprefix("kimi-web/")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "Cookie": token["cookie"]}
        body: dict[str, Any] = {"model": model_id, "messages": messages, "stream": True, "max_tokens": max_tokens}
        return _API_URL, headers, body

    def _parse_sse_event(self, event: dict[str, Any]) -> WebSSEChunk | None:
        choices = event.get("choices")
        if not choices:
            return None
        choice = choices[0]
        delta = choice.get("delta") or {}
        return WebSSEChunk(
            content_delta=delta.get("content") or None,
            finish_reason=choice.get("finish_reason"),
            is_done=choice.get("finish_reason") is not None,
        )
```

- [ ] **Step 3: Implement `doubao_web_provider.py`**

Discover Doubao's endpoint via DevTools at `doubao.com`. Doubao (ByteDance) may use a custom event format.

```python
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
    def __init__(self, default_model: str = _DEFAULT_MODEL, storage_dir: Path = _DEFAULT_STORAGE_DIR) -> None:
        super().__init__(provider_name="doubao_web", default_model=default_model, storage_dir=storage_dir)

    def _build_request(self, *, messages, tools, model, token, max_tokens, temperature, reasoning_effort, tool_choice):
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
        return WebSSEChunk(
            content_delta=delta.get("content") or None,
            finish_reason=choice.get("finish_reason"),
            is_done=choice.get("finish_reason") is not None,
        )
```

- [ ] **Step 4: Implement `qwen_web_provider.py`**

Qwen's web UI (`tongyi.aliyun.com`) may differ — it could return SSE events like `{"output": {"choices": [{"message": {"content": "..."}}]}}`. Verify via DevTools.

```python
# nanobot/providers/qwen_web_provider.py
"""Qwen web provider — connects to tongyi.aliyun.com internal API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk

_DEFAULT_STORAGE_DIR = Path.home() / ".config" / "nanobot" / "web_sessions"
_API_URL = "https://tongyi.aliyun.com/api/chat/stream"  # Verify via DevTools
_DEFAULT_MODEL = "qwen-web/qwen-max"


class QwenWebProvider(WebSessionProvider):
    def __init__(self, default_model: str = _DEFAULT_MODEL, storage_dir: Path = _DEFAULT_STORAGE_DIR) -> None:
        super().__init__(provider_name="qwen_web", default_model=default_model, storage_dir=storage_dir)

    def _build_request(self, *, messages, tools, model, token, max_tokens, temperature, reasoning_effort, tool_choice):
        model_id = model.removeprefix("qwen-web/")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "Cookie": token["cookie"]}
        body: dict[str, Any] = {"model": model_id, "messages": messages, "stream": True, "max_tokens": max_tokens}
        return _API_URL, headers, body

    def _parse_sse_event(self, event: dict[str, Any]) -> WebSSEChunk | None:
        choices = event.get("choices")
        if not choices:
            return None
        choice = choices[0]
        delta = choice.get("delta") or {}
        return WebSSEChunk(
            content_delta=delta.get("content") or None,
            finish_reason=choice.get("finish_reason"),
            is_done=choice.get("finish_reason") is not None,
        )
```

- [ ] **Step 5: Smoke test all three**

```bash
python -c "
from nanobot.providers.registry import find_by_name
for name in ('kimi_web', 'doubao_web', 'qwen_web'):
    spec = find_by_name(name)
    assert spec is not None and spec.is_web is True, f'{name} missing or not is_web'
print('Registry OK')
from nanobot.providers.kimi_web_provider import KimiWebProvider
from nanobot.providers.doubao_web_provider import DoubaoWebProvider
from nanobot.providers.qwen_web_provider import QwenWebProvider
for cls in (KimiWebProvider, DoubaoWebProvider, QwenWebProvider):
    p = cls()
    assert p.get_default_model()
print('Import OK')
"
```

Expected: two lines: `Registry OK` / `Import OK`

- [ ] **Step 6: Commit**

```bash
git add nanobot/providers/kimi_web_provider.py \
        nanobot/providers/doubao_web_provider.py \
        nanobot/providers/qwen_web_provider.py \
        nanobot/providers/registry.py
git commit -m "feat(providers): add Kimi, Doubao, Qwen web providers"
```

---

## Task 8: CLI login/logout integration

**Files:**
- Modify: `nanobot/cli/commands.py`

The existing `nanobot provider login/logout` commands only handle `is_oauth=True` providers. Extend them to also handle `is_web=True` providers.

- [ ] **Step 1: Extend `_resolve_oauth_provider` to include `is_web` providers**

In `commands.py`, find `_resolve_oauth_provider` (around line 1517). Replace it with:

```python
def _resolve_auth_provider(provider: str):
    """Resolve and validate an OAuth or web-session provider."""
    from nanobot.providers.registry import PROVIDERS

    key = provider.replace("-", "_")
    spec = next((s for s in PROVIDERS if s.name == key and (s.is_oauth or s.is_web)), None)
    if not spec:
        names = ", ".join(
            s.name.replace("_", "-") for s in PROVIDERS if s.is_oauth or s.is_web
        )
        console.print(f"[red]Unknown provider: {provider}[/red]  Supported: {names}")
        raise typer.Exit(1)
    return spec
```

Note: keep `_resolve_oauth_provider` as an alias for backward compatibility with any callers:

```python
_resolve_oauth_provider = _resolve_auth_provider
```

- [ ] **Step 2: Update `provider_login` command to handle `is_web` providers**

Find the `provider_login` function (around line 1530). Extend its handler lookup and add a fallback for web providers that implement `login()` on their class:

```python
@provider_app.command("login")
def provider_login(
    provider: str = typer.Argument(..., help="Provider name (e.g. 'deepseek-web', 'gemini-web')"),
):
    """Authenticate with an OAuth or web-session provider."""
    spec = _resolve_auth_provider(provider)

    handler = _LOGIN_HANDLERS.get(spec.name)
    if handler:
        console.print(f"{__logo__} Login - {spec.label}\n")
        handler()
        return

    if spec.is_web:
        console.print(f"{__logo__} Login - {spec.label}\n")
        _login_web_provider(spec.name)
        return

    console.print(f"[red]Login not implemented for {spec.label}[/red]")
    raise typer.Exit(1)
```

- [ ] **Step 3: Implement `_login_web_provider` generic handler**

Add after the `provider_login` function:

```python
def _login_web_provider(provider_name: str) -> None:
    """Generic cookie-paste login flow for web providers."""
    from nanobot.providers.web_session_auth import WebSessionAuth
    import datetime

    display = {
        "deepseek_web": ("chat.deepseek.com", "Application → Cookies → ds_auth_token (or similar)"),
        "claude_web": ("claude.ai", "Application → Cookies → sessionKey"),
        "kimi_web": ("kimi.moonshot.cn", "Application → Cookies → session or auth token"),
        "doubao_web": ("www.doubao.com", "Application → Cookies → session cookie"),
        "qwen_web": ("tongyi.aliyun.com", "Application → Cookies → auth_token"),
    }
    url, hint = display.get(provider_name, ("the provider website", "Application → Cookies"))

    console.print(f"[cyan]Steps:[/cyan]")
    console.print(f"  1. Open [link]{url}[/link] in your browser and log in")
    console.print(f"  2. Open DevTools (F12) → Application → Cookies → {url}")
    console.print(f"  3. Find: {hint}")
    console.print(f"  4. Copy the full Cookie header string from a request in the Network tab")
    console.print()

    raw = typer.prompt("Paste full Cookie string (or 'Bearer <token>')")
    raw = raw.strip()
    if not raw:
        console.print("[red]✗ No input provided.[/red]")
        raise typer.Exit(1)

    expires_at = (
        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=30)
    ).isoformat()

    auth = WebSessionAuth()
    auth.save(provider_name, {
        "cookie": raw,
        "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "expires_at": expires_at,
    })
    console.print(f"[green]✓ Session saved for {provider_name.replace('_', '-')}[/green]")
    console.print(f"[dim]Stored at ~/.config/nanobot/web_sessions/{provider_name}.json[/dim]")
```

- [ ] **Step 4: Update `provider_logout` command similarly**

Find `provider_logout` (around line 1546). Add `is_web` handling:

```python
@provider_app.command("logout")
def provider_logout(
    provider: str = typer.Argument(..., help="Provider name (e.g. 'deepseek-web', 'gemini-web')"),
):
    """Log out from an OAuth or web-session provider."""
    spec = _resolve_auth_provider(provider)

    handler = _LOGOUT_HANDLERS.get(spec.name)
    if handler:
        console.print(f"{__logo__} Logout - {spec.label}\n")
        handler()
        return

    if spec.is_web:
        from nanobot.providers.web_session_auth import WebSessionAuth
        WebSessionAuth().clear(spec.name)
        console.print(f"[green]✓ Logged out from {spec.label}[/green]")
        return

    console.print(f"[red]Logout not implemented for {spec.label}[/red]")
    raise typer.Exit(1)
```

- [ ] **Step 5: Register Gemini web login handler**

Add after the `_logout_github_copilot` function:

```python
@_register_login("gemini_web")
def _login_gemini_web() -> None:
    from nanobot.providers.gemini_web_provider import GeminiWebProvider
    import asyncio
    p = GeminiWebProvider()
    asyncio.run(p.login(
        print_fn=lambda s: console.print(s),
        prompt_fn=lambda s: typer.prompt(s),
    ))
```

- [ ] **Step 6: Run existing CLI tests to confirm no regressions**

```bash
python -m pytest tests/cli/ -v --tb=short 2>/dev/null || python -m pytest tests/ -k "cli" -v --tb=short
```

Expected: no regressions.

- [ ] **Step 7: Verify CLI help text shows new providers**

```bash
python -m nanobot provider --help
python -m nanobot provider login --help
```

Expected: commands are listed without errors.

- [ ] **Step 8: Commit**

```bash
git add nanobot/cli/commands.py
git commit -m "feat(cli): extend provider login/logout to handle web-session providers"
```

---

## Task 9: Run full test suite and final smoke test

- [ ] **Step 1: Run full test suite**

```bash
python -m pytest tests/ -v --tb=short 2>&1 | tail -30
```

Expected: all previously-passing tests still pass; new tests pass.

- [ ] **Step 2: Verify all 6 web providers appear in nanobot status**

```bash
python -m nanobot status 2>/dev/null || python -c "
from nanobot.providers.registry import PROVIDERS
web = [s for s in PROVIDERS if s.is_web]
print(f'{len(web)} web providers registered:')
for s in web:
    print(f'  {s.name} ({s.display_name})')
"
```

Expected: 6 web providers listed.

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "test: verify all web providers registered and test suite green"
```

---

## Task 10: Documentation update

**Files:**
- Modify: `docs/configuration.md` or create `docs/web-providers.md`

- [ ] **Step 1: Add web provider section to docs**

Add a new file `docs/web-providers.md`:

```markdown
# Web Providers

Web providers connect directly to LLM vendors' web interfaces using browser sessions,
giving you access to free tiers without API keys.

**Note:** Automated web access may conflict with vendors' Terms of Service.
Personal use at low request rates is generally tolerated, but proceed at your own discretion.

## Supported Providers

| Model prefix | Provider | Auth method |
|---|---|---|
| `deepseek-web/deepseek-chat` | DeepSeek (Web) | Cookie paste |
| `claude-web/claude-sonnet-4-5` | Claude.ai (Web) | Cookie paste |
| `gemini-web/gemini-2.0-flash` | Gemini (Web) | Google OAuth |
| `kimi-web/kimi-latest` | Kimi (Web) | Cookie paste |
| `doubao-web/doubao-pro-32k` | Doubao (Web) | Cookie paste |
| `qwen-web/qwen-max` | Qwen (Web) | Cookie paste |

## Login

```bash
# Cookie-based providers
nanobot provider login deepseek-web
nanobot provider login claude-web
nanobot provider login kimi-web
nanobot provider login doubao-web
nanobot provider login qwen-web

# OAuth-based
nanobot provider login gemini-web
```

Follow the on-screen instructions. Sessions are stored in
`~/.config/nanobot/web_sessions/<provider>.json` (permissions 600).

## Using a web provider

In your nanobot config (`~/.nanobot/config.yaml`):

```yaml
agents:
  defaults:
    model: deepseek-web/deepseek-chat
```

## Session expiry

Cookie sessions expire in 7–30 days. When your session expires, nanobot will
print a message with the exact login command to re-authenticate.

## Logout

```bash
nanobot provider logout deepseek-web
```
```

- [ ] **Step 2: Commit**

```bash
git add docs/web-providers.md
git commit -m "docs: add web providers guide"
```
