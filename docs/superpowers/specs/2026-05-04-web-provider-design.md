# Web Provider Design

**Date:** 2026-05-04  
**Status:** Draft  
**Goal:** Add a new class of providers that connect directly to LLM vendors' web UIs instead of their official APIs, enabling free-tier access without API key management.

---

## Motivation

- **Cost savings:** Use each vendor's free web tier (ChatGPT Free, Claude.ai Free, etc.) without API charges.
- **No API key management:** Authenticate via browser sessions or OAuth flows, not API keys.
- **Approach:** Reverse-engineer each vendor's internal web API (the same endpoints the browser calls), similar to how the existing `openai_codex` provider connects to `chatgpt.com/backend-api`.

**ToS note:** Automated access to web UIs may conflict with vendors' Terms of Service. This is a known risk; users should be informed and decide for themselves. Practical enforcement risk for personal use is low.

---

## Target Providers

| Provider | Web URL | Auth Method | Estimated Token Lifetime |
|----------|---------|-------------|--------------------------|
| ChatGPT | chatgpt.com | OAuth (already implemented) | Long-lived |
| Claude.ai | claude.ai | Browser cookie extraction or manual paste | ~30 days |
| Gemini | gemini.google.com | Google OAuth device flow | Long-lived (refresh token) |
| DeepSeek | chat.deepseek.com | Browser cookie extraction or manual paste | 7–30 days |
| Kimi | kimi.moonshot.cn | Browser cookie extraction or manual paste | 7–30 days |
| Doubao | doubao.com | Browser cookie extraction or manual paste | 7–30 days |
| Qwen | tongyi.aliyun.com | Browser cookie extraction or manual paste | 7–30 days |

---

## Architecture

### File Layout

```
nanobot/providers/
  base.py                    # Existing LLMProvider base (no changes)
  web_session_auth.py        # NEW: unified Cookie/Token manager
  web_base_provider.py       # NEW: WebSessionProvider abstract base class
  claude_web_provider.py     # NEW: Claude.ai
  gemini_web_provider.py     # NEW: Gemini web
  deepseek_web_provider.py   # NEW: DeepSeek web
  kimi_web_provider.py       # NEW: Kimi web
  doubao_web_provider.py     # NEW: Doubao web
  qwen_web_provider.py       # NEW: Qwen web
  registry.py                # UPDATED: 6 new ProviderSpec entries (is_web=True)
```

### ProviderSpec Extension

Add `is_web: bool = False` to `ProviderSpec` in `registry.py`. This field drives:
- `nanobot status` display (separate section for web providers)
- `nanobot login` branching (OAuth vs. cookie paste flow)

---

## Core Components

### `web_session_auth.py` — Token Manager

Handles persistence and expiry of session tokens for all web providers.

```
Storage location: ~/.config/nanobot/web_sessions/<provider>.json
File permissions: 600 (user-readable only)

Token schema:
  {
    "cookie": "<raw cookie string or OAuth access token>",
    "saved_at": "<ISO timestamp>",
    "expires_at": "<ISO timestamp or null if unknown>"
  }
```

Public interface:
- `load(provider) -> dict | None` — read stored token
- `save(provider, token)` — persist with chmod 600
- `clear(provider)` — remove on logout
- `is_expired(token) -> bool` — check expiry timestamp

### `web_base_provider.py` — Abstract Base Class

`WebSessionProvider(LLMProvider)` provides the shared request loop. Subclasses implement two methods:

```python
@abstractmethod
async def _build_request(
    messages, tools, model, **kwargs
) -> tuple[str, dict, dict]:
    # Returns (url, headers, body)

@abstractmethod
def _parse_sse_event(event: dict) -> LLMResponse | None:
    # Returns partial LLMResponse per SSE event, or None to skip
```

Base class provides:
- `chat()` / `chat_stream()`: load token → call `_build_request` → httpx async SSE → `_parse_sse_event` → yield `LLMResponse`
- `login()`: delegates to subclass or default cookie-paste flow
- `logout()`: calls `WebSessionAuth.clear()`

---

## Data Flow

```
1. nanobot login deepseek_web
   └─ CLI detects is_web=True
   └─ Cookie providers: print browser instructions, prompt for paste
   └─ OAuth providers (Gemini): open browser authorization page
   └─ WebSessionAuth.save("deepseek_web", {cookie, saved_at, expires_at})

2. User sends a message
   └─ WebSessionAuth.load("deepseek_web")
   │   ├─ Expired → raise WebSessionExpiredError
   │   │             CLI prints: "Session expired. Run: nanobot login deepseek_web"
   │   └─ Valid   → DeepSeekWebProvider._build_request(messages, tools, model)
   └─ httpx async SSE stream
   └─ _parse_sse_event() yields chunks
   └─ Returns LLMResponse (identical shape to all existing providers)
```

---

## Error Handling

| Scenario | Handling |
|----------|---------|
| Token expired / HTTP 401 | Raise `WebSessionExpiredError`; CLI prompts re-login |
| Internal API structure changed (missing fields) | Raise `WebProviderAPIChangedError`; log raw response; suggest filing an issue |
| Rate limited / HTTP 429 | Read `retry-after` header (or fixed backoff); set `LLMResponse.retry_after`; existing retry logic handles it |
| Network timeout | httpx timeout config; standard exception propagation |
| Tool calls unsupported | Add `supports_tool_calls: bool = True` to `ProviderSpec`; set `False` for web providers that lack function calling; base class raises `NotImplementedError` with clear message before sending the request |

---

## Testing

### Unit Tests (`tests/providers/test_web_*.py`)

- Mock httpx with `respx`
- Cover: happy path SSE stream, token expiry, API structure change
- `WebSessionAuth` read/write/expiry logic tested independently

### Integration Tests (opt-in)

- Marked `@pytest.mark.integration`; require real tokens; skipped in CI
- Used to manually verify SSE parsing against live responses

### Out of Scope

Specific SSE field names per vendor (these can change at any time). Tests mock at the provider boundary, not the wire format.

---

## CLI Changes

Extend existing `nanobot login` / `nanobot logout` commands:

- When `is_web=True`: branch into web auth flow (OAuth or cookie paste)
- Cookie paste flow: print step-by-step browser instructions per vendor, read from stdin
- OAuth flow (Gemini): open `accounts.google.com/o/oauth2/device/code`, poll for token, store refresh token

No new top-level commands needed.

---

## Implementation Order

1. `web_session_auth.py` + unit tests
2. `web_base_provider.py` + `ProviderSpec.is_web` field
3. One provider end-to-end (DeepSeek — simplest internal API, no OAuth)
4. Remaining providers one by one
5. CLI login/logout integration
6. Documentation update
