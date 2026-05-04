# nanobot/providers/deepseek_web_provider.py
"""DeepSeek web provider — connects to chat.deepseek.com internal API.

Authentication: Bearer token from Authorization header (not API key).
Run `nanobot provider login deepseek-web` to save your token.

Protocol: DeepSeek's proprietary session-based API with PoW challenge per request.
The PoW is solved via the official WASM module (deepseek_pow.wasm) using Node.js.

Tool calling: implemented via prompt engineering since the web API has no native
function-calling support. Tool definitions are injected into the system prompt,
and <tool_call> JSON blocks in the response are parsed into ToolCallRequests.
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from nanobot.providers.openai_responses import iter_sse
from nanobot.providers.web_session_auth import WebSessionAuth, WebSessionExpiredError, _DEFAULT_STORAGE_DIR

_POW_CHALLENGE_URL = "https://chat.deepseek.com/api/v0/chat/create_pow_challenge"
_SESSION_CREATE_URL = "https://chat.deepseek.com/api/v0/chat_session/create"
_CHAT_URL = "https://chat.deepseek.com/api/v0/chat/completion"
_DEFAULT_MODEL = "deepseek-web/deepseek-chat"

_SOLVER_PATH = Path(__file__).parent / "deepseek_pow_solver.mjs"

_STATIC_HEADERS = {
    "Accept": "*/*",
    "Origin": "https://chat.deepseek.com",
    "Referer": "https://chat.deepseek.com/",
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36"
    ),
    "x-app-version": "20241129.1",
    "x-client-locale": "zh_CN",
    "x-client-platform": "web",
    "x-client-timezone-offset": "28800",
    "x-client-version": "2.0.0",
}

# Injected into the system prompt when tools are available.
_TOOL_CALLING_INSTRUCTIONS = """
You have access to tools. To call a tool, output a JSON block in this exact format:

<tool_call>
{"name": "tool_name", "arguments": {"arg1": "value1", "arg2": "value2"}}
</tool_call>

Rules:
- Call exactly one tool per <tool_call> block.
- You may call multiple tools sequentially in one response.
- After outputting a <tool_call>, stop and wait — the result will be provided.
- Only call tools that are listed below.
- Do not fabricate tool results.

Available tools:
"""

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?})\s*</tool_call>",
    re.DOTALL,
)


def _format_tool_definitions(tools: list[dict[str, Any]]) -> str:
    lines = []
    for tool in tools:
        fn = tool.get("function", {})
        name = fn.get("name", "")
        desc = fn.get("description", "")
        params = fn.get("parameters", {})
        props = params.get("properties", {})
        required = set(params.get("required") or [])

        param_parts = []
        for pname, pdef in props.items():
            ptype = pdef.get("type", "any")
            pdesc = pdef.get("description", "")
            req = " [required]" if pname in required else ""
            param_parts.append(f"    {pname} ({ptype}){req}: {pdesc}")

        param_text = "\n".join(param_parts) if param_parts else "    (no parameters)"
        lines.append(f"- {name}: {desc}\n{param_text}")
    return "\n".join(lines)


def _extract_content(msg: dict[str, Any]) -> str:
    content = msg.get("content") or ""
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") for part in content if part.get("type") == "text"
        )
    return str(content)


def _messages_to_prompt(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> str:
    """Convert the full messages array to a single formatted prompt string."""
    parts: list[str] = []

    # Collect system messages and prepend tool instructions if needed
    system_texts = [_extract_content(m) for m in messages if m.get("role") == "system"]
    system_text = "\n\n".join(system_texts)

    if tools:
        tool_text = _TOOL_CALLING_INSTRUCTIONS + _format_tool_definitions(tools)
        system_text = (system_text + "\n\n" + tool_text).strip() if system_text else tool_text.strip()

    if system_text:
        parts.append(f"[System]\n{system_text}")

    # Render conversation turns
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue

        if role == "user":
            content = _extract_content(msg)
            parts.append(f"[Human]\n{content}")

        elif role == "assistant":
            content = _extract_content(msg)
            tool_calls = msg.get("tool_calls") or []
            tc_blocks = []
            for tc in tool_calls:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = fn.get("arguments", {})
                tc_blocks.append(
                    f"<tool_call>\n{json.dumps({'name': fn.get('name'), 'arguments': args}, ensure_ascii=False)}\n</tool_call>"
                )
            assistant_text = content or ""
            if tc_blocks:
                assistant_text = (assistant_text + "\n" + "\n".join(tc_blocks)).strip()
            parts.append(f"[Assistant]\n{assistant_text}")

        elif role == "tool":
            name = msg.get("name", "tool")
            content = _extract_content(msg)
            parts.append(f"[Tool result: {name}]\n{content}")

    return "\n\n".join(parts)


def _parse_tool_calls(text: str) -> tuple[str, list[ToolCallRequest]]:
    """Extract <tool_call> blocks from response text. Returns (clean_text, tool_calls)."""
    tool_calls: list[ToolCallRequest] = []
    for i, match in enumerate(_TOOL_CALL_RE.finditer(text)):
        raw = match.group(1).strip()
        try:
            data = json.loads(raw)
            name = data.get("name", "")
            arguments = data.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            tool_calls.append(ToolCallRequest(id=f"call_{i}", name=name, arguments=arguments))
        except json.JSONDecodeError:
            logger.warning("DeepSeek web: failed to parse tool_call JSON: {}", raw[:200])

    clean = _TOOL_CALL_RE.sub("", text).strip()
    return clean, tool_calls


def _auth_headers(bearer: str, cookie: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {bearer}",
        "Cookie": cookie,
        "Content-Type": "application/json",
        **_STATIC_HEADERS,
    }


async def _get_pow_header(headers: dict[str, str]) -> str:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(
            _POW_CHALLENGE_URL,
            headers=headers,
            json={"target_path": "/api/v0/chat/completion"},
        )
        r.raise_for_status()
        biz = r.json()["data"]["biz_data"]["challenge"]

    result = await asyncio.to_thread(
        subprocess.run,
        [
            "node",
            str(_SOLVER_PATH),
            biz["challenge"],
            biz["salt"],
            str(biz["difficulty"]),
            str(biz["expire_at"]),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"PoW solver failed: {result.stderr[:200]}")

    answer = json.loads(result.stdout)["answer"]
    solution = {
        "algorithm": "DeepSeekHashV1",
        "challenge": biz["challenge"],
        "salt": biz["salt"],
        "answer": answer,
        "signature": biz["signature"],
        "target_path": "/api/v0/chat/completion",
    }
    return base64.b64encode(json.dumps(solution, separators=(",", ":")).encode()).decode()


async def _create_session(headers: dict[str, str]) -> str:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(_SESSION_CREATE_URL, headers=headers, json={"character_id": None})
        r.raise_for_status()
        return r.json()["data"]["biz_data"]["chat_session"]["id"]


def _parse_deepseek_sse(event: dict[str, Any]) -> str | None:
    """Extract incremental text delta from DeepSeek's SSE event format.

    Four relevant shapes:
    - {"v": {"response": {"fragments": [{"content": "初始文字"}]}}}   initial chars (first 1-2 chars)
    - {"v": "text"}                                                    streaming token
    - {"p": "…/content", "o": "APPEND", "v": "text"}                 first-char append
    - {"v": {"response": {…}}}  with empty fragments                  setup — ignore
    """
    v = event.get("v")

    # Initial response object — extract the first fragment's content (often contains first 1-2 chars)
    if isinstance(v, dict):
        response = v.get("response", {})
        if response:
            for frag in (response.get("fragments") or []):
                if frag.get("type") == "RESPONSE":
                    content = frag.get("content") or ""
                    return content if content else None
        return None

    # Simple streaming token: {"v": "text"}
    if isinstance(v, str):
        return v

    # Explicit APPEND patch: {"p": "…", "o": "APPEND", "v": "text"}
    if event.get("o") == "APPEND" and isinstance(v, str):
        return v

    return None


def _is_finished(event: dict[str, Any]) -> bool:
    if event.get("o") == "SET" and event.get("v") in ("FINISHED", "finished"):
        return True
    if event.get("o") == "BATCH":
        for patch in event.get("v") or []:
            if isinstance(patch, dict) and patch.get("v") in ("FINISHED", "finished"):
                return True
    return False


class DeepSeekWebProvider(LLMProvider):
    """Provider using DeepSeek's web session (Bearer token) for free-tier access."""

    def __init__(
        self,
        default_model: str = _DEFAULT_MODEL,
        storage_dir: Path = _DEFAULT_STORAGE_DIR,
    ) -> None:
        super().__init__(api_key=None, api_base=None)
        self._provider_name = "deepseek_web"
        self.default_model = default_model
        self._auth = WebSessionAuth(storage_dir=storage_dir)

    def get_default_model(self) -> str:
        return self.default_model

    def _get_token(self) -> dict:
        token = self._auth.load("deepseek_web")
        if not token:
            raise WebSessionExpiredError("Not logged in. Run: nanobot provider login deepseek-web")
        if self._auth.is_expired(token):
            raise WebSessionExpiredError("Session expired. Run: nanobot provider login deepseek-web")
        return token

    async def _do_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        on_content_delta: Callable[[str], Awaitable[None]] | None,
    ) -> LLMResponse:
        token = self._get_token()
        bearer = token.get("bearer", "")
        cookie = token.get("cookie", "")
        if not bearer:
            raise WebSessionExpiredError("Missing bearer token. Run: nanobot provider login deepseek-web")

        hdrs = _auth_headers(bearer, cookie)

        session_id, pow_hdr = await asyncio.gather(
            _create_session(hdrs),
            _get_pow_header(hdrs),
        )

        prompt = _messages_to_prompt(messages, tools)
        request_headers = {**hdrs, "x-ds-pow-response": pow_hdr}
        body = {
            "chat_session_id": session_id,
            "parent_message_id": None,
            "model_type": None,
            "prompt": prompt,
            "ref_file_ids": [],
            "thinking_enabled": False,
            "search_enabled": False,
            "preempt": False,
        }

        accumulated = ""
        finish_reason = "stop"
        # Suppress streaming when tools are present — tool call blocks must be
        # parsed from the complete response, and partial <tool_call> tags look messy.
        effective_callback = on_content_delta if not tools else None

        timeout = httpx.Timeout(120.0, connect=30.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            async with client.stream("POST", _CHAT_URL, headers=request_headers, json=body) as response:
                if response.status_code == 401:
                    raise WebSessionExpiredError("Session expired. Run: nanobot provider login deepseek-web")
                response.raise_for_status()

                async for event in iter_sse(response):
                    if _is_finished(event):
                        break
                    delta = _parse_deepseek_sse(event)
                    if delta is None:
                        continue
                    accumulated += delta
                    if effective_callback and delta:
                        await effective_callback(delta)

        clean_content, tool_calls = _parse_tool_calls(accumulated)

        if tool_calls:
            finish_reason = "tool_calls"

        return LLMResponse(
            content=clean_content or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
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
        return await self._do_request(messages, tools, on_content_delta=None)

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
        return await self._do_request(messages, tools, on_content_delta=on_content_delta)

    def logout(self) -> None:
        self._auth.clear("deepseek_web")
