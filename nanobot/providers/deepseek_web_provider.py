# nanobot/providers/deepseek_web_provider.py
"""DeepSeek web provider — connects to chat.deepseek.com internal API.

Authentication: Bearer token from Authorization header (not API key).
Run `nanobot provider login deepseek-web` to save your token.

Protocol: DeepSeek's proprietary session-based API with PoW challenge per request.
The PoW is solved via the official WASM module (deepseek_pow.wasm) using Node.js.
"""
from __future__ import annotations

import asyncio
import base64
import json
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from nanobot.providers.base import LLMProvider, LLMResponse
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


def _extract_last_user_message(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            return content if isinstance(content, str) else str(content)
    return ""


def _parse_deepseek_sse(event: dict[str, Any]) -> str | None:
    """Extract incremental text from DeepSeek's proprietary SSE event format."""
    # Full response object: {"v": {"response": {"fragments": [{"content": "..."}]}}}
    v = event.get("v")
    if isinstance(v, dict):
        response = v.get("response", {})
        fragments = response.get("fragments") or []
        for frag in fragments:
            if frag.get("type") == "RESPONSE":
                return frag.get("content") or ""

    # Patch operation: {"p": "response/fragments/0/content", "o": "SET", "v": "full_text"}
    # We handle BATCH patches that update fragment content
    p = event.get("p", "")
    o = event.get("o", "")
    if o == "SET" and "fragments" in p and "content" in p:
        return str(event.get("v", ""))

    return None


def _is_finished(event: dict[str, Any]) -> bool:
    """Return True when DeepSeek signals the stream is complete."""
    p = event.get("p", "")
    v = event.get("v")
    if "status" in p and v in ("FINISHED", "finished"):
        return True
    # Also check full-object finished
    if isinstance(event.get("v"), dict):
        resp = event["v"].get("response", {})
        if resp.get("status") in ("FINISHED", "finished"):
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
            raise WebSessionExpiredError(
                "Not logged in. Run: nanobot provider login deepseek-web"
            )
        if self._auth.is_expired(token):
            raise WebSessionExpiredError(
                "Session expired. Run: nanobot provider login deepseek-web"
            )
        return token

    async def _do_request(
        self,
        messages: list[dict[str, Any]],
        on_content_delta: Callable[[str], Awaitable[None]] | None,
    ) -> LLMResponse:
        token = self._get_token()
        bearer = token.get("bearer", "")
        cookie = token.get("cookie", "")
        if not bearer:
            raise WebSessionExpiredError(
                "Missing bearer token. Run: nanobot provider login deepseek-web"
            )

        hdrs = _auth_headers(bearer, cookie)

        # Parallelize session creation and PoW solving
        session_id, pow_hdr = await asyncio.gather(
            _create_session(hdrs),
            _get_pow_header(hdrs),
        )

        prompt = _extract_last_user_message(messages)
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

        # Track accumulated content — DeepSeek sends full content in patches
        accumulated = ""
        last_seen_content = ""
        finish_reason = "stop"

        timeout = httpx.Timeout(120.0, connect=30.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            async with client.stream("POST", _CHAT_URL, headers=request_headers, json=body) as response:
                if response.status_code == 401:
                    raise WebSessionExpiredError(
                        "Session expired. Run: nanobot provider login deepseek-web"
                    )
                response.raise_for_status()

                async for event in iter_sse(response):
                    if _is_finished(event):
                        break

                    content = _parse_deepseek_sse(event)
                    if content is None:
                        continue

                    # DeepSeek sends accumulated_content, compute delta
                    if len(content) > len(last_seen_content):
                        delta = content[len(last_seen_content):]
                        last_seen_content = content
                        accumulated += delta
                        if on_content_delta and delta:
                            await on_content_delta(delta)

        return LLMResponse(
            content=accumulated or None,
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
        return await self._do_request(messages, on_content_delta=None)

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
        return await self._do_request(messages, on_content_delta=on_content_delta)

    def logout(self) -> None:
        self._auth.clear("deepseek_web")
