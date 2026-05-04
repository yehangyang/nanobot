# nanobot/providers/gemini_web_provider.py
"""Gemini web provider — Google OAuth device flow + Gemini OpenAI-compat API."""
from __future__ import annotations

import time
import webbrowser
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from nanobot.providers.web_base_provider import WebSessionProvider, WebSSEChunk
from nanobot.providers.web_session_auth import _DEFAULT_STORAGE_DIR

# Google OAuth device flow — public "TV and Limited Input" client that supports
# device flow without a registered app.
_GOOGLE_DEVICE_CODE_URL = "https://oauth2.googleapis.com/device/code"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
# Google's publicly distributed "TV and Limited Input" device-flow client.
# This client ID/secret is intentionally public and is safe to embed in
# open-source applications (per Google's device flow documentation).
_GOOGLE_CLIENT_ID = "861906282037-gu0u7u63s0bnvv5vs0ubrdc8hvnob8kp.apps.googleusercontent.com"
_GOOGLE_CLIENT_SECRET = "GOCSPX-OTGBZwrPdO0fPJlDrp7nVwkqrLs"  # noqa: S105
_GOOGLE_SCOPE = "https://www.googleapis.com/auth/generative-language"

_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
_DEFAULT_MODEL = "gemini-web/gemini-2.0-flash"


class GeminiWebProvider(WebSessionProvider):
    """Provider using Google OAuth device flow for free-tier Gemini access."""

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
        headers = {
            "Authorization": f"Bearer {token['access_token']}",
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
        choices = event.get("choices")
        if not choices:
            return None
        choice = choices[0]
        delta = choice.get("delta") or {}
        content_delta = delta.get("content") or ""
        finish_reason = choice.get("finish_reason")
        if not content_delta and not finish_reason:
            return None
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
                data={"client_id": _GOOGLE_CLIENT_ID, "scope": _GOOGLE_SCOPE},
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
                    printer("✓ Authenticated with Gemini")
                    return
                error = poll.json().get("error")
                if error == "authorization_pending":
                    continue
                if error == "slow_down":
                    interval += 5
                    continue
                raise RuntimeError(f"Gemini OAuth error: {error}")

        raise RuntimeError("Gemini device flow timed out.")
