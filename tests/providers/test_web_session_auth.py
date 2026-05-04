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
