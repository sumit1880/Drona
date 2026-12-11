"""Pytest fixtures ensuring tests never use the real API key or real data/ai_cache.json."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st

import core.analyst as analyst_mod
import core.perception as perception_mod
import core.pipeline as pipeline_mod


@pytest.fixture(autouse=True)
def _isolate_secrets_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Block real API keys and redirect AI cache paths to a temp directory for every test."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(st, "secrets", {})

    isolated_cache = tmp_path / "isolated_ai_cache.json"
    monkeypatch.setattr(perception_mod, "DEFAULT_CACHE_PATH", isolated_cache)
    monkeypatch.setattr(pipeline_mod, "DEFAULT_CACHE_PATH", isolated_cache)
    monkeypatch.setattr(analyst_mod, "DEFAULT_CACHE_PATH", isolated_cache)
