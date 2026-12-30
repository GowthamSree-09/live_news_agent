"""Shared test setup: tests never write to the real log or reuse cached answers."""

import pytest

import config
from governance import cache


@pytest.fixture(autouse=True)
def clean_log_and_cache(tmp_path, monkeypatch):
    """Send log lines to a temporary file and start with an empty cache."""
    monkeypatch.setattr(config, "LOG_PATH", tmp_path / "app.jsonl")
    cache.clear()
