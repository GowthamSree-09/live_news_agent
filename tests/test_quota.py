"""Limiter and usage-table tests. No real API is ever called."""

import asyncio
from types import SimpleNamespace

import pytest
from crewai import LLM, Agent, Crew, Task
from crewai.hooks import clear_before_llm_call_hooks

from governance import quota as quota_module
from governance.quota import LimitedGeminiClient, LLMQuota, QuotaReached, connect_crewai
from storage.database import count_usage_today, record_usage


def make_quota(per_minute: int, per_day: int) -> tuple[LLMQuota, list[int]]:
    """Build a limiter that counts calls in a plain list."""
    calls: list[int] = []
    quota = LLMQuota(per_minute, per_day, lambda: len(calls), lambda: calls.append(1))
    return quota, calls


def test_daily_limit_blocks_extra_call():
    quota, calls = make_quota(per_minute=10, per_day=2)
    quota.wait_for_slot()
    quota.wait_for_slot()
    with pytest.raises(QuotaReached):
        quota.wait_for_slot()
    assert len(calls) == 2


def test_minute_limit_waits(monkeypatch):
    clock = SimpleNamespace(now=1000.0, slept=[])

    def fake_sleep(seconds: float) -> None:
        clock.slept.append(seconds)
        clock.now += seconds

    fake_time = SimpleNamespace(monotonic=lambda: clock.now, sleep=fake_sleep)
    monkeypatch.setattr(quota_module, "time", fake_time)
    quota, calls = make_quota(per_minute=2, per_day=100)
    for _ in range(3):
        quota.wait_for_slot()
    assert clock.slept == [60]
    assert len(calls) == 3


def test_usage_is_counted_per_service(tmp_path):
    db_path = tmp_path / "test.db"
    record_usage("gemini", "test", db_path)
    record_usage("gemini", "test", db_path)
    record_usage("tavily", "test", db_path)
    assert count_usage_today("gemini", db_path) == 2
    assert count_usage_today("tavily", db_path) == 1
    assert count_usage_today("currents", db_path) == 0


def test_quota_blocks_crewai():
    quota, calls = make_quota(per_minute=10, per_day=0)
    clear_before_llm_call_hooks()
    connect_crewai(quota)
    agent = Agent(
        role="Tester",
        goal="Say hello",
        backstory="A test agent.",
        llm=LLM(model="gemini/gemini-3.5-flash-lite", api_key="fake-key"),
    )
    task = Task(description="Say hello.", expected_output="A greeting.", agent=agent)
    try:
        with pytest.raises(Exception, match="(?i)blocked"):
            Crew(agents=[agent], tasks=[task]).kickoff()
    finally:
        clear_before_llm_call_hooks()
    assert calls == []


def test_quota_blocks_autogen():
    quota, calls = make_quota(per_minute=10, per_day=0)
    client = LimitedGeminiClient(
        model="gemini-3.5-flash-lite",
        api_key="fake-key",
        base_url="http://127.0.0.1:9/",  # nothing listens here
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": True,
        },
    )
    client.quota = quota
    with pytest.raises(QuotaReached):
        asyncio.run(client.create([]))
    assert calls == []
