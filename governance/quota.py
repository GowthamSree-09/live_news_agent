"""One shared limiter for CrewAI and AutoGen."""

import asyncio
import threading
import time
from collections import Counter, deque
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone

import config  # noqa: F401  (switches telemetry off before CrewAI is imported)
from autogen_ext.models.openai import OpenAIChatCompletionClient
from crewai.hooks import before_llm_call

import config
from storage.database import PACIFIC, count_usage_today, record_usage


# What the current thread is doing, so each LLM call is counted for the right job.
current_purpose: ContextVar[str] = ContextVar("current_purpose", default="digest")


class QuotaReached(RuntimeError):
    """Raised when today's free LLM calls are used up."""


class LLMQuota:
    """One shared limiter for every LLM call in the app."""

    def __init__(self, per_minute: int, per_day: int, used_today, record_call):
        """Keep the limits and the two small SQLite functions."""
        self.per_minute, self.per_day = per_minute, per_day
        self.used_today, self.record_call = used_today, record_call
        self.recent, self.lock = deque(), threading.Lock()
        self.calls_by_purpose: Counter = Counter()  # since the app started
        self.tokens_by_purpose: Counter = Counter()

    def add_tokens(self, tokens: int) -> None:
        """Count the tokens of a finished step."""
        self.tokens_by_purpose[current_purpose.get()] += tokens

    def totals(self, purpose: str) -> tuple[int, int]:
        """Return (LLM calls, tokens) for one purpose since the app started."""
        return self.calls_by_purpose[purpose], self.tokens_by_purpose[purpose]

    def wait_for_slot(self) -> None:
        """Wait until one more call is allowed, then record it."""
        with self.lock:
            if self.used_today() >= self.per_day:
                raise QuotaReached("Today's free LLM limit is used up.")
            while self.recent and time.monotonic() - self.recent[0] >= 60:
                self.recent.popleft()
            if len(self.recent) >= self.per_minute:
                time.sleep(max(0, 60 - (time.monotonic() - self.recent[0])))
                self.recent.popleft()
            self.recent.append(time.monotonic())
            self.record_call()
            self.calls_by_purpose[current_purpose.get()] += 1


def connect_crewai(quota: LLMQuota) -> None:
    """Call once at startup: every CrewAI LLM call now waits for a slot."""

    @before_llm_call
    def _limit(context):
        try:
            quota.wait_for_slot()
        except QuotaReached:
            return False  # CrewAI ignores errors raised here; only False blocks the call
        return None


class LimitedGeminiClient(OpenAIChatCompletionClient):
    """AutoGen client that uses the same limiter."""

    quota: LLMQuota | None = None

    async def create(self, *args, **kwargs):
        """Wait for a slot, then make the normal call."""
        await asyncio.to_thread(self.quota.wait_for_slot)
        return await super().create(*args, **kwargs)


_shared_quota: LLMQuota | None = None


def get_quota() -> LLMQuota:
    """Return the app's one limiter, connecting it to CrewAI the first time."""
    global _shared_quota
    if _shared_quota is None:
        _shared_quota = LLMQuota(
            config.LLM_CALLS_PER_MINUTE,
            config.LLM_CALLS_PER_DAY,
            used_today=lambda: count_usage_today("gemini"),
            record_call=lambda: record_usage("gemini", current_purpose.get()),
        )
        connect_crewai(_shared_quota)
    return _shared_quota


def reset_time_text() -> str:
    """Say when the free day resets, in this computer's local time."""
    tomorrow = datetime.now(timezone.utc).astimezone(PACIFIC).date() + timedelta(days=1)
    midnight = datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=PACIFIC)
    return midnight.astimezone().strftime("%d %b at %H:%M (your time)")


def check_chat_quota() -> None:
    """Refuse a question when too few free LLM calls remain."""
    llm_left = config.LLM_CALLS_PER_DAY - count_usage_today("gemini")
    if llm_left < config.MIN_LLM_CALLS_FOR_CHAT:
        raise QuotaReached(
            f"Not enough free LLM calls left for a question ({max(llm_left, 0)} left, "
            f"{config.MIN_LLM_CALLS_FOR_CHAT} needed). The limit resets on {reset_time_text()}."
        )


def check_digest_quota() -> None:
    """Refuse to start a digest that would probably run out half way."""
    llm_left = config.LLM_CALLS_PER_DAY - count_usage_today("gemini")
    searches_left = config.SEARCHES_PER_DAY - count_usage_today("tavily")
    if llm_left < config.MIN_LLM_CALLS_FOR_DIGEST:
        raise QuotaReached(
            f"Not enough free LLM calls left for a digest ({max(llm_left, 0)} left, "
            f"{config.MIN_LLM_CALLS_FOR_DIGEST} needed). The limit resets on {reset_time_text()}."
        )
    if searches_left < config.MAX_SEARCHES_PER_DIGEST:
        raise QuotaReached(
            f"Not enough free searches left for a digest ({max(searches_left, 0)} left, "
            f"{config.MAX_SEARCHES_PER_DIGEST} needed). The limit resets on {reset_time_text()}."
        )
