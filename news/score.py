"""Importance score in plain Python. No LLM is used, so every number can be explained."""

from datetime import datetime, timezone

import config
from schemas import NewsItem, ScoredItem

SHORTLIST_SIZE = 15


def score_item(item: NewsItem, publisher_count: int, now: datetime) -> ScoredItem:
    """Score one story from its freshness, coverage and topic."""
    age_in_hours = max(0.0, (now - item.published_at).total_seconds() / 3600)
    freshness = max(0.0, 1 - age_in_hours / 48)
    coverage = min(publisher_count - 1, 3) / 3
    topic_match = 1.0 if config.PREFERRED_CATEGORIES & set(item.categories) else 0.0
    return ScoredItem(
        **item.model_dump(),
        freshness=freshness,
        coverage=coverage,
        topic_match=topic_match,
        importance_score=0.5 * freshness + 0.3 * coverage + 0.2 * topic_match,
    )


def shortlist(
    stories: list[tuple[NewsItem, int]],
    now: datetime | None = None,
    size: int = SHORTLIST_SIZE,
) -> list[ScoredItem]:
    """Return the highest-scoring stories, best first."""
    now = now or datetime.now(timezone.utc)
    scored = [score_item(item, count, now) for item, count in stories]
    scored.sort(key=lambda item: (item.importance_score, item.published_at), reverse=True)
    return scored[:size]
