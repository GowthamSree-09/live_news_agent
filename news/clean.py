"""Check raw headlines and merge the ones that tell the same story."""

import math
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from urllib.parse import urlparse

import config
from schemas import NewsItem

DATE_FORMAT = "%Y-%m-%d %H:%M:%S %z"
MAX_AGE = timedelta(hours=48)

Embedder = Callable[[list[str]], list[list[float]]]


def get_publisher(url: str) -> str | None:
    """Return the domain of an http or https link, or None if the link is unsafe or broken."""
    try:
        parts = urlparse(url)
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    return host.removeprefix("www.")


def check_item(raw: dict, now: datetime) -> NewsItem | str:
    """Return a clean NewsItem, or the reason why it was dropped."""
    title = str(raw.get("title") or "").strip()
    description = str(raw.get("description") or "").strip()
    url = str(raw.get("url") or "").strip()
    if not title:
        return "no title"
    if not description:
        return "no description"
    try:
        published_at = datetime.strptime(str(raw.get("published")), DATE_FORMAT)
    except ValueError:
        return "invalid date"
    if now - published_at > MAX_AGE:
        return "older than 48 hours"
    publisher = get_publisher(url)
    if publisher is None:
        return "bad link"
    return NewsItem(
        id=str(raw.get("id") or url),
        title=title,
        description=description,
        url=url,
        publisher=publisher,
        categories=[str(category).lower() for category in raw.get("category") or []],
        published_at=published_at.astimezone(timezone.utc),
    )


def clean_headlines(
    raw_items: list[dict], now: datetime | None = None
) -> tuple[list[NewsItem], Counter]:
    """Keep the valid headlines and count the dropped ones by reason."""
    now = now or datetime.now(timezone.utc)
    items: list[NewsItem] = []
    dropped: Counter = Counter()
    for raw in raw_items:
        result = check_item(raw, now)
        if isinstance(result, NewsItem):
            items.append(result)
        else:
            dropped[result] += 1
    return items, dropped


@lru_cache(maxsize=1)
def load_model():
    """Load the local embedding model once (downloaded on first use)."""
    from sentence_transformers import SentenceTransformer  # slow import, so done here

    return SentenceTransformer("all-MiniLM-L6-v2")


def embed_titles(titles: list[str]) -> list[list[float]]:
    """Turn titles into vectors on this computer. No API is used."""
    return load_model().encode(titles).tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """How alike two vectors are: 1 means the same direction."""
    size = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def merge_duplicates(
    items: list[NewsItem],
    embed: Embedder = embed_titles,
    threshold: float = config.DUPLICATE_THRESHOLD,
) -> list[tuple[NewsItem, int]]:
    """Return (newest item, number of different publishers) for each story."""
    if not items:
        return []
    newest_first = sorted(items, key=lambda item: item.published_at, reverse=True)
    vectors = embed([item.title for item in newest_first])
    stories: list[tuple[NewsItem, list[float], set[str]]] = []
    for item, vector in zip(newest_first, vectors):
        for _, story_vector, publishers in stories:
            if cosine_similarity(vector, story_vector) > threshold:
                publishers.add(item.publisher)
                break
        else:  # no story matched, so this is a new one
            stories.append((item, vector, {item.publisher}))
    return [(item, len(publishers)) for item, _, publishers in stories]
