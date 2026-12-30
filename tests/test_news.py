"""News data tests. No real API is called and no model is loaded."""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from news import currents_client
from news.clean import DATE_FORMAT, clean_headlines, merge_duplicates
from news.score import shortlist
from storage.database import connect, delete_expired_stories, finish_run, start_run

NOW = datetime(2026, 3, 24, 12, 0, tzinfo=timezone.utc)


def make_raw(**changes) -> dict:
    """Build one fake Currents headline."""
    raw = {
        "id": "a1",
        "title": "A title",
        "description": "A description",
        "url": "https://www.example.com/story",
        "category": ["Technology"],
        "published": (NOW - timedelta(hours=12)).strftime(DATE_FORMAT),
    }
    return raw | changes


def make_item(**changes):
    """Build one clean NewsItem."""
    return clean_headlines([make_raw(**changes)], NOW)[0][0]


def test_valid_item_is_cleaned():
    item = make_item()
    assert item.publisher == "example.com"
    assert item.categories == ["technology"]


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"title": "  "}, "no title"),
        ({"description": None}, "no description"),
        ({"published": "yesterday"}, "invalid date"),
        ({"published": None}, "invalid date"),
        ({"published": "2026-03-20 11:00:00 +0000"}, "older than 48 hours"),
        ({"url": "javascript:alert(1)"}, "bad link"),
        ({"url": "ftp://example.com/x"}, "bad link"),
        ({"url": "http://[broken"}, "bad link"),
    ],
)
def test_bad_items_are_dropped_with_a_reason(changes, reason):
    items, dropped = clean_headlines([make_raw(**changes)], NOW)
    assert items == []
    assert dropped == {reason: 1}


def test_duplicates_keep_newest_and_count_publishers():
    old = make_item(id="old", url="https://one.com/x", title="same")
    new = make_item(
        id="new",
        url="https://two.com/x",
        title="same",
        published=(NOW - timedelta(hours=1)).strftime(DATE_FORMAT),
    )
    repeat = make_item(id="again", url="https://two.com/y", title="same")
    other = make_item(id="other", title="other")

    def fake_embed(titles: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if title == "same" else [0.0, 1.0] for title in titles]

    stories = merge_duplicates([old, new, repeat, other], embed=fake_embed)
    assert [(item.id, count) for item, count in stories] == [("new", 2), ("other", 1)]
    assert merge_duplicates([], embed=fake_embed) == []


def test_score_formula():
    [scored] = shortlist([(make_item(), 3)], now=NOW)
    assert scored.freshness == pytest.approx(0.75)
    assert scored.coverage == pytest.approx(2 / 3)
    assert scored.topic_match == 1
    assert scored.importance_score == pytest.approx(0.5 * 0.75 + 0.3 * 2 / 3 + 0.2)


def test_shortlist_is_sorted_and_capped():
    stories = [(make_item(id=str(n), category=["sports"]), n % 4 + 1) for n in range(20)]
    top = shortlist(stories, now=NOW)
    scores = [item.importance_score for item in top]
    assert len(top) == 15
    assert scores == sorted(scores, reverse=True)
    assert len(shortlist(stories[:3], now=NOW)) == 3  # fewer than 5 stories is fine


def fake_currents(monkeypatch, replies: list) -> list[int]:
    """Replace the network: each request takes the next reply. Returns the pages asked for."""
    asked: list[int] = []

    def fake_get(url, headers, params, timeout):
        asked.append(params["page_number"])
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(currents_client.httpx, "get", fake_get)
    monkeypatch.setattr(currents_client, "record_usage", lambda *args: None)
    monkeypatch.setattr(currents_client.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(currents_client.config, "CURRENTS_API_KEY", "fake-key")
    return asked


def page_reply(*ids: str) -> httpx.Response:
    """A fake successful Currents reply."""
    return httpx.Response(200, json={"status": "ok", "news": [{"id": i} for i in ids]})


def test_fetch_reads_three_pages(monkeypatch):
    asked = fake_currents(monkeypatch, [page_reply("1"), page_reply("2"), page_reply("3")])
    assert len(currents_client.fetch_headlines()) == 3
    assert asked == [1, 2, 3]


@pytest.mark.parametrize("status", [401, 403, 429])
def test_client_errors_are_not_retried(monkeypatch, status):
    asked = fake_currents(monkeypatch, [httpx.Response(status)])
    with pytest.raises(currents_client.NewsError, match=str(status)):
        currents_client.fetch_headlines()
    assert len(asked) == 1


def test_timeout_is_retried_twice_then_fails(monkeypatch):
    asked = fake_currents(monkeypatch, [httpx.ReadTimeout("slow")] * 3)
    with pytest.raises(currents_client.NewsError, match="ReadTimeout"):
        currents_client.fetch_headlines()
    assert len(asked) == 3


def test_server_error_then_success(monkeypatch):
    fake_currents(monkeypatch, [httpx.Response(503), page_reply("1")])
    assert currents_client.fetch_headlines(pages=1) == [{"id": "1"}]


def test_run_is_recorded_and_old_stories_are_deleted(tmp_path):
    db_path = tmp_path / "test.db"
    run_id = start_run(db_path)
    finish_run(run_id, "fetch_only", fetched=60, kept=40, db_path=db_path)
    now = datetime.now(timezone.utc)
    with closing(connect(db_path)) as connection, connection:
        for age in (timedelta(days=8), timedelta(days=1)):
            connection.execute(
                """INSERT INTO stories (run_id, rank, title, publisher, url, published_at,
                   importance_score, editor_reason, brief, sources_json, review_reason,
                   created_at) VALUES (?, 1, 't', 'p', 'u', 'd', 0.5, 'r', 'b', '[]', 'ok', ?)""",
                (run_id, (now - age).isoformat()),
            )
    assert delete_expired_stories(7, db_path) == 1
    with closing(sqlite3.connect(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM stories").fetchone()[0] == 1
        assert connection.execute("SELECT status, kept FROM runs").fetchone() == ("fetch_only", 40)
