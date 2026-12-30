"""The whole digest, step by step, plus the lock that allows only one run at a time."""

import json
import logging
import re
import threading
import time
import uuid

import config
from agents.digest_crew import pick_stories, research_stories, write_briefs
from agents.tools import SourceRegistry
from governance import cache
from governance.logging_utils import write_log
from governance.quota import QuotaReached, check_digest_quota, get_quota, reset_time_text
from guardrails.grounding import check_brief, get_numbers, get_tags
from guardrails.input_checks import is_safe
from news.clean import clean_headlines, merge_duplicates
from news.currents_client import NewsError, fetch_headlines
from news.score import shortlist
from review.autogen_review import review_drafts
from schemas import ScoredItem, Source, StoryBrief
from storage.database import (
    count_usage_today,
    delete_expired_stories,
    finish_run,
    save_stories,
    saved_stories,
    start_run,
)
from storage import vector_store

MIN_GOOD_STORIES = 3
MAX_RETRIES = 2
TEMPORARY_ERROR = re.compile(
    r"\b(429|500|502|503|504)\b|UNAVAILABLE|ConnectError|ConnectionError|Timeout"
)

run_lock = threading.Lock()  # shared by the Refresh button and the schedule
status: dict = {"running": False, "step": "", "error": None, "llm_calls": None}


class DigestError(RuntimeError):
    """Raised when a good digest cannot be made. The message is safe to show."""


def with_retries(step, *args):
    """Retry a temporary LLM error at most twice, waiting longer each time."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return step(*args)
        except QuotaReached:
            raise
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
            temporary = TEMPORARY_ERROR.search(text) and "PerDay" not in text
            if attempt == MAX_RETRIES or not temporary:
                raise
            time.sleep(20 * (attempt + 1))


def friendly_error(error: Exception, what: str = "digest") -> str:
    """Turn an error into a short message without keys or details."""
    text = f"{type(error).__name__}: {error}"
    if isinstance(error, (DigestError, NewsError, QuotaReached)):
        return config.redact(str(error))
    if "LLMCallBlocked" in text or "PerDay" in text:
        return f"Today's free LLM limit is used up. It resets on {reset_time_text()}."
    if "429" in text:
        return "Gemini is busy (too many requests). Try again in a minute."
    if re.search(r"API_KEY_INVALID|API key not valid|\b(401|403)\b|PermissionDenied|Authentication", text):
        return "Gemini rejected the API key. Check GEMINI_API_KEY in the .env file."
    if re.search(r"\b(500|502|503|504)\b|UNAVAILABLE", text):
        return "Gemini is temporarily unavailable. Try again in a few minutes."
    if re.search(r"ConnectError|ConnectionError|Timeout", text):
        return "Could not reach Gemini. Check your internet connection."
    return f"The {what} failed ({type(error).__name__}). See the terminal for details."


def collect_shortlist() -> tuple[int, int, list[ScoredItem]]:
    """Fetch, clean and score the news. Returns (fetched, kept, top stories)."""
    raw_items = fetch_headlines()
    items, _ = clean_headlines(raw_items)
    safe = [item for item in items if is_safe(f"{item.title}\n{item.description}", item.url)]
    stories = merge_duplicates(safe)
    return len(raw_items), len(stories), shortlist(stories)


def choose_headline(draft: StoryBrief, item: ScoredItem, sources: dict[str, Source]) -> str:
    """Use the Writer's headline only if its numbers appear in the sources."""
    source_text = " ".join(f"{source.title} {source.text}" for source in sources.values())
    headline = draft.headline.strip()
    if headline and get_numbers(headline) <= get_numbers(source_text):
        return headline
    return item.title


def write_reviewed_stories(
    chosen: list[ScoredItem], reasons: list[str], registry: SourceRegistry
) -> list[dict]:
    """Research, write, check, review and check again. Bad stories are skipped."""
    status["step"] = "Researching the five stories"
    notes = with_retries(research_stories, registry, chosen)
    status["step"] = "Writing the briefs"
    drafts = with_retries(write_briefs, registry, chosen, notes)

    checked: dict[str, str] = {}
    for number, draft in drafts.items():
        text, problems = check_brief(draft.brief, registry.for_story(number))
        if problems:
            logging.warning("Story %s: removed sentences (%s)", number, ", ".join(problems))
        if text:
            checked[f"d{number}"] = text
    if len(checked) < MIN_GOOD_STORIES:
        raise DigestError("Too few briefs passed the source check.")

    status["step"] = "Reviewing the briefs"
    cited = {tag for text in checked.values() for tag in get_tags(text)}
    sources = [source for key, source in registry.sources.items() if key in cited]
    review = with_retries(review_drafts, checked, sources)

    stories: list[dict] = []
    for verdict in sorted(review.verdicts, key=lambda v: int(v.draft_id[1:])):
        number = int(verdict.draft_id[1:])
        story_sources = registry.for_story(number)
        text, _ = check_brief(verdict.final_answer, story_sources)
        if not verdict.approved or not text:
            logging.warning("Story %s was not approved", number)
            continue
        item = chosen[number - 1]
        links = [
            {"id": key, "title": story_sources[key].title, "url": story_sources[key].url}
            for key in dict.fromkeys(get_tags(text))
        ]
        stories.append(
            {
                "rank": len(stories) + 1,
                "title": choose_headline(drafts[number], item, story_sources),
                "publisher": item.publisher,
                "url": item.url,
                "published_at": item.published_at.isoformat(),
                "importance_score": item.importance_score,
                "editor_reason": reasons[number - 1],
                "brief": text,
                "sources_json": json.dumps(links),  # links only, never the source text
                "review_reason": verdict.reason,
            }
        )
    if len(stories) < MIN_GOOD_STORIES:
        raise DigestError("Fewer than 3 stories passed the review.")
    return stories


def update_search_index() -> None:
    """Keep ChromaDB in step with SQLite. A problem here must not lose a finished digest."""
    try:
        vector_store.sync_index(saved_stories())
    except Exception as error:
        logging.warning("Search index not updated (%s)", type(error).__name__)


def log_digest(status_text: str, started: float, **fields) -> None:
    """Write the one log line of a digest run."""
    write_log(
        "digest", uuid.uuid4().hex, status=status_text,
        duration_s=round(time.monotonic() - started, 2), **fields,
    )


def run_digest() -> int:
    """Make one digest, write one log line and clear the answer cache."""
    quota = get_quota()
    calls_before, tokens_before = quota.totals("digest")
    started = time.monotonic()
    result, error_type = "error", None
    try:
        llm_calls = make_digest()
        result = "ok"
        cache.clear()  # old answers may not match the new news
        return llm_calls
    except Exception as error:
        error_type = type(error).__name__
        if isinstance(error, QuotaReached) or "LLMCallBlocked" in error_type:
            result = "quota_refused"
        raise
    finally:
        calls, tokens = quota.totals("digest")
        log_digest(result, started, llm_calls=calls - calls_before,
                   tokens=tokens - tokens_before, error_type=error_type)


def make_digest() -> int:
    """Make one reviewed digest and return how many LLM calls it used."""
    check_digest_quota()
    quota = get_quota()
    calls_before = quota.calls_by_purpose["digest"]
    searches_before = count_usage_today("tavily")
    delete_expired_stories(config.RETENTION_DAYS)
    update_search_index()  # expired stories leave ChromaDB too
    run_id = start_run()
    counts = {"fetched": 0, "kept": 0}

    def used() -> dict:
        """This run's usage so far."""
        return {
            "llm_calls": quota.calls_by_purpose["digest"] - calls_before,
            "searches": max(0, count_usage_today("tavily") - searches_before),
        }

    try:
        status["step"] = "Fetching headlines"
        counts["fetched"], counts["kept"], top = collect_shortlist()
        if len(top) < 5:
            raise DigestError("Fewer than 5 usable headlines were found.")
        status["step"] = "Choosing the top stories"
        picks = with_retries(pick_stories, top)
        by_id = {item.id: item for item in top}
        chosen = [by_id[pick.item_id] for pick in picks]
        registry = SourceRegistry()
        for number, item in enumerate(chosen, start=1):
            registry.add(number, item.title, item.url,
                         f"{item.description} (published {item.published_at.date()})")
        stories = write_reviewed_stories(chosen, [p.reason for p in picks], registry)
        save_stories(run_id, stories)
    except Exception as error:  # the previous digest stays on the page
        finish_run(run_id, "failed", error_type=type(error).__name__, **counts, **used())
        raise
    finish_run(run_id, "success", **counts, **used())
    update_search_index()
    return used()["llm_calls"]


def run_and_release() -> None:
    """Run a digest in the background and always free the lock."""
    try:
        calls = run_digest()
        status["llm_calls"] = calls
        print(f"Digest finished. LLM calls used: {calls}")
    except Exception as error:
        status["error"] = friendly_error(error)
        print(config.redact(f"Digest failed: {type(error).__name__}: {error}")[:800])
    finally:
        status.update(running=False, step="")
        run_lock.release()


def start_refresh() -> bool:
    """Start a digest in a background thread. False if one is already running."""
    if not run_lock.acquire(blocking=False):
        return False
    status.update(running=True, step="Starting", error=None)
    threading.Thread(target=run_and_release, daemon=True).start()
    return True
