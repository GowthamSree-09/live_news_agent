"""One REAL news run: fetch, clean, merge duplicates, score. No LLM and no search credits.

Run from the project folder:  python -m scripts.fetch_news
"""

import sys

import config
from news.clean import clean_headlines, merge_duplicates
from news.currents_client import fetch_headlines
from news.score import shortlist
from storage.database import count_usage_today, delete_expired_stories, finish_run, start_run


def main() -> int:
    """Print the counts and the 15 highest-scoring stories."""
    sys.stdout.reconfigure(errors="replace")  # Windows terminals may not show every symbol
    delete_expired_stories(config.RETENTION_DAYS)
    run_id = start_run()
    try:
        raw_items = fetch_headlines()
        items, dropped = clean_headlines(raw_items)
        stories = merge_duplicates(items)
        top = shortlist(stories)
    except Exception as error:  # record the failed run and show the real error, without keys
        finish_run(run_id, "failed", error_type=type(error).__name__)
        print(config.redact(f"FAILED {type(error).__name__}: {error}"))
        return 1
    # "fetch_only", not "success": no digest has been written yet.
    finish_run(run_id, "fetch_only", fetched=len(raw_items), kept=len(stories))

    print(f"\nFetched: {len(raw_items)}")
    print(f"Dropped as invalid: {sum(dropped.values())}")
    for reason, count in sorted(dropped.items()):
        print(f"  - {reason}: {count}")
    print(f"Merged as duplicates: {len(items) - len(stories)}")
    print(f"Kept: {len(stories)}")

    print(f"\nTop {len(top)} by importance score")
    print("rank score fresh cover topic  publisher / title")
    for rank, item in enumerate(top, start=1):
        print(
            f"{rank:>4} {item.importance_score:.3f} {item.freshness:.2f}  {item.coverage:.2f}  "
            f"{item.topic_match:.0f}      {item.publisher}: {item.title[:90]}"
        )
    print(f"\nCurrents requests used today: {count_usage_today('currents')} (free plan: 250)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
