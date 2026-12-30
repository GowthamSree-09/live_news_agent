"""Compare the two chunk sets and measure the "not found" threshold. Local and free.

Run from the project folder:  python -m evaluation.retrieval_eval
"""

import json
import tempfile
from pathlib import Path

import config  # noqa: F401  (loads settings first)
from storage.vector_store import CHUNKERS, get_client, rank_stories, sync_index

STORIES_PATH = Path(__file__).with_name("stories.json")
TOP_STORIES = 3

# Question -> ids of the stories that answer it.
IN_SCOPE = {
    "What happened with the flood barrier?": {1},
    "Which car is being recalled and why?": {3},
    "Who won the cricket final?": {5},
    "Has any bank changed its interest rates?": {6},
    "Is there news about saving electricity or power supply?": {8, 9},
    "Why is the rail tunnel late?": {11},
    "Any news about schools?": {7},
    "What did scientists find in the ocean?": {4},
}
OUT_OF_SCOPE = [
    "What is the price of gold today?",
    "Who won the football world cup?",
    "How do I cook rice?",
    "What did the president say about tariffs?",
    "Is there a new cure for cancer?",
    "What is the weather in London?",
]


def evaluate(name: str, path: Path) -> None:
    """Print similarities, the threshold and precision and recall for one collection."""
    print(f"\n=== {name} ===")
    inside, outside = [], []
    for question in IN_SCOPE:
        score = rank_stories(question, name, path)[0][1]
        inside.append(score)
        print(f"  in  {score:.3f}  {question}")
    for question in OUT_OF_SCOPE:
        score = rank_stories(question, name, path)[0][1]
        outside.append(score)
        print(f"  out {score:.3f}  {question}")
    overlap = max(outside) >= min(inside)
    threshold = round((min(inside) + max(outside)) / 2, 2)
    print(f"  lowest in-scope {min(inside):.3f}, highest out-of-scope {max(outside):.3f}")
    print(f"  groups overlap: {'YES' if overlap else 'no'}, middle value: {threshold}")

    precision, recall = [], []
    for question, wanted in IN_SCOPE.items():
        found = {
            story for story, score in rank_stories(question, name, path)[:TOP_STORIES]
            if score >= threshold
        }
        precision.append(len(found & wanted) / len(found) if found else 0.0)
        recall.append(len(found & wanted) / len(wanted))
        print(f"  P={precision[-1]:.2f} R={recall[-1]:.2f}  found {sorted(found)}  {question}")
    print(f"  AVERAGE precision {sum(precision) / len(precision):.3f}, "
          f"recall {sum(recall) / len(recall):.3f} (at threshold {threshold})")


def main() -> None:
    """Load the fictional stories into a temporary folder and evaluate both collections."""
    stories = json.loads(STORIES_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder)
        sync_index(stories, path)
        for name in CHUNKERS:
            evaluate(name, path)
        get_client.cache_clear()


if __name__ == "__main__":
    main()
