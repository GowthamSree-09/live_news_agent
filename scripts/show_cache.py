"""Ask one real question twice, in two new sessions.  python -m scripts.show_cache

The first run uses a few free LLM calls. The second should use none.
"""

import json
import uuid

import config  # must come before CrewAI
from pipeline.chat import answer_question

QUESTION = "Tell me about story 1."


def main() -> None:
    """Print both answers and save them to transcripts/."""
    runs = []
    for number in (1, 2):
        result = answer_question(QUESTION, str(uuid.uuid4()))
        keep = ("question", "answer", "tool_used", "review_approved", "cached", "llm_calls")
        runs.append({key: result[key] for key in keep})
        print(f"Ask {number}: cached={result['cached']}, LLM calls={result['llm_calls']}")
        print(f"  {result['question']}\n  {result['answer']}")
    path = config.BASE_DIR / "transcripts" / "phase5_cache.json"
    path.write_text(json.dumps(runs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
