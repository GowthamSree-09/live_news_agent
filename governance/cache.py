"""Answers to repeated questions, kept in memory and tied to one digest."""

import copy

_answers: dict[tuple[str, int], dict] = {}


def normalise(question: str) -> str:
    """Ignore capitals, extra spaces and the final punctuation."""
    return " ".join(question.lower().split()).rstrip("?!. ")


def get(question: str, run_id: int) -> dict | None:
    """Return a copy of the saved answer, or None."""
    return copy.deepcopy(_answers.get((normalise(question), run_id)))


def put(question: str, run_id: int, answer: dict) -> None:
    """Save one answer."""
    _answers[(normalise(question), run_id)] = copy.deepcopy(answer)


def clear() -> None:
    """Forget every answer, for example after a new digest."""
    _answers.clear()
