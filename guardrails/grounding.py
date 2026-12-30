"""Plain-Python check that a brief is backed by its sources.

It cannot catch every wrong meaning. That is why a second agent team also reviews.
"""

import re

from schemas import Source

COPY_LIMIT = 12  # this many words in a row from a source counts as copying
TAG = re.compile(r"\[\s*(S\d+(?:\s*,\s*S\d+)*)\s*\]")
TAG_AFTER_STOP = re.compile(r"([.!?])\s*((?:\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]\s*)+)")
ABBREVIATION = re.compile(r"\b(?:[A-Z]\.){2,}|\b(?:Mr|Mrs|Ms|Dr|Prof|Inc|Co|Ltd|St|No|vs)\.")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping each source tag with its sentence."""
    text = TAG_AFTER_STOP.sub(lambda m: f" {m[2].strip()}{m[1]} ", text)
    text = ABBREVIATION.sub(lambda m: m[0].replace(".", "\0"), text)
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.replace("\0", ".").strip() for part in parts if part.strip()]


def get_tags(sentence: str) -> list[str]:
    """Return the source ids cited in a sentence."""
    return [tag.strip() for group in TAG.findall(sentence) for tag in group.split(",")]


def get_numbers(text: str) -> set[str]:
    """Return the numbers in a text, written without thousands commas."""
    return {number.replace(",", "") for number in NUMBER.findall(text)}


def get_word_runs(text: str) -> set[tuple[str, ...]]:
    """Return every run of COPY_LIMIT words in a text."""
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + COPY_LIMIT]) for i in range(len(words) - COPY_LIMIT + 1)}


def find_problem(sentence: str, sources: dict[str, Source]) -> str | None:
    """Return why a sentence is not supported, or None if it passes."""
    tags = get_tags(sentence)
    if not tags:
        return "no source tag"
    if any(tag not in sources for tag in tags):
        return "unknown source tag"
    cited = " ".join(f"{sources[tag].title} {sources[tag].text}" for tag in tags)
    plain = TAG.sub("", sentence)
    if not get_numbers(plain) <= get_numbers(cited):
        return "number not found in its sources"
    runs = get_word_runs(plain)
    if any(runs & get_word_runs(s.text) for s in sources.values() if not s.own_text):
        return "copied from a source"
    return None


def check_brief(text: str, sources: dict[str, Source]) -> tuple[str, list[str]]:
    """Remove unsupported sentences. Returns the remaining text and the reasons."""
    kept: list[str] = []
    problems: list[str] = []
    for sentence in split_sentences(text):
        problem = find_problem(sentence, sources)
        if problem:
            problems.append(problem)
        else:
            kept.append(sentence)
    return " ".join(kept), problems
