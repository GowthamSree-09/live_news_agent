"""Two ways to cut a saved story into small pieces for search."""

import re

from guardrails.grounding import TAG, split_sentences

CHUNK_SIZE = 250
CHUNK_OVERLAP = 50


def remove_tags(text: str) -> str:
    """Remove source tags such as [S1] before the text is embedded."""
    text = TAG.sub("", text)
    return re.sub(r"\s+([.!?,])", r"\1", " ".join(text.split()))


def story_text(title: str, brief: str) -> str:
    """The text that gets chunked: the headline, then the brief without tags."""
    return f"{title.rstrip('.')}. {remove_tags(brief)}"


def fixed_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Pieces of `size` characters. Each one repeats the last `overlap` characters."""
    step = size - overlap
    return [text[start : start + size] for start in range(0, max(len(text) - overlap, 1), step)]


def sentence_chunks(text: str) -> list[str]:
    """One piece per sentence."""
    return split_sentences(text)
