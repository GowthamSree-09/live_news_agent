"""ChromaDB search over saved briefs, with local embeddings (no API)."""

from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings

import config
from news.clean import embed_titles as embed_texts  # the same local MiniLM model
from storage.chunking import fixed_chunks, sentence_chunks, story_text

CHROMA_PATH = config.BASE_DIR / "data" / "chroma"
CHUNKERS = {"news_fixed": fixed_chunks, "news_sentence": sentence_chunks}


@lru_cache(maxsize=4)
def get_client(path: Path):
    """Open the ChromaDB folder once."""
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def get_collection(name: str, path: Path | None = None):
    """Open one collection that compares vectors by cosine distance."""
    return get_client(path or CHROMA_PATH).get_or_create_collection(
        name, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )


def sync_index(stories: list[dict], path: Path | None = None) -> None:
    """Make both collections match the saved stories: add new ones, delete expired ones."""
    for name, chunker in CHUNKERS.items():
        collection = get_collection(name, path)
        ids, texts, details = [], [], []
        for story in stories:
            for number, chunk in enumerate(chunker(story_text(story["title"], story["brief"]))):
                ids.append(f"{story['id']}-{number}")
                texts.append(chunk)
                details.append(
                    {
                        "story_id": story["id"],
                        "title": story["title"],
                        "url": story["url"],
                        "published_at": story["published_at"],
                    }
                )
        old_ids = list(set(collection.get(include=[])["ids"]) - set(ids))
        if old_ids:
            collection.delete(ids=old_ids)
        if ids:
            collection.upsert(
                ids=ids, documents=texts, metadatas=details, embeddings=embed_texts(texts)
            )


def rank_stories(question: str, name: str, path: Path | None = None) -> list[tuple[int, float]]:
    """Return (story_id, similarity) pairs, best first, one per story."""
    collection = get_collection(name, path)
    size = collection.count()
    if not size:
        return []
    found = collection.query(
        query_embeddings=embed_texts([question]),
        n_results=min(size, 20),
        include=["metadatas", "distances"],
    )
    best: dict[int, float] = {}
    for details, distance in zip(found["metadatas"][0], found["distances"][0]):
        best.setdefault(details["story_id"], 1 - distance)  # results come nearest first
    return list(best.items())
