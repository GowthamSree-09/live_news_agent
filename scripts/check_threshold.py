"""Measure title similarity to check the duplicate threshold. Uses the local model only.

Run from the project folder:  python -m scripts.check_threshold
The headlines below are made up.
"""

import config
from news.clean import cosine_similarity, embed_titles

SAME_STORY = [
    ("Central bank raises interest rates by a quarter point",
     "Interest rates hiked 0.25 points by central bank"),
    ("Orbital One rocket launches successfully from coastal pad",
     "Successful liftoff for Orbital One rocket at coastal launch site"),
    ("Heavy floods force thousands to leave homes in Riverdale",
     "Thousands evacuated as severe flooding hits Riverdale"),
    ("Nimbus Motors recalls 40,000 electric cars over battery fault",
     "Battery defect prompts Nimbus Motors to recall 40,000 EVs"),
    ("Falcons win the national cricket final by six wickets",
     "Falcons clinch national cricket title with six-wicket victory"),
]

DIFFERENT_STORY = [
    ("Central bank raises interest rates by a quarter point",
     "Central bank appoints new deputy governor"),
    ("Orbital One rocket launches successfully from coastal pad",
     "Orbital One announces plan to hire 500 engineers"),
    ("Heavy floods force thousands to leave homes in Riverdale",
     "Heatwave closes schools in Riverdale"),
    ("Nimbus Motors recalls 40,000 electric cars over battery fault",
     "Nimbus Motors reports record quarterly profit"),
    ("Falcons win the national cricket final by six wickets",
     "Falcons captain announces retirement from cricket"),
]


def measure(pairs: list[tuple[str, str]]) -> list[float]:
    """Return the similarity of each pair of titles."""
    scores = []
    for first, second in pairs:
        a, b = embed_titles([first, second])
        scores.append(cosine_similarity(a, b))
    return scores


def main() -> None:
    """Print every measured value and compare both groups with the threshold."""
    threshold = config.DUPLICATE_THRESHOLD
    for name, pairs in (("Same story", SAME_STORY), ("Different story", DIFFERENT_STORY)):
        scores = measure(pairs)
        print(f"\n{name} (threshold {threshold})")
        for (first, second), score in zip(pairs, scores):
            verdict = "merged" if score > threshold else "kept apart"
            print(f"  {score:.3f} {verdict:<10} {first} | {second}")
        print(f"  lowest {min(scores):.3f}, highest {max(scores):.3f}")


if __name__ == "__main__":
    main()
