"""Settings, limits and telemetry switches. Import this BEFORE importing CrewAI."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Turn telemetry off (must happen before CrewAI is imported).
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

# CrewAI prefers GOOGLE_API_KEY over GEMINI_API_KEY, so remove it for this app only.
os.environ.pop("GOOGLE_API_KEY", None)


def get_int(name: str, default: int) -> int:
    """Read a whole number from the environment, or use the default."""
    return int(os.getenv(name) or default)


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
CURRENTS_API_KEY = os.getenv("CURRENTS_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

LLM_MODEL = os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

APP_MODE = (os.getenv("APP_MODE") or "demo").strip().lower()  # "live" or "demo"
AUTO_REFRESH = (os.getenv("AUTO_REFRESH") or "false").lower() == "true"
REFRESH_HOURS = get_int("REFRESH_HOURS", 5)
RETENTION_DAYS = get_int("RETENTION_DAYS", 7)

LLM_CALLS_PER_MINUTE = get_int("LLM_CALLS_PER_MINUTE", 8)
LLM_CALLS_PER_DAY = get_int("LLM_CALLS_PER_DAY", 400)
SEARCHES_PER_DAY = get_int("SEARCHES_PER_DAY", 30)
MAX_SEARCHES_PER_DIGEST = get_int("MAX_SEARCHES_PER_DIGEST", 5)
MAX_SEARCHES_PER_CHAT = get_int("MAX_SEARCHES_PER_CHAT", 1)
MAX_QUESTION_CHARS = get_int("MAX_QUESTION_CHARS", 1000)

DB_PATH = BASE_DIR / "data" / "news.db"
LOG_PATH = BASE_DIR / "logs" / "app.jsonl"
DEMO_DIGEST_PATH = BASE_DIR / "demo_data" / "sample_digest.json"

# A digest is only started when at least this much free quota remains.
MIN_LLM_CALLS_FOR_DIGEST = 20

# A chat question is only started when at least this many free LLM calls remain.
MIN_LLM_CALLS_FOR_CHAT = 8
DEMO_CHAT_PATH = BASE_DIR / "demo_data" / "sample_chat.json"

# Search over saved briefs (measured with evaluation/retrieval_eval.py, 30 Dec 2026).
# fixed: precision 0.875, recall 0.875. sentence: precision 0.812, recall 0.875.
CHUNK_COLLECTION = "news_fixed"
# The groups overlap (lowest in-scope 0.296, highest out-of-scope 0.364); this is the middle.
SIMILARITY_THRESHOLD = 0.33

# News selection
PREFERRED_CATEGORIES = {"technology", "business", "science"}  # change to your topics
DUPLICATE_THRESHOLD = 0.70  # measured: same story >= 0.739, different story <= 0.583


def redact(text: str) -> str:
    """Hide any API key that appears inside a message before it is printed."""
    for key in (GEMINI_API_KEY, CURRENTS_API_KEY, TAVILY_API_KEY):
        if key:
            text = text.replace(key, "[hidden key]")
    return text
