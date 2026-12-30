"""The web search tool (Tavily) and the numbered list of sources."""

import time

import httpx
from crewai.tools import tool

import config
from guardrails.input_checks import is_safe, wrap_source
from news.clean import get_publisher
from schemas import Source
from storage.database import count_usage_today, record_usage

TAVILY_URL = "https://api.tavily.com/search"
MAX_RETRIES = 2
MAX_WAIT_SECONDS = 30
MAX_SOURCE_CHARS = 800  # keeps prompts small


class SearchError(RuntimeError):
    """Raised when a web search cannot be done. The message is safe to show."""


def tavily_search(query: str, purpose: str = "digest") -> list[dict]:
    """Run one basic search. Retries only connection problems, 429 and 5xx."""
    problem = ""
    wait = 2
    for attempt in range(MAX_RETRIES + 1):
        if attempt:
            time.sleep(wait)
            wait *= 2
        if count_usage_today("tavily") >= config.SEARCHES_PER_DAY:
            raise SearchError("Today's free search limit is used up.")
        record_usage("tavily", purpose)
        try:
            response = httpx.post(
                TAVILY_URL,
                headers={"Authorization": f"Bearer {config.TAVILY_API_KEY}"},
                json={
                    "query": query,
                    "topic": "news",
                    "search_depth": "basic",
                    "max_results": 4,
                    "time_range": "week",
                },
                timeout=30,
            )
        except httpx.TransportError as error:
            problem = f"Could not reach Tavily ({type(error).__name__})."
            continue
        if response.status_code == 429 or response.status_code >= 500:
            problem = f"Tavily returned HTTP {response.status_code}."
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = min(int(retry_after), MAX_WAIT_SECONDS)
            continue
        if response.status_code == 401:
            raise SearchError("Tavily rejected the API key (HTTP 401). Check TAVILY_API_KEY.")
        if response.status_code == 432:
            raise SearchError("The Tavily plan limit is reached (HTTP 432).")
        if response.status_code != 200:
            raise SearchError(f"Tavily returned HTTP {response.status_code}.")
        return response.json().get("results", [])
    raise SearchError(problem)


class SourceRegistry:
    """Gives every source an id (S1, S2, ...) and remembers which story it belongs to."""

    def __init__(self) -> None:
        self.sources: dict[str, Source] = {}
        self.by_story: dict[int, list[str]] = {}
        self.searched: set[int] = set()

    def add(
        self, story_number: int, title: str, url: str, text: str, own_text: bool = False
    ) -> Source | None:
        """Add a source, unless its link is unsafe or its text holds instructions."""
        if get_publisher(url) is None or not is_safe(f"{title}\n{text}", url):
            return None
        source = Source(
            source_id=f"S{len(self.sources) + 1}",
            title=title,
            url=url,
            text=text if own_text else text[:MAX_SOURCE_CHARS],
            own_text=own_text,
        )
        self.sources[source.source_id] = source
        self.by_story.setdefault(story_number, []).append(source.source_id)
        return source

    def for_story(self, story_number: int) -> dict[str, Source]:
        """Return the sources of one story."""
        return {key: self.sources[key] for key in self.by_story.get(story_number, [])}

    def as_text(self, sources: list[Source]) -> str:
        """Show sources to an agent, each inside source tags."""
        return "\n".join(wrap_source(s.source_id, f"{s.title}\n{s.text}") for s in sources)

    def search_story(self, query: str, story_number: int, story_count: int) -> str:
        """Search once for one story and return the results as tagged sources."""
        if not 1 <= story_number <= story_count:
            return f"story_number must be between 1 and {story_count}."
        if story_number in self.searched:
            return "This story was already searched. Do not search it again."
        if len(self.searched) >= config.MAX_SEARCHES_PER_DIGEST:
            return "No searches are left for this digest."
        self.searched.add(story_number)
        try:
            results = tavily_search(query)
        except SearchError as error:
            return f"Search failed: {error}"
        found = []
        for result in results:
            text = str(result.get("content") or "")
            if result.get("published_date"):
                text += f" (published {result['published_date']})"
            source = self.add(
                story_number, str(result.get("title") or ""), str(result.get("url") or ""), text
            )
            if source:
                found.append(source)
        return self.as_text(found) or "No usable results."


def make_search_tool(registry: SourceRegistry, story_count: int):
    """Build the search_web tool for one digest run."""

    @tool("search_web")
    def search_web(query: str, story_number: int) -> str:
        """Search recent news on the web for one story, given its story_number."""
        return registry.search_story(query, story_number, story_count)

    return search_web
