"""The three tools of the Question Agent, for one question."""

import json
from datetime import datetime, timezone

from crewai.tools import tool

import config
from agents import tools as web
from agents.tools import SearchError, SourceRegistry
from schemas import SourceLink, ToolCall
from storage.chunking import remove_tags
from storage.database import latest_digest, saved_stories
from storage.vector_store import rank_stories

NO_SAVED_NEWS = "no saved news found"
MAX_STORIES = 3


class ChatTools:
    """Collects the sources and records every tool call for one question."""

    def __init__(self) -> None:
        self.registry = SourceRegistry()
        self.calls: list[ToolCall] = []
        self.links: dict[str, list[SourceLink]] = {}  # source id -> links to show
        self.web_searches = 0
        self.search_error = ""  # shown to the user if no answer is found

    def record(self, name: str, results: int) -> None:
        """Remember which tool ran, when, and how many results it gave."""
        self.calls.append(ToolCall(tool=name, time=datetime.now(timezone.utc), results=results))

    def add_story(self, story: dict) -> str:
        """Turn one saved story into a source and return it as tagged text."""
        published = story["published_at"][:10]
        text = (
            f"Story {story['rank']} of its digest, published {published} by {story['publisher']}. "
            f"{remove_tags(story['brief'])}"
        )
        source = self.registry.add(0, story["title"], story["url"], text, own_text=True)
        if source is None:
            return ""
        saved_links = json.loads(story["sources_json"]) or [story]
        self.links[source.source_id] = [
            SourceLink(id=source.source_id, title=link["title"], url=link["url"])
            for link in saved_links
        ]
        return self.registry.as_text([source])

    def search_saved_news(self, query: str) -> str:
        """Find saved briefs that are similar enough to the query."""
        stories = {story["id"]: story for story in saved_stories()}
        ranked = rank_stories(query, config.CHUNK_COLLECTION)
        good = [
            stories[story_id]
            for story_id, score in ranked
            if score >= config.SIMILARITY_THRESHOLD and story_id in stories
        ][:MAX_STORIES]
        texts = [text for text in map(self.add_story, good) if text]
        self.record("search_saved_news", len(texts))
        return "\n".join(texts) or NO_SAVED_NEWS

    def get_story_details(self, story_id: int) -> str:
        """Read one story of the latest digest by the number shown on the page."""
        _, stories = latest_digest()
        match = [story for story in stories if story["rank"] == story_id]
        text = self.add_story(match[0]) if match else ""
        self.record("get_story_details", 1 if text else 0)
        return text or f"There is no story {story_id} in the latest digest."

    def search_web(self, query: str) -> str:
        """Search the web, at most MAX_SEARCHES_PER_CHAT times."""
        if self.web_searches >= config.MAX_SEARCHES_PER_CHAT:
            return "No web searches are left for this question."
        self.web_searches += 1
        try:
            results = web.tavily_search(query, purpose="chat")
        except SearchError as error:
            self.record("search_web", 0)
            self.search_error = str(error)
            return f"Search failed: {error}"
        found = []
        for result in results:
            text = str(result.get("content") or "")
            if result.get("published_date"):
                text += f" (published {result['published_date']})"
            source = self.registry.add(
                0, str(result.get("title") or ""), str(result.get("url") or ""), text
            )
            if source:
                self.links[source.source_id] = [
                    SourceLink(id=source.source_id, title=source.title, url=source.url)
                ]
                found.append(source)
        self.record("search_web", len(found))
        return self.registry.as_text(found) or "No usable results."

    def build(self) -> list:
        """Wrap the three methods as CrewAI tools."""

        @tool("search_saved_news")
        def search_saved_news(query: str) -> str:
            """Search our saved news briefs. Try this first for news questions."""
            return self.search_saved_news(query)

        @tool("get_story_details")
        def get_story_details(story_id: int) -> str:
            """Read one story by the number shown on the page, for example 3 for story 3."""
            return self.get_story_details(story_id)

        @tool("search_web")
        def search_web(query: str) -> str:
            """Search the web. Only if saved news is not enough or newer facts are needed."""
            return self.search_web(query)

        return [search_saved_news, get_story_details, search_web]
