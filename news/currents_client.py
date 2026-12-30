"""All Currents API code lives here, so the news source is easy to replace."""

import time

import httpx

import config
from storage.database import record_usage

LATEST_NEWS_URL = "https://api.currentsapi.services/v1/latest-news"
PAGES = 3  # 3 pages x 20 = 60 headlines
PAGE_SIZE = 20  # the free-plan maximum
MAX_RETRIES = 2


class NewsError(RuntimeError):
    """Raised when headlines cannot be fetched. The message is safe to show."""


def request_page(page_number: int) -> httpx.Response:
    """Make one counted request to Currents."""
    record_usage("currents", "headlines")
    return httpx.get(
        LATEST_NEWS_URL,
        headers={"Authorization": f"Bearer {config.CURRENTS_API_KEY}"},
        params={"language": "en", "page_number": page_number, "page_size": PAGE_SIZE},
        timeout=30,
    )


def fetch_page(page_number: int) -> list[dict]:
    """Fetch one page. Retry only connection problems and server (5xx) errors."""
    problem = ""
    for attempt in range(MAX_RETRIES + 1):
        if attempt:
            time.sleep(2**attempt)  # wait 2 seconds, then 4
        try:
            response = request_page(page_number)
        except httpx.TransportError as error:  # includes timeouts
            problem = f"Could not reach Currents ({type(error).__name__})."
            continue
        if response.status_code >= 500:
            problem = f"Currents had a server error (HTTP {response.status_code})."
            continue
        return read_news(response)
    raise NewsError(problem)


def read_news(response: httpx.Response) -> list[dict]:
    """Turn a response into a list of headlines, or explain what went wrong."""
    if response.status_code == 401:
        raise NewsError("Currents rejected the API key (HTTP 401). Check CURRENTS_API_KEY.")
    if response.status_code == 429:
        raise NewsError("The Currents free limit is reached (HTTP 429). Try again later.")
    if response.status_code != 200:
        raise NewsError(f"Currents returned HTTP {response.status_code}.")
    try:
        news = response.json()["news"]
    except (ValueError, KeyError, TypeError):
        raise NewsError("Currents sent a reply in an unexpected format.") from None
    if not isinstance(news, list):
        raise NewsError("Currents sent a reply in an unexpected format.")
    return news


def fetch_headlines(pages: int = PAGES) -> list[dict]:
    """Fetch the latest English headlines. They stay in memory and are never saved."""
    if not config.CURRENTS_API_KEY:
        raise NewsError("CURRENTS_API_KEY is empty. Add it to the .env file.")
    headlines: list[dict] = []
    for page_number in range(1, pages + 1):
        page = fetch_page(page_number)
        if not page:
            break
        headlines.extend(page)
    return headlines
