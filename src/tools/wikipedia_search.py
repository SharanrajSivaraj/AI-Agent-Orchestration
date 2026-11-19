"""Find one relevant English Wikipedia page and retrieve its summary."""

from __future__ import annotations

import re
from urllib.parse import quote, urlencode

from .json_api import ExternalToolError, get_json


class ResearchToolError(ExternalToolError):
    """A Wikipedia search or article summary could not be retrieved."""


def search_wikipedia(topic: str, *, timeout_seconds: float = 15.0) -> dict[str, object]:
    """Search Wikipedia and return the selected page's title, summary, and URL."""
    topic = topic.strip() if isinstance(topic, str) else ""
    if not topic:
        raise ResearchToolError("Provide a topic to research.")
    # Wikipedia's article index understands common tourism wording better
    # than the generic phrase "interesting places". Normalize that phrase to
    # a searchable synonym while retaining the original user query in output.
    search_topic = re.sub(
        r"\b(?:(?:interesting|best|popular|top) tourist places|interesting places|places of interest|places to visit|best places to visit) in\s+",
        "tourist attractions in ",
        topic,
        flags=re.IGNORECASE,
    )
    search_url = "https://en.wikipedia.org/w/rest.php/v1/search/page?" + urlencode(
        {"q": search_topic, "limit": 10}
    )
    search_result = get_json(search_url, timeout_seconds=timeout_seconds)
    pages = search_result.get("pages")
    if not isinstance(pages, list) or not pages or not isinstance(pages[0], dict):
        raise ResearchToolError(f"Wikipedia did not find an article for '{topic}'.")
    valid_pages = [page for page in pages if isinstance(page, dict) and isinstance(page.get("key"), str) and isinstance(page.get("title"), str)]
    if not valid_pages:
        raise ResearchToolError("Wikipedia returned no usable search results.")
    page = max(enumerate(valid_pages), key=lambda pair: (_page_relevance(search_topic, pair[1]), -pair[0]))[1]
    page_key = page.get("key")
    title = page.get("title")
    if not isinstance(page_key, str) or not isinstance(title, str):
        raise ResearchToolError("Wikipedia returned an invalid search result.")
    summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(page_key, safe='')}"
    summary = get_json(summary_url, timeout_seconds=timeout_seconds)
    extract = summary.get("extract")
    if not isinstance(extract, str) or not extract.strip():
        raise ResearchToolError(f"Wikipedia did not provide a summary for '{title}'.")
    content_urls = summary.get("content_urls")
    desktop = content_urls.get("desktop") if isinstance(content_urls, dict) else None
    article_url = desktop.get("page") if isinstance(desktop, dict) else None
    return {
        "query": topic,
        "search_query": search_topic,
        "title": title,
        "description": page.get("description"),
        "summary": extract,
        "url": article_url if isinstance(article_url, str) else summary_url,
    }


_SEARCH_STOPWORDS = {
    "the", "and", "for", "from", "with", "about", "best", "popular", "places",
    "tourist", "attractions", "visit", "in", "of", "to", "a", "an",
}


def _page_relevance(query: str, page: dict[str, object]) -> int:
    """Prefer results that mention the requested place in their title or summary."""
    title = str(page.get("title", "")).casefold()
    description = str(page.get("description", "")).casefold()
    searchable = f"{title} {description}"
    terms = {
        token.casefold()
        for token in re.findall(r"[\w]+", query)
        if len(token) > 2 and token.casefold() not in _SEARCH_STOPWORDS
    }
    score = sum(3 if term in title else 1 if term in description else 0 for term in terms)
    if any(term in query.casefold() for term in ("places", "attractions", "visit")):
        score += sum(word in searchable for word in ("beach", "tourism", "attraction", "temple", "park"))
    return score
