"""Web search fallback using Tavily (primary) or DuckDuckGo (alternative).

Design rules:
- Only accepts a plain string query. Never sends document text.
- Results are tagged source_type="web" with title and URL.
- All exceptions and timeouts are caught; failures return an empty list.
- Timeout is enforced per-request.
- Provider selected via settings.web_search_provider ("tavily" | "duckduckgo").
"""

from __future__ import annotations

import concurrent.futures
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TypeVar

from langchain_core.documents import Document
from pydantic import BaseModel

from citewise.config import Settings, get_settings

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


# ── Result schema ──────────────────────────────────────────────────


class WebSearchResult(BaseModel):
    """A single web search result."""

    title: str = ""
    url: str = ""
    content: str = ""
    source_type: str = "web"


# ── Abstract base ─────────────────────────────────────────────────


class BaseWebSearchClient(ABC):
    """Base class for web search providers."""

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[WebSearchResult]:
        """Search the web and return up to k results.

        Parameters
        ----------
        query:
            Plain-text search query. Must NOT contain document text.
        k:
            Maximum number of results to return.

        Returns
        -------
        list[WebSearchResult]
            Results; empty list on failure.
        """


def _run_with_timeout(fn: Callable[[], _T], timeout_s: float) -> _T:
    """Execute a zero-arg callable with a hard wall-clock timeout."""
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_s)
    finally:
        # Don't block waiting on stuck HTTP calls if timeout fired
        executor.shutdown(wait=False, cancel_futures=True)


# ── Tavily ────────────────────────────────────────────────────────


class TavilySearchClient(BaseWebSearchClient):
    """Web search via the Tavily API."""

    def __init__(self, api_key: str, timeout: int = 10) -> None:
        self._api_key = api_key
        self._timeout = max(1, int(timeout))

    def search(self, query: str, k: int = 5) -> list[WebSearchResult]:
        clean_query = query.strip()
        if not clean_query:
            return []
        if not self._api_key:
            logger.warning("Tavily API key not configured; skipping web search.")
            return []

        try:
            from tavily import TavilyClient  # type: ignore[import-untyped]

            client = TavilyClient(api_key=self._api_key)
            raw = _run_with_timeout(
                lambda: client.search(
                    query=clean_query,
                    max_results=k,
                    timeout=float(self._timeout),
                ),
                timeout_s=float(self._timeout),
            )
            items = raw.get("results", []) if isinstance(raw, dict) else []
            if not isinstance(items, list):
                return []

            results: list[WebSearchResult] = []
            for item in items[:k]:
                if not isinstance(item, dict):
                    continue
                results.append(
                    WebSearchResult(
                        title=str(item.get("title", "")),
                        url=str(item.get("url", "")),
                        content=str(item.get("content", "")),
                        source_type="web",
                    )
                )
            return results
        except concurrent.futures.TimeoutError:
            logger.warning(
                "Tavily search timed out after %ds for query %r",
                self._timeout,
                clean_query,
            )
            return []
        except Exception as exc:
            logger.warning("Tavily search failed for query %r: %s", clean_query, exc)
            return []


# ── DuckDuckGo ───────────────────────────────────────────────────


class DuckDuckGoSearchClient(BaseWebSearchClient):
    """Web search via DuckDuckGo (no API key required)."""

    def __init__(self, timeout: int = 10) -> None:
        self._timeout = max(1, int(timeout))

    def search(self, query: str, k: int = 5) -> list[WebSearchResult]:
        clean_query = query.strip()
        if not clean_query:
            return []

        try:
            from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

            wrapper = DuckDuckGoSearchAPIWrapper(max_results=k)
            raw_items = _run_with_timeout(
                lambda: wrapper.results(clean_query, max_results=k),
                timeout_s=float(self._timeout),
            )
            if not isinstance(raw_items, list):
                return []

            results: list[WebSearchResult] = []
            for item in raw_items[:k]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title", ""))
                url = str(item.get("link") or item.get("url") or "")
                content = str(item.get("snippet") or item.get("body") or "")
                if not (title or url or content):
                    continue
                results.append(
                    WebSearchResult(
                        title=title,
                        url=url,
                        content=content,
                        source_type="web",
                    )
                )
            return results
        except concurrent.futures.TimeoutError:
            logger.warning(
                "DuckDuckGo search timed out after %ds for query %r",
                self._timeout,
                clean_query,
            )
            return []
        except Exception as exc:
            logger.warning("DuckDuckGo search failed for query %r: %s", clean_query, exc)
            return []


# ── Factory ───────────────────────────────────────────────────────


def get_web_client(settings: Settings | None = None) -> BaseWebSearchClient:
    """Return the configured web search client."""
    s = settings or get_settings()
    provider = s.web_search_provider.lower()
    if provider == "tavily":
        return TavilySearchClient(api_key=s.tavily_api_key, timeout=s.web_search_timeout)
    if provider == "duckduckgo":
        return DuckDuckGoSearchClient(timeout=s.web_search_timeout)
    logger.warning("Unknown web_search_provider=%r; falling back to Tavily", provider)
    return TavilySearchClient(api_key=s.tavily_api_key, timeout=s.web_search_timeout)


# ── Helpers ──────────────────────────────────────────────────────


def web_results_to_documents(results: list[WebSearchResult]) -> list[Document]:
    """Convert WebSearchResult objects to LangChain Document objects."""
    docs: list[Document] = []
    for r in results:
        docs.append(
            Document(
                page_content=r.content,
                metadata={
                    "source_type": "web",
                    "title": r.title,
                    "url": r.url,
                    "file_name": r.title or r.url or "web",
                },
            )
        )
    return docs
