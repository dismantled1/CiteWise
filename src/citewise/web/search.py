"""Web search fallback using Tavily (primary) or DuckDuckGo (alternative).

Design rules:
- Only accepts a plain string query. Never sends document text.
- Results are tagged source_type="web" with title and safe HTTP(S) URL.
- Bounded shared executor + semaphore prevent thread leaks on timeouts.
- Transient failures retry with bounded exponential backoff.
- Raw queries are never logged; only non-reversible fingerprints are emitted.
"""

from __future__ import annotations

import concurrent.futures
import functools
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import urlparse

from langchain_core.documents import Document
from pydantic import BaseModel

from citewise.config import Settings, get_settings
from citewise.logging_setup import query_fingerprint

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

_WEB_MAX_WORKERS = 4
_WEB_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=_WEB_MAX_WORKERS,
    thread_name_prefix="citewise_web",
)
_WEB_SEMAPHORE = threading.BoundedSemaphore(_WEB_MAX_WORKERS)


# ── Result schema ──────────────────────────────────────────────────


class WebSearchResult(BaseModel):
    """A single web search result."""

    title: str = ""
    url: str = ""
    content: str = ""
    source_type: str = "web"


# ── Helpers ──────────────────────────────────────────────────────


def _safe_web_url(raw_url: str) -> str:
    """Allow only well-formed ``http://`` or ``https://`` URLs."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        return cleaned
    return ""


def _run_with_timeout(fn: Callable[[], _T], timeout_s: float) -> _T:
    """Execute *fn* on the bounded shared executor with a wall-clock timeout."""
    if not _WEB_SEMAPHORE.acquire(timeout=min(1.0, timeout_s)):
        raise concurrent.futures.TimeoutError("Web search worker pool exhausted")
    future = _WEB_EXECUTOR.submit(fn)
    try:
        return future.result(timeout=timeout_s)
    finally:
        # Release semaphore only after the underlying worker actually finishes
        future.add_done_callback(lambda _f: _WEB_SEMAPHORE.release())


# ── Abstract base ─────────────────────────────────────────────────


class BaseWebSearchClient(ABC):
    """Base class for web search providers."""

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[WebSearchResult]:
        """Search the web and return up to k results (empty list on failure)."""


# ── Tavily ────────────────────────────────────────────────────────


class TavilySearchClient(BaseWebSearchClient):
    """Web search via the Tavily API with bounded retries and timeout."""

    def __init__(self, api_key: str, timeout: int = 10, max_retries: int = 2) -> None:
        self._api_key = api_key
        self._timeout = max(1, int(timeout))
        self._max_retries = max(0, int(max_retries))

    def search(self, query: str, k: int = 5) -> list[WebSearchResult]:
        clean_query = query.strip()
        if not clean_query:
            return []
        if not self._api_key:
            logger.warning("Tavily API key not configured; skipping web search.")
            return []

        fp = query_fingerprint(clean_query)
        for attempt in range(self._max_retries + 1):
            try:
                from tavily import TavilyClient  # type: ignore[import-untyped]

                client = TavilyClient(api_key=self._api_key)
                raw = _run_with_timeout(
                    functools.partial(
                        client.search,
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
                            url=_safe_web_url(str(item.get("url", ""))),
                            content=str(item.get("content", "")),
                            source_type="web",
                        )
                    )
                return results
            except concurrent.futures.TimeoutError:
                if attempt < self._max_retries:
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                logger.warning("Tavily search timed out after %ds (%s)", self._timeout, fp)
                return []
            except Exception as exc:
                if attempt < self._max_retries:
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                logger.warning("Tavily search failed (%s, %s)", fp, type(exc).__name__)
                return []
        return []


# ── DuckDuckGo ───────────────────────────────────────────────────


class DuckDuckGoSearchClient(BaseWebSearchClient):
    """Web search via DuckDuckGo (no API key required) with bounded retries."""

    def __init__(self, timeout: int = 10, max_retries: int = 2) -> None:
        self._timeout = max(1, int(timeout))
        self._max_retries = max(0, int(max_retries))

    def search(self, query: str, k: int = 5) -> list[WebSearchResult]:
        clean_query = query.strip()
        if not clean_query:
            return []

        fp = query_fingerprint(clean_query)
        for attempt in range(self._max_retries + 1):
            try:
                from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

                wrapper = DuckDuckGoSearchAPIWrapper(max_results=k)
                call_ddg: Callable[[], Any] = functools.partial(
                    wrapper.results,
                    clean_query,
                    max_results=k,
                )
                raw_items = _run_with_timeout(
                    call_ddg,
                    timeout_s=float(self._timeout),
                )
                if not isinstance(raw_items, list):
                    return []

                results: list[WebSearchResult] = []
                for item in raw_items[:k]:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title", ""))
                    url = _safe_web_url(str(item.get("link") or item.get("url") or ""))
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
                if attempt < self._max_retries:
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                logger.warning("DuckDuckGo search timed out after %ds (%s)", self._timeout, fp)
                return []
            except Exception as exc:
                if attempt < self._max_retries:
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                logger.warning("DuckDuckGo search failed (%s, %s)", fp, type(exc).__name__)
                return []
        return []


# ── Factory ───────────────────────────────────────────────────────


def get_web_client(settings: Settings | None = None) -> BaseWebSearchClient:
    """Return the configured web search client."""
    s = settings or get_settings()
    provider = s.web_search_provider.lower()
    if provider == "tavily":
        return TavilySearchClient(
            api_key=s.tavily_api_key,
            timeout=s.web_search_timeout,
            max_retries=s.web_search_max_retries,
        )
    if provider == "duckduckgo":
        return DuckDuckGoSearchClient(
            timeout=s.web_search_timeout,
            max_retries=s.web_search_max_retries,
        )
    logger.warning("Unknown web_search_provider=%r; falling back to Tavily", provider)
    return TavilySearchClient(
        api_key=s.tavily_api_key,
        timeout=s.web_search_timeout,
        max_retries=s.web_search_max_retries,
    )


def web_results_to_documents(results: list[WebSearchResult]) -> list[Document]:
    """Convert WebSearchResult objects to LangChain Document objects with safe URLs."""
    docs: list[Document] = []
    for r in results:
        safe_url = _safe_web_url(r.url)
        docs.append(
            Document(
                page_content=r.content,
                metadata={
                    "source_type": "web",
                    "title": r.title,
                    "url": safe_url,
                    "file_name": r.title or safe_url or "web",
                },
            )
        )
    return docs
