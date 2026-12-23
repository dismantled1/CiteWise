"""Cross-encoder reranker for candidate documents.

Supports:
- Local ``sentence_transformers.CrossEncoder`` (default: ``cross-encoder/ms-marco-MiniLM-L-6-v2``)
- Hosted reranking APIs (Cohere, Jina, or custom JSON HTTP endpoint)

Exposes ``top_score`` via ``RerankResult`` so downstream nodes can enforce
``RERANK_MIN_SCORE`` and applies MMR-style diversity filtering to avoid
near-duplicate chunks when narrowing ``TOP_K_CANDIDATES`` down to ``TOP_K_FINAL``.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any
from urllib.parse import urlparse

import httpx
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

from citewise.config import Settings, get_settings
from citewise.retrieval.hybrid import mmr_filter

logger = logging.getLogger(__name__)

_MODEL_CACHE: OrderedDict[str, Any] = OrderedDict()
_MODEL_CACHE_LOCK = threading.Lock()
_MAX_MODEL_CACHE = 4

_DEFAULT_API_URLS = {
    "cohere": "https://api.cohere.com/v2/rerank",
    "jina": "https://api.jina.ai/v1/rerank",
}
_DEFAULT_API_MODELS = {
    "cohere": "rerank-v3.5",
    "jina": "jina-reranker-v2-base-multilingual",
}


class RerankedChunk(BaseModel):
    """A document chunk paired with its cross-encoder relevance score."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    document: Document
    score: float


class RerankResult(BaseModel):
    """Result returned by a reranker, exposing ``top_score``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunks: list[RerankedChunk] = Field(default_factory=list)
    top_score: float | None = Field(
        default=None,
        description="Highest cross-encoder score among candidates",
    )

    @property
    def documents(self) -> list[Document]:
        """Return reranked Documents in descending score order."""
        return [c.document for c in self.chunks]

    @property
    def docs_and_scores(self) -> list[tuple[Document, float]]:
        """Return ``(Document, score)`` tuples in descending score order."""
        return [(c.document, c.score) for c in self.chunks]


class BaseReranker(ABC):
    """Abstract base class for cross-encoder rerankers."""

    @abstractmethod
    def score_pairs(self, query: str, documents: list[Document]) -> list[float]:
        """Compute relevance scores for each ``(query, doc)`` pair."""

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 5,
        *,
        apply_mmr: bool = True,
        mmr_lambda: float = 0.7,
        mmr_similarity_threshold: float = 0.85,
    ) -> RerankResult:
        """Score, sort, apply optional MMR diversity filtering, and truncate to *top_k*."""
        if not documents or top_k <= 0:
            return RerankResult(chunks=[], top_score=None)

        scores = self.score_pairs(query, documents)
        if len(scores) != len(documents):
            raise ValueError(
                f"score_pairs returned {len(scores)} scores for {len(documents)} documents"
            )

        scored = sorted(
            zip(documents, [float(s) for s in scores], strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
        top_score = scored[0][1]

        if apply_mmr:
            selected = mmr_filter(
                scored,
                k=top_k,
                lambda_mult=mmr_lambda,
                similarity_threshold=mmr_similarity_threshold,
            )
        else:
            selected = scored[:top_k]

        return RerankResult(
            chunks=[RerankedChunk(document=doc, score=score) for doc, score in selected],
            top_score=top_score,
        )


def _get_cached_cross_encoder(model_name: str) -> Any:
    """Load and LRU-cache a local ``sentence_transformers.CrossEncoder`` instance."""
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(model_name)
        if cached is not None:
            _MODEL_CACHE.move_to_end(model_name)
            return cached
        from sentence_transformers import CrossEncoder

        logger.info("Loading local CrossEncoder model: %s", model_name)
        model = CrossEncoder(model_name)
        _MODEL_CACHE[model_name] = model
        while len(_MODEL_CACHE) > _MAX_MODEL_CACHE:
            _MODEL_CACHE.popitem(last=False)
        return model


class LocalCrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker backed by local ``sentence-transformers``."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model: Any = None,
    ) -> None:
        self._model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = _get_cached_cross_encoder(self._model_name)
        return self._model

    def score_pairs(self, query: str, documents: list[Document]) -> list[float]:
        """Score ``(query, doc.page_content)`` pairs using the local cross-encoder."""
        if not documents:
            return []

        model = self._get_model()
        pairs = [(query, doc.page_content) for doc in documents]
        raw_scores = model.predict(pairs)
        return [float(s) for s in raw_scores]


_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip in _NAT64_PREFIX:
            # RFC 6052 NAT64 wraps an IPv4 address in the low 32 bits; validate that target IPv4.
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_api_url(url: str) -> str:
    """Validate hosted reranker endpoint URL (including DNS resolution) against SSRF."""
    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"Hosted reranker URL must use https:// with a valid host (got {url!r}).")
    if parsed.username or parsed.password:
        raise ValueError("Hosted reranker URL must not contain embedded credentials.")

    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith(".local"):
        raise ValueError(f"Hosted reranker URL must not target localhost (got {url!r}).")

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None:
        if _is_disallowed_ip(ip):
            raise ValueError(f"Hosted reranker URL must not target private/internal IP {host!r}.")
        return url.strip()

    # Check DNS-resolved addresses when resolvable to catch nip.io / internal-DNS SSRF
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        infos = []
    for info in infos:
        addr_str = str(info[4][0]).split("%", 1)[0]
        try:
            resolved = ipaddress.ip_address(addr_str)
        except ValueError:
            continue
        if _is_disallowed_ip(resolved):
            raise ValueError(
                f"Hosted reranker URL host {host!r} resolves to private/internal IP {addr_str!r}."
            )
    return url.strip()


class HostedAPIReranker(BaseReranker):
    """Cross-encoder reranker calling a hosted HTTP API (Cohere, Jina, or custom)."""

    def __init__(
        self,
        provider: str = "cohere",
        model_name: str = "",
        api_key: str = "",
        api_url: str = "",
        timeout: int = 15,
        max_retries: int = 2,
    ) -> None:
        self._provider = provider.lower()
        raw_url = api_url or _DEFAULT_API_URLS.get(self._provider, "")
        self._api_url = _validate_api_url(raw_url) if raw_url else ""
        default_model = _DEFAULT_API_MODELS.get(self._provider, "")
        if model_name and not model_name.startswith("cross-encoder/"):
            self._model_name = model_name
        else:
            self._model_name = default_model or model_name
        self._api_key = api_key
        self._timeout = max(1, int(timeout))
        self._max_retries = max(0, int(max_retries))

    def score_pairs(self, query: str, documents: list[Document]) -> list[float]:
        """Call hosted rerank endpoint and return scores in input document order."""
        if not documents:
            return []
        if not self._api_url:
            logger.warning("Hosted reranker URL not configured for provider=%r", self._provider)
            return [0.0] * len(documents)
        if not self._api_key:
            logger.warning("Hosted reranker API key not configured for provider=%r", self._provider)
            return [0.0] * len(documents)

        payload: dict[str, Any] = {
            "query": query,
            "documents": [doc.page_content for doc in documents],
            "top_n": len(documents),
        }
        if self._model_name:
            payload["model"] = self._model_name

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        for attempt in range(self._max_retries + 1):
            try:
                with httpx.Client(timeout=float(self._timeout), follow_redirects=False) as client:
                    response = client.post(self._api_url, json=payload, headers=headers)
                    if (
                        response.status_code in (429, 500, 502, 503, 504)
                        and attempt < self._max_retries
                    ):
                        time.sleep(min(2.0, 0.25 * (2**attempt)))
                        continue
                    response.raise_for_status()
                    data = response.json()

                scores = [0.0] * len(documents)
                items = data.get("results", []) if isinstance(data, dict) else []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index")
                    rel = item.get("relevance_score")
                    if isinstance(idx, int) and 0 <= idx < len(documents) and rel is not None:
                        scores[idx] = float(rel)
                return scores
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "Hosted reranker HTTP error (%s, status=%s)",
                    self._provider,
                    exc.response.status_code,
                )
                return [0.0] * len(documents)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < self._max_retries:
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                logger.warning(
                    "Hosted reranker transport failed (%s): %s",
                    self._provider,
                    type(exc).__name__,
                )
                return [0.0] * len(documents)
            except Exception as exc:
                logger.warning("Hosted reranker request failed (%s): %s", self._provider, exc)
                return [0.0] * len(documents)
        return [0.0] * len(documents)


def get_reranker(settings: Settings | None = None) -> BaseReranker:
    """Return the configured cross-encoder reranker instance."""
    s = settings or get_settings()
    provider = s.reranker_provider.lower()
    if provider == "local":
        return LocalCrossEncoderReranker(model_name=s.reranker_model_name)
    if provider in ("cohere", "jina", "api"):
        return HostedAPIReranker(
            provider=provider,
            model_name=s.reranker_model_name,
            api_key=s.reranker_api_key,
            api_url=s.reranker_api_url,
            timeout=s.reranker_timeout,
            max_retries=s.reranker_max_retries,
        )
    raise ValueError(
        f"Unknown reranker_provider={provider!r}. Choose from: local, cohere, jina, api."
    )
