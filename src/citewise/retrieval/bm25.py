"""BM25 keyword search over chunked documents.

Maintains a tokenised corpus alongside the original LangChain Documents
and rebuilds the ``BM25Okapi`` model on every mutation so the index is
always consistent.  The full state is persisted to disk via *pickle*.
"""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from citewise.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Simple tokeniser: lowercase, split on non-alphanumeric chars.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lower-case word tokenisation."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25 index with disk persistence.

    Parameters
    ----------
    persist_path:
        Path to the pickle file for persistence.  Falls back to
        ``settings.bm25_index_path``.
    settings:
        Optional ``Settings``; uses ``get_settings()`` when omitted.
    """

    def __init__(
        self,
        persist_path: str | Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        s = settings or get_settings()
        self._persist_path = Path(persist_path) if persist_path else s.bm25_index_path
        self._documents: list[Document] = []
        self._corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

        if self._persist_path.exists():
            self._load()

    # ── Internal helpers ──────────────────────────────────────────

    def _rebuild(self) -> None:
        """(Re)build the BM25Okapi model from the current corpus."""
        if self._corpus:
            self._bm25 = BM25Okapi(self._corpus)
        else:
            self._bm25 = None

    def _save(self) -> None:
        """Persist documents + corpus to disk."""
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "documents": [
                (d.page_content, d.metadata) for d in self._documents
            ],
            "corpus": self._corpus,
        }
        with open(self._persist_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.debug("BM25 index saved to %s (%d docs)", self._persist_path, len(self._documents))

    def _load(self) -> None:
        """Restore documents + corpus from disk and rebuild BM25."""
        with open(self._persist_path, "rb") as f:
            data = pickle.load(f)
        self._documents = [
            Document(page_content=pc, metadata=meta)
            for pc, meta in data["documents"]
        ]
        self._corpus = data["corpus"]
        self._rebuild()
        logger.info("BM25 index loaded from %s (%d docs)", self._persist_path, len(self._documents))

    # ── Write operations ──────────────────────────────────────────

    def add_documents(self, documents: list[Document]) -> None:
        """Append *documents* to the index and rebuild BM25."""
        if not documents:
            return
        for doc in documents:
            self._documents.append(doc)
            self._corpus.append(_tokenize(doc.page_content))
        self._rebuild()
        self._save()
        logger.info(
            "Added %d docs to BM25 index (total: %d)",
            len(documents),
            len(self._documents),
        )

    def remove_by_doc_id(self, doc_id: str) -> int:
        """Remove all chunks matching *doc_id*.  Returns count removed."""
        indices = [
            i
            for i, d in enumerate(self._documents)
            if d.metadata.get("doc_id") == doc_id
        ]
        for i in reversed(indices):
            self._documents.pop(i)
            self._corpus.pop(i)
        if indices:
            self._rebuild()
            self._save()
            logger.info("Removed %d chunks for doc_id=%s from BM25 index", len(indices), doc_id)
        return len(indices)

    # ── Read operations ───────────────────────────────────────────

    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[tuple[Document, float]]:
        """Return up to *k* best-matching documents with BM25 scores.

        Only results with score > 0 are returned, sorted descending.
        """
        if not self._bm25 or not self._documents:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores: np.ndarray = self._bm25.get_scores(tokens)
        # Indices sorted by descending score
        top_indices = np.argsort(scores)[::-1][:k]

        results: list[tuple[Document, float]] = []
        for idx in top_indices:
            # With very few documents BM25 IDF can go negative even on
            # matching terms, so only skip truly-zero (no overlap) scores.
            if scores[idx] != 0.0:
                results.append((self._documents[idx], float(scores[idx])))

        return results

    def count(self) -> int:
        """Number of documents in the index."""
        return len(self._documents)
