"""BM25 keyword search over chunked documents.

Maintains a tokenised corpus alongside the original LangChain Documents
and rebuilds the ``BM25Okapi`` model on every mutation so the index is
always consistent.  The full state is persisted atomically as safe JSON
(never ``pickle``) to prevent arbitrary code execution on deserialization.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import tempfile
import threading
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
        self._lock = threading.RLock()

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
        """Atomically persist documents + corpus as safe JSON via temp file + replace."""
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 2,
            "documents": [[d.page_content, d.metadata] for d in self._documents],
            "corpus": self._corpus,
        }
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self._persist_path.parent),
                prefix=f".{self._persist_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(data, tmp_file, ensure_ascii=False)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, self._persist_path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
        logger.debug("BM25 index saved to %s (%d docs)", self._persist_path, len(self._documents))

    def _load(self) -> None:
        """Restore documents + corpus from safe JSON and rebuild BM25.

        Refuses legacy binary pickle files rather than executing unsafe deserialization.
        """
        try:
            raw_text = self._persist_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Refusing or skipping non-JSON/corrupt BM25 index %s (%s); starting empty.",
                self._persist_path,
                type(exc).__name__,
            )
            self._documents = []
            self._corpus = []
            self._bm25 = None
            return
        if not isinstance(data, dict):
            return
        raw_docs = data.get("documents") or []
        self._documents = [
            Document(page_content=str(pc), metadata=dict(meta) if isinstance(meta, dict) else {})
            for pc, meta in raw_docs
        ]
        self._corpus = [[str(tok) for tok in tokens] for tokens in (data.get("corpus") or [])]
        self._rebuild()
        logger.info("BM25 index loaded from %s (%d docs)", self._persist_path, len(self._documents))

    # ── Write operations ──────────────────────────────────────────

    def add_documents(self, documents: list[Document]) -> None:
        """Append *documents* to the index and rebuild BM25."""
        if not documents:
            return
        with self._lock:
            old_docs = list(self._documents)
            old_corpus = list(self._corpus)
            old_bm25 = self._bm25
            for doc in documents:
                self._documents.append(doc)
                self._corpus.append(_tokenize(doc.page_content))
            try:
                self._rebuild()
                self._save()
            except Exception:
                self._documents = old_docs
                self._corpus = old_corpus
                self._bm25 = old_bm25
                raise
            logger.info(
                "Added %d docs to BM25 index (total: %d)",
                len(documents),
                len(self._documents),
            )

    def replace_doc(self, doc_id: str, new_docs: list[Document]) -> None:
        """Atomically replace all chunks for *doc_id* with *new_docs*.

        Restores the prior in-memory index if persisting to disk fails.
        """
        with self._lock:
            old_docs = list(self._documents)
            old_corpus = list(self._corpus)
            old_bm25 = self._bm25

            kept_docs: list[Document] = []
            kept_corpus: list[list[str]] = []
            for doc, tokens in zip(self._documents, self._corpus, strict=True):
                if doc.metadata.get("doc_id") != doc_id:
                    kept_docs.append(doc)
                    kept_corpus.append(tokens)

            for doc in new_docs:
                kept_docs.append(doc)
                kept_corpus.append(_tokenize(doc.page_content))

            if kept_docs == old_docs and kept_corpus == old_corpus:
                return

            self._documents = kept_docs
            self._corpus = kept_corpus
            try:
                self._rebuild()
                self._save()
            except Exception:
                self._documents = old_docs
                self._corpus = old_corpus
                self._bm25 = old_bm25
                raise
            logger.info(
                "Replaced doc_id=%s in BM25 index (%d new chunks, total: %d)",
                doc_id,
                len(new_docs),
                len(self._documents),
            )

    def remove_by_doc_id(self, doc_id: str) -> int:
        """Remove all chunks matching *doc_id*.  Returns count removed."""
        with self._lock:
            old_docs = list(self._documents)
            old_corpus = list(self._corpus)
            old_bm25 = self._bm25
            indices = [
                i for i, d in enumerate(self._documents) if d.metadata.get("doc_id") == doc_id
            ]
            if not indices:
                return 0
            for i in reversed(indices):
                self._documents.pop(i)
                self._corpus.pop(i)
            try:
                self._rebuild()
                self._save()
            except Exception:
                self._documents = old_docs
                self._corpus = old_corpus
                self._bm25 = old_bm25
                raise
            logger.info("Removed %d chunks for doc_id=%s from BM25 index", len(indices), doc_id)
            return len(indices)

    # ── Read operations ───────────────────────────────────────────

    def search(
        self,
        query: str,
        k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Return up to *k* best-matching documents with BM25 scores.

        Only results with score > 0 are returned, sorted descending.
        If *doc_ids* is provided, restricts matches to chunks belonging to those docs.
        """
        tokens = _tokenize(query)
        if not tokens:
            return []

        with self._lock:
            if not self._bm25 or not self._documents:
                return []

            scores: np.ndarray = self._bm25.get_scores(tokens)
            sorted_indices = np.argsort(scores)[::-1]
            allowed_ids = set(doc_ids) if doc_ids else None

            results: list[tuple[Document, float]] = []
            for idx in sorted_indices:
                if scores[idx] == 0.0:
                    continue
                doc = self._documents[idx]
                if (
                    allowed_ids is not None
                    and str(doc.metadata.get("doc_id", "")) not in allowed_ids
                ):
                    continue
                results.append((doc, float(scores[idx])))
                if len(results) >= k:
                    break

            return results

    def get_parents_by_ids(self, parent_ids: list[str]) -> dict[str, Document]:
        """Return ``{parent_id: Document}`` for indexed parent chunks."""
        target = {pid for pid in parent_ids if pid}
        if not target:
            return {}
        with self._lock:
            if not self._documents:
                return {}
            parents: dict[str, Document] = {}
            for doc in self._documents:
                pid = str(doc.metadata.get("parent_id", ""))
                if pid in target and str(doc.metadata.get("is_parent", "")) == "true":
                    parents[pid] = doc
            return parents

    def get_all_documents(self, limit: int = 500) -> list[Document]:
        """Return up to *limit* indexed documents."""
        if limit <= 0:
            return []
        with self._lock:
            return list(self._documents[:limit])

    def count(self) -> int:
        """Number of documents in the index."""
        with self._lock:
            return len(self._documents)
