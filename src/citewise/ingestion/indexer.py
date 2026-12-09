"""Orchestrates loading, cleaning, chunking and indexing.

``Indexer`` ties together the ingestion pipeline (loaders → cleaners →
chunkers) and the storage backends (ChromaDB vector store, BM25 keyword
index, SQLite registry).
"""

from __future__ import annotations

import logging
from pathlib import Path

from citewise.ingestion.chunkers import chunk_documents
from citewise.ingestion.cleaners import clean_documents
from citewise.ingestion.loaders import _make_doc_id, load_file
from citewise.ingestion.registry import (
    DocStatus,
    DocumentRegistry,
    file_content_hash,
)
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.vector_store import ChromaStore

logger = logging.getLogger(__name__)


class Indexer:
    """End-to-end document indexer.

    Parameters
    ----------
    chroma_store:
        ``ChromaStore`` instance for vector search.
    bm25_index:
        ``BM25Index`` instance for keyword search.
    registry:
        ``DocumentRegistry`` for tracking ingested files.
    """

    def __init__(
        self,
        chroma_store: ChromaStore,
        bm25_index: BM25Index,
        registry: DocumentRegistry,
    ) -> None:
        self._chroma = chroma_store
        self._bm25 = bm25_index
        self._registry = registry

    # ── Public API ────────────────────────────────────────────────

    def index_file(self, path: str | Path) -> int:
        """Ingest a file through the full pipeline.

        1. Compute file hash and doc_id.
        2. Skip if the same hash is already indexed for this doc_id.
        3. If the doc_id exists with a *different* hash, delete old data
           first (the file contents changed).
        4. Load → clean → chunk → embed → store in Chroma + BM25.
        5. Update the registry.

        Returns the number of chunks indexed.
        """
        path = Path(path).resolve()
        content_hash = file_content_hash(path)
        doc_id = _make_doc_id(path)

        existing = self._registry.get(doc_id)

        # ── Skip if already indexed with same content ──
        if (
            existing
            and existing.content_hash == content_hash
            and existing.status == DocStatus.INDEXED
        ):
            logger.info("Skipping %s — already indexed with same hash", path.name)
            return existing.chunk_count

        # ── Re-index: delete stale data first ──
        if existing and existing.status != DocStatus.DELETED:
            logger.info("Re-indexing %s — content changed", path.name)
            self._chroma.delete_by_doc_id(doc_id)
            self._bm25.remove_by_doc_id(doc_id)

        # ── Register (or re-register) ──
        self._registry.register(doc_id, path.name, content_hash)

        try:
            documents = load_file(path)
            documents = clean_documents(documents)
            chunks = chunk_documents(documents)

            if not chunks:
                self._registry.update_status(
                    doc_id, DocStatus.INDEXED, chunk_count=0,
                )
                return 0

            self._chroma.add_documents(chunks)
            self._bm25.add_documents(chunks)

            self._registry.update_status(
                doc_id, DocStatus.INDEXED, chunk_count=len(chunks),
            )
            logger.info(
                "Indexed %s — %d chunks", path.name, len(chunks),
            )
            return len(chunks)

        except Exception:
            self._registry.update_status(doc_id, DocStatus.FAILED)
            raise

    def delete_document(self, doc_id: str) -> None:
        """Remove a document from all stores and mark it deleted."""
        self._chroma.delete_by_doc_id(doc_id)
        self._bm25.remove_by_doc_id(doc_id)
        self._registry.delete(doc_id)
        logger.info("Deleted document %s from all stores", doc_id)
