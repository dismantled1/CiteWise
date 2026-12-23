"""Orchestrates loading, cleaning, chunking and indexing.

``Indexer`` ties together the ingestion pipeline (loaders → cleaners →
chunkers) and the storage backends (ChromaDB vector store, BM25 keyword
index, SQLite registry).
"""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document

from citewise.config import Settings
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
    settings:
        Optional ``Settings`` forwarded to chunking.
    """

    def __init__(
        self,
        chroma_store: ChromaStore,
        bm25_index: BM25Index,
        registry: DocumentRegistry,
        settings: Settings | None = None,
    ) -> None:
        self._chroma = chroma_store
        self._bm25 = bm25_index
        self._registry = registry
        self._settings = settings

    # ── Public API ────────────────────────────────────────────────

    def _rebind_preloaded_docs(
        self,
        preloaded_docs: list[Document],
        path: Path,
        doc_id: str,
    ) -> list[Document]:
        """Rewrite source metadata on pre-validated temp-file docs to target *path*."""
        resolved = str(path)
        rebound: list[Document] = []
        for doc in preloaded_docs:
            meta = dict(doc.metadata)
            old_sheet = str(meta.get("sheet", ""))
            meta["doc_id"] = doc_id
            meta["file_name"] = path.name
            meta["source_path"] = resolved
            content = doc.page_content
            if "tabular_path" in meta:
                meta["tabular_path"] = resolved
            if meta.get("file_type") == "csv":
                meta["sheet"] = path.stem
                prefix = f"Sheet: {old_sheet}\n"
                if old_sheet and content.startswith(prefix):
                    content = f"Sheet: {path.stem}\n" + content[len(prefix) :]
            rebound.append(Document(page_content=content, metadata=meta))
        return rebound

    def index_file(
        self,
        path: str | Path,
        *,
        force: bool = False,
        preloaded_docs: list[Document] | None = None,
        display_name: str = "",
    ) -> int:
        """Ingest a file through the full pipeline.

        1. Compute file hash and doc_id.
        2. Skip if the same hash is already indexed for this doc_id (unless ``force=True``).
        3. Load (or reuse *preloaded_docs*) → clean → chunk → embed → store in Chroma + BM25.
        4. Roll back Chroma if BM25 persistence fails so both stores stay consistent.
        5. Update the registry.

        Returns the number of chunks indexed.
        """
        path = Path(path).resolve()
        content_hash = file_content_hash(path)
        doc_id = _make_doc_id(path)

        existing = self._registry.get(doc_id)
        effective_display_name = display_name or (
            existing.display_name if existing and existing.display_name else path.name
        )

        # ── Skip if already indexed with same content ──
        if (
            not force
            and existing
            and existing.content_hash == content_hash
            and existing.status == DocStatus.INDEXED
        ):
            logger.info("Skipping %s — already indexed with same hash", path.name)
            return existing.chunk_count

        # ── Load, clean, and chunk FIRST so failures never wipe existing index ──
        try:
            if preloaded_docs is not None:
                documents = self._rebind_preloaded_docs(preloaded_docs, path, doc_id)
            else:
                documents = load_file(path)
            documents = clean_documents(documents)
            chunks = chunk_documents(documents, settings=self._settings)

            old_records = self._chroma.get_chunk_records_by_doc_id(doc_id)
            old_ids = set(old_records["ids"])

            if not chunks:
                self._chroma.delete_by_doc_id(doc_id)
                try:
                    self._bm25.replace_doc(doc_id, [])
                except Exception:
                    self._chroma.restore_records(old_records)
                    raise
                self._registry.register(
                    doc_id,
                    path.name,
                    content_hash,
                    source_path=str(path),
                    display_name=effective_display_name,
                )
                self._registry.update_status(
                    doc_id,
                    DocStatus.INDEXED,
                    chunk_count=0,
                )
                return 0

            new_ids = {
                f"{chunk.metadata['doc_id']}_{chunk.metadata['chunk_index']}" for chunk in chunks
            }

            # Upsert new embeddings first; delete stale IDs & swap BM25 with rollback safety
            self._chroma.add_documents(chunks)
            try:
                stale_ids = sorted(old_ids - new_ids)
                if stale_ids:
                    self._chroma.delete_by_ids(stale_ids)
                self._bm25.replace_doc(doc_id, chunks)
            except Exception:
                added_ids = sorted(new_ids - old_ids)
                if added_ids:
                    self._chroma.delete_by_ids(added_ids)
                self._chroma.restore_records(old_records)
                raise

            self._registry.register(
                doc_id,
                path.name,
                content_hash,
                source_path=str(path),
                display_name=effective_display_name,
            )
            self._registry.update_status(
                doc_id,
                DocStatus.INDEXED,
                chunk_count=len(chunks),
            )
            logger.info("Indexed %s — %d chunks", path.name, len(chunks))
            return len(chunks)

        except Exception:
            if existing is None or existing.status != DocStatus.INDEXED:
                self._registry.register(
                    doc_id,
                    path.name,
                    content_hash,
                    source_path=str(path),
                    display_name=effective_display_name,
                )
                self._registry.update_status(doc_id, DocStatus.FAILED)
            logger.exception("Failed indexing %s; previous indexed state preserved", path.name)
            raise

    def delete_document(self, doc_id: str) -> None:
        """Remove a document from all stores and mark it deleted."""
        self._chroma.delete_by_doc_id(doc_id)
        self._bm25.remove_by_doc_id(doc_id)
        self._registry.delete(doc_id)
        logger.info("Deleted document %s from all stores", doc_id)
