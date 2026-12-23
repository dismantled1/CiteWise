"""ChromaDB vector store wrapper for semantic search.

Wraps a persistent ChromaDB collection, using an external LangChain
``Embeddings`` instance so the embedding model is configured in one place.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import chromadb
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from citewise.config import Settings, get_settings

logger = logging.getLogger(__name__)

# ChromaDB caps batch operations at ~5 000 items.
_CHROMA_BATCH_SIZE = 5000

_MetaVal = str | int | float | bool


def _clean_metadata(metadata: Mapping[str, Any]) -> dict[str, _MetaVal]:
    """Strip values that ChromaDB cannot store (None, lists, dicts)."""
    return {
        str(k): v
        for k, v in metadata.items()
        if v is not None and isinstance(v, (str, int, float, bool))
    }


class ChromaStore:
    """Persistent ChromaDB collection for semantic search.

    Parameters
    ----------
    embedding_fn:
        A LangChain ``Embeddings`` instance used to embed documents and
        queries.
    chroma_dir:
        Directory for ChromaDB persistence.  Falls back to
        ``settings.chroma_dir``.
    collection_name:
        Name of the underlying ChromaDB collection.
    settings:
        Optional ``Settings``; uses ``get_settings()`` when omitted.
    """

    def __init__(
        self,
        embedding_fn: Embeddings | None = None,
        chroma_dir: str | Path | None = None,
        collection_name: str = "citewise",
        settings: Settings | None = None,
    ) -> None:
        s = settings or get_settings()
        self._chroma_dir = Path(chroma_dir) if chroma_dir else s.chroma_dir
        self._chroma_dir.mkdir(parents=True, exist_ok=True)
        self._embedding_fn = embedding_fn
        self._client = chromadb.PersistentClient(path=str(self._chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaStore ready — collection=%s, dir=%s, count=%d",
            collection_name,
            self._chroma_dir,
            self._collection.count(),
        )

    # ── Write operations ──────────────────────────────────────────

    def add_documents(self, documents: list[Document]) -> None:
        """Embed and upsert *documents* into ChromaDB.

        Each document **must** have ``doc_id`` and ``chunk_index`` in its
        metadata so a stable unique ID can be derived.
        """
        if not documents:
            return
        if self._embedding_fn is None:
            raise RuntimeError("ChromaStore requires an embedding_fn to add documents.")

        texts = [doc.page_content for doc in documents]
        embeddings = self._embedding_fn.embed_documents(texts)
        ids = [f"{doc.metadata['doc_id']}_{doc.metadata['chunk_index']}" for doc in documents]
        metadatas = [_clean_metadata(doc.metadata) for doc in documents]

        for start in range(0, len(ids), _CHROMA_BATCH_SIZE):
            end = start + _CHROMA_BATCH_SIZE
            self._collection.upsert(
                ids=ids[start:end],
                embeddings=cast(list[Sequence[float]], embeddings[start:end]),
                documents=texts[start:end],
                metadatas=cast(list[Mapping[str, Any]], metadatas[start:end]),
            )

        logger.info("Upserted %d chunks into ChromaDB", len(ids))

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Remove every chunk whose ``doc_id`` metadata matches.

        Returns the number of deleted chunks.
        """
        existing = self._collection.get(where={"doc_id": doc_id})
        count = len(existing["ids"])
        if count > 0:
            self._collection.delete(where={"doc_id": doc_id})
            logger.info("Deleted %d chunks for doc_id=%s", count, doc_id)
        return count

    # ── Read operations ───────────────────────────────────────────

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Return the *k* most similar chunks as ``(Document, score)`` pairs.

        *score* is ``1 - cosine_distance`` (higher = more similar).
        """
        if self._embedding_fn is None:
            raise RuntimeError("ChromaStore requires an embedding_fn for similarity search.")
        total = self._collection.count()
        if total == 0:
            return []

        query_embedding = self._embedding_fn.embed_query(query)

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)
        docs_list = results.get("documents")
        metas_list = results.get("metadatas")
        dists_list = results.get("distances")
        if not docs_list or not metas_list or not dists_list:
            return []

        docs_and_scores: list[tuple[Document, float]] = []
        for i in range(len(results["ids"][0])):
            doc = Document(
                page_content=docs_list[0][i],
                metadata=dict(metas_list[0][i]),
            )
            similarity = 1.0 - float(dists_list[0][i])
            docs_and_scores.append((doc, similarity))

        return docs_and_scores

    def get_parents_by_ids(self, parent_ids: list[str]) -> dict[str, Document]:
        """Return ``{parent_id: Document}`` for parent chunks matching *parent_ids*."""
        unique_ids = list(dict.fromkeys(pid for pid in parent_ids if pid))
        if not unique_ids or self._collection.count() == 0:
            return {}

        results = self._collection.get(
            where=cast(
                Any,
                {
                    "$and": [
                        {"parent_id": {"$in": unique_ids}},
                        {"is_parent": "true"},
                    ]
                },
            ),
            include=["documents", "metadatas"],
        )
        docs_list = results.get("documents") or []
        metas_list = results.get("metadatas") or []
        parents: dict[str, Document] = {}
        for content, meta in zip(docs_list, metas_list, strict=False):
            if not meta:
                continue
            pid = str(meta.get("parent_id", ""))
            if pid:
                parents[pid] = Document(page_content=content, metadata=dict(meta))
        return parents

    def delete_by_ids(self, ids: list[str]) -> int:
        """Remove specific chunk IDs from the collection."""
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        return len(ids)

    def get_ids_by_doc_id(self, doc_id: str) -> list[str]:
        """Return existing ChromaDB chunk IDs for *doc_id*."""
        existing = self._collection.get(where={"doc_id": doc_id})
        return [str(i) for i in existing.get("ids", [])]

    def get_all_documents(self, limit: int = 500) -> list[Document]:
        """Return stored chunks as ``Document`` objects without needing embeddings."""
        if self._collection.count() == 0 or limit <= 0:
            return []
        results = self._collection.get(
            limit=limit,
            include=["documents", "metadatas"],
        )
        docs_list = results.get("documents") or []
        metas_list = results.get("metadatas") or []
        out: list[Document] = []
        for content, meta in zip(docs_list, metas_list, strict=False):
            out.append(Document(page_content=content, metadata=dict(meta) if meta else {}))
        return out

    def get_chunk_records_by_doc_id(self, doc_id: str) -> dict[str, list[Any]]:
        """Snapshot IDs, documents, metadatas, and embeddings for *doc_id*."""
        existing = self._collection.get(
            where={"doc_id": doc_id},
            include=["documents", "metadatas", "embeddings"],
        )
        ids = [str(i) for i in (existing.get("ids") or [])]
        documents = list(existing.get("documents") or [])
        metadatas = [dict(m) if m else {} for m in (existing.get("metadatas") or [])]
        raw_embeddings = existing.get("embeddings")
        embeddings: list[list[float]] = []
        if raw_embeddings is not None:
            embeddings = [[float(x) for x in vec] for vec in raw_embeddings]
        return {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "embeddings": embeddings,
        }

    def restore_records(self, records: dict[str, list[Any]]) -> None:
        """Restore previously snapshotted ChromaDB records without re-embedding."""
        ids = records.get("ids") or []
        if not ids:
            return
        documents = records.get("documents") or []
        metadatas = records.get("metadatas") or []
        embeddings = records.get("embeddings") or []
        for start in range(0, len(ids), _CHROMA_BATCH_SIZE):
            end = start + _CHROMA_BATCH_SIZE
            self._collection.upsert(
                ids=ids[start:end],
                embeddings=cast(list[Sequence[float]], embeddings[start:end]),
                documents=documents[start:end],
                metadatas=cast(list[Mapping[str, Any]], metadatas[start:end]),
            )
        logger.info("Restored %d snapshotted chunks in ChromaDB", len(ids))

    def get_tabular_sources(self) -> list[dict[str, str]]:
        """Return unique tabular source descriptors stored in ChromaDB."""
        if self._collection.count() == 0:
            return []

        results = self._collection.get(
            where=cast(Any, {"file_type": {"$in": ["csv", "xlsx"]}}),
            include=["metadatas"],
        )
        metas_list = results.get("metadatas") or []
        seen_paths: set[str] = set()
        sources: list[dict[str, str]] = []
        for meta in metas_list:
            if not meta:
                continue
            tabular_path = str(meta.get("tabular_path") or meta.get("source_path") or "")
            doc_id = str(meta.get("doc_id") or "")
            file_name = str(meta.get("file_name") or "")
            file_type = str(meta.get("file_type") or "")
            if not tabular_path or tabular_path in seen_paths:
                continue
            seen_paths.add(tabular_path)
            sources.append(
                {
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "file_type": file_type,
                    "tabular_path": tabular_path,
                }
            )
        return sources

    def count(self) -> int:
        """Total number of chunks stored in the collection."""
        return self._collection.count()
