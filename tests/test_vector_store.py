"""Tests for citewise.retrieval.vector_store (ChromaDB wrapper)."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from citewise.retrieval.vector_store import ChromaStore

# ── Helpers ───────────────────────────────────────────────────────


def _make_doc(
    text: str,
    doc_id: str = "doc1",
    chunk_index: int = 0,
    **extra: str,
) -> Document:
    meta = {"doc_id": doc_id, "chunk_index": str(chunk_index), **extra}
    return Document(page_content=text, metadata=meta)


# ── Tests ─────────────────────────────────────────────────────────


class TestChromaStore:
    """Tests for ChromaStore add / search / delete."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path, fake_embeddings):
        self.store = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="test",
        )

    def test_add_and_count(self):
        docs = [
            _make_doc("The earth orbits the sun.", chunk_index=0),
            _make_doc("Water boils at 100 degrees.", chunk_index=1),
        ]
        self.store.add_documents(docs)
        assert self.store.count() == 2

    def test_similarity_search_returns_results(self):
        docs = [
            _make_doc("The earth orbits the sun.", chunk_index=0),
            _make_doc("Cats like warm spots.", chunk_index=1),
            _make_doc("The moon orbits the earth.", chunk_index=2),
        ]
        self.store.add_documents(docs)

        results = self.store.similarity_search("earth orbit", k=2)
        assert len(results) == 2
        # Each result is (Document, score)
        for doc, score in results:
            assert isinstance(doc, Document)
            assert isinstance(score, float)

    def test_delete_by_doc_id(self):
        docs = [
            _make_doc("Alpha text.", doc_id="a", chunk_index=0),
            _make_doc("Alpha second.", doc_id="a", chunk_index=1),
            _make_doc("Beta text.", doc_id="b", chunk_index=0),
        ]
        self.store.add_documents(docs)
        assert self.store.count() == 3

        deleted = self.store.delete_by_doc_id("a")
        assert deleted == 2
        assert self.store.count() == 1

    def test_delete_nonexistent_doc_id(self):
        deleted = self.store.delete_by_doc_id("nonexistent")
        assert deleted == 0

    def test_metadata_filter(self):
        docs = [
            _make_doc("Mars is red.", doc_id="a", chunk_index=0, file_type="pdf"),
            _make_doc("Venus is hot.", doc_id="b", chunk_index=0, file_type="docx"),
        ]
        self.store.add_documents(docs)

        results = self.store.similarity_search(
            "planet",
            k=5,
            where={"doc_id": "a"},
        )
        assert len(results) == 1
        assert results[0][0].metadata["doc_id"] == "a"

    def test_search_empty_collection(self):
        results = self.store.similarity_search("anything", k=5)
        assert results == []

    def test_upsert_overwrites(self):
        docs_v1 = [_make_doc("Version one content.", chunk_index=0)]
        self.store.add_documents(docs_v1)
        assert self.store.count() == 1

        docs_v2 = [_make_doc("Version two content.", chunk_index=0)]
        self.store.add_documents(docs_v2)
        # Same ID → upsert, count stays 1
        assert self.store.count() == 1

    def test_add_empty_list(self):
        self.store.add_documents([])
        assert self.store.count() == 0

    def test_delete_without_embedding_fn(self, tmp_path):
        self.store.add_documents([_make_doc("Persist me.", doc_id="del_me", chunk_index=0)])
        assert self.store.count() == 1

        raw_store = ChromaStore(
            embedding_fn=None,
            chroma_dir=tmp_path / "chroma",
            collection_name="test",
        )
        assert raw_store.delete_by_doc_id("del_me") == 1
        assert raw_store.count() == 0
        with pytest.raises(RuntimeError, match="embedding_fn"):
            raw_store.add_documents([_make_doc("Needs emb.", doc_id="x", chunk_index=0)])
        with pytest.raises(RuntimeError, match="embedding_fn"):
            raw_store.similarity_search("Needs emb.", k=1)
