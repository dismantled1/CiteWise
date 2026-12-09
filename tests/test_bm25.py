"""Tests for citewise.retrieval.bm25 (BM25 keyword search)."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from citewise.retrieval.bm25 import BM25Index

# ── Helpers ───────────────────────────────────────────────────────


def _make_doc(
    text: str,
    doc_id: str = "doc1",
    chunk_index: int = 0,
) -> Document:
    return Document(
        page_content=text,
        metadata={"doc_id": doc_id, "chunk_index": str(chunk_index)},
    )


# ── Tests ─────────────────────────────────────────────────────────


class TestBM25Index:
    """Tests for BM25Index add / search / remove / persist."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.persist = tmp_path / "bm25.pkl"
        self.index = BM25Index(persist_path=self.persist)

    def test_add_and_count(self):
        docs = [
            _make_doc("The earth orbits the sun."),
            _make_doc("Water boils at 100 degrees.", chunk_index=1),
        ]
        self.index.add_documents(docs)
        assert self.index.count() == 2

    def test_search_returns_ranked_results(self):
        docs = [
            _make_doc("The earth orbits the sun.", chunk_index=0),
            _make_doc("Cats like warm spots.", chunk_index=1),
            _make_doc("The moon orbits the earth.", chunk_index=2),
        ]
        self.index.add_documents(docs)

        results = self.index.search("earth orbit", k=2)
        assert len(results) >= 1
        for doc, score in results:
            assert isinstance(doc, Document)
            assert score > 0

    def test_search_no_match(self):
        docs = [_make_doc("The earth orbits the sun.")]
        self.index.add_documents(docs)

        results = self.index.search("quantum mechanics entanglement", k=5)
        assert results == []

    def test_search_empty_index(self):
        results = self.index.search("anything", k=5)
        assert results == []

    def test_search_empty_query(self):
        docs = [_make_doc("The earth orbits the sun.")]
        self.index.add_documents(docs)
        results = self.index.search("!!!", k=5)
        assert results == []

    def test_remove_by_doc_id(self):
        docs = [
            _make_doc("Alpha doc text.", doc_id="a", chunk_index=0),
            _make_doc("Alpha second chunk.", doc_id="a", chunk_index=1),
            _make_doc("Beta doc text.", doc_id="b", chunk_index=0),
        ]
        self.index.add_documents(docs)
        assert self.index.count() == 3

        removed = self.index.remove_by_doc_id("a")
        assert removed == 2
        assert self.index.count() == 1

        results = self.index.search("alpha", k=5)
        assert results == []

        results = self.index.search("beta", k=5)
        assert len(results) == 1

    def test_remove_nonexistent(self):
        removed = self.index.remove_by_doc_id("nonexistent")
        assert removed == 0

    def test_persist_and_load(self, tmp_path):
        docs = [
            _make_doc("Persistent test document about stars.", chunk_index=0),
            _make_doc("Another persisted doc about stars.", chunk_index=1),
            _make_doc("Unrelated text about cooking recipes.", chunk_index=2),
        ]
        self.index.add_documents(docs)
        assert self.persist.exists()

        # Create a new index from the same file
        loaded = BM25Index(persist_path=self.persist)
        assert loaded.count() == 3

        # "persistent" appears in only 1 of 3 docs → IDF > 0
        results = loaded.search("persistent", k=5)
        assert len(results) >= 1
        assert "Persistent" in results[0][0].page_content

    def test_persist_after_remove(self, tmp_path):
        docs = [
            _make_doc("Keep me.", doc_id="keep", chunk_index=0),
            _make_doc("Remove me.", doc_id="gone", chunk_index=0),
        ]
        self.index.add_documents(docs)
        self.index.remove_by_doc_id("gone")

        loaded = BM25Index(persist_path=self.persist)
        assert loaded.count() == 1
        assert loaded.search("remove", k=5) == []
