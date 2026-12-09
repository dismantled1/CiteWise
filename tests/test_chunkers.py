"""Tests for citewise.ingestion.chunkers."""

from __future__ import annotations

from langchain_core.documents import Document

from citewise.config import Settings
from citewise.ingestion.chunkers import chunk_documents


def _make_doc(text: str, **meta: str) -> Document:
    """Helper: build a Document with default metadata."""
    base = {"doc_id": "test123", "file_name": "test.pdf", "file_type": "pdf"}
    base.update(meta)
    return Document(page_content=text, metadata=base)


def _settings(chunk_size: int = 200, chunk_overlap: int = 30) -> Settings:
    """Build a Settings object with custom chunk parameters."""
    return Settings(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        _env_file=None,  # type: ignore[call-arg]
    )


# ───────────────────────── Basic chunking ─────────────────────────


class TestBasicChunking:
    def test_small_doc_stays_single_chunk(self) -> None:
        doc = _make_doc("A short paragraph.")
        result = chunk_documents([doc], settings=_settings(chunk_size=200))
        assert len(result) >= 1
        assert "A short paragraph." in result[0].page_content

    def test_chunk_has_required_metadata(self) -> None:
        doc = _make_doc("Some text content here.")
        result = chunk_documents([doc], settings=_settings(chunk_size=200))
        for chunk in result:
            assert "chunk_index" in chunk.metadata
            assert "content_hash" in chunk.metadata
            assert "parent_id" in chunk.metadata
            assert len(chunk.metadata["content_hash"]) == 12

    def test_empty_doc_produces_no_chunks(self) -> None:
        doc = _make_doc("   ")
        result = chunk_documents([doc], settings=_settings())
        assert len(result) == 0


# ───────────────────────── Structure-aware splitting ──────────────


class TestStructureAwareSplitting:
    def test_heading_creates_separate_sections(self) -> None:
        text = (
            "# Introduction\n\n"
            "This is the introduction paragraph.\n\n"
            "# Methods\n\n"
            "This is the methods paragraph."
        )
        doc = _make_doc(text)
        result = chunk_documents([doc], settings=_settings(chunk_size=500))
        # Should have at least 2 parent chunks (one per heading)
        parents = [c for c in result if c.metadata.get("is_parent") == "true"]
        assert len(parents) >= 2

    def test_section_title_in_metadata(self) -> None:
        text = "# Results\n\nThe experiment showed positive results."
        doc = _make_doc(text)
        result = chunk_documents([doc], settings=_settings(chunk_size=500))
        titles = [
            c.metadata["section_title"]
            for c in result
            if "section_title" in c.metadata
        ]
        assert any("Results" in t for t in titles)


# ───────────────────────── Parent-child chunks ────────────────────


class TestParentChildChunks:
    def test_large_section_creates_children(self) -> None:
        # Build a paragraph larger than chunk_size
        body = "This is a sentence about science. " * 30  # ~1020 chars
        text = f"# Research\n\n{body}"
        doc = _make_doc(text)
        result = chunk_documents([doc], settings=_settings(chunk_size=200))

        parents = [c for c in result if c.metadata.get("is_parent") == "true"]
        children = [c for c in result if c.metadata.get("is_parent") == "false"]

        assert len(parents) >= 1
        assert len(children) >= 1

        # Children share the same parent_id as their parent
        parent_id = parents[0].metadata["parent_id"]
        for child in children:
            assert child.metadata["parent_id"] == parent_id

    def test_children_smaller_than_chunk_size(self) -> None:
        body = "Word " * 300  # ~1500 chars
        text = f"# Big Section\n\n{body}"
        doc = _make_doc(text)
        s = _settings(chunk_size=200, chunk_overlap=30)
        result = chunk_documents([doc], settings=s)

        children = [c for c in result if c.metadata.get("is_parent") == "false"]
        for child in children:
            # Allow some slack for overlap
            assert len(child.page_content) <= 200 + 50


# ───────────────────────── Edge cases ─────────────────────────────


class TestEdgeCases:
    def test_tiny_document(self) -> None:
        """A document smaller than chunk_size should produce exactly 1 chunk."""
        doc = _make_doc("Hi.")
        result = chunk_documents([doc], settings=_settings(chunk_size=900))
        assert len(result) == 1
        assert result[0].page_content.strip() == "Hi."

    def test_very_long_paragraph_no_headings(self) -> None:
        """A very long paragraph with no headings should still be chunked."""
        long_text = "The quick brown fox jumps over the lazy dog. " * 100
        doc = _make_doc(long_text)
        result = chunk_documents([doc], settings=_settings(chunk_size=200))
        assert len(result) > 1

    def test_table_like_text_block(self) -> None:
        """Tabular text (pipe-separated) should be chunked without mangling."""
        table = (
            "| Name   | Age | City     |\n"
            "|--------|-----|----------|\n"
            "| Alice  | 30  | New York |\n"
            "| Bob    | 25  | London   |\n"
            "| Carol  | 35  | Tokyo    |\n"
        )
        doc = _make_doc(table)
        result = chunk_documents([doc], settings=_settings(chunk_size=500))
        all_text = " ".join(c.page_content for c in result)
        assert "Alice" in all_text
        assert "Bob" in all_text
        assert "Carol" in all_text

    def test_tabular_file_type_not_chunked(self) -> None:
        """CSV/XLSX descriptors should pass through without splitting."""
        doc = Document(
            page_content="Sheet: data\nColumns: a, b\nRows: 100\nSample ...",
            metadata={
                "doc_id": "t1",
                "file_name": "data.csv",
                "file_type": "csv",
            },
        )
        result = chunk_documents([doc], settings=_settings(chunk_size=10))
        assert len(result) == 1
        assert result[0].metadata["is_parent"] == "true"

    def test_chunk_indices_are_sequential(self) -> None:
        """chunk_index values should be sequential across all output."""
        body = "Sentence number one. " * 50
        text = f"# A\n\n{body}\n\n# B\n\n{body}"
        doc = _make_doc(text)
        result = chunk_documents([doc], settings=_settings(chunk_size=200))
        indices = [int(c.metadata["chunk_index"]) for c in result]
        assert indices == list(range(len(indices)))

    def test_multiple_input_documents(self) -> None:
        """Chunking multiple docs should produce contiguous indices."""
        docs = [
            _make_doc("First document content."),
            _make_doc("Second document content."),
        ]
        result = chunk_documents(docs, settings=_settings(chunk_size=500))
        assert len(result) >= 2
        indices = [int(c.metadata["chunk_index"]) for c in result]
        assert indices == list(range(len(indices)))
