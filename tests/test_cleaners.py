"""Tests for citewise.ingestion.cleaners."""

from __future__ import annotations

from langchain_core.documents import Document

from citewise.ingestion.cleaners import (
    clean_documents,
    drop_empty_documents,
    fix_hyphenated_line_breaks,
    normalise_whitespace,
    remove_repeated_headers_footers,
)


class TestNormaliseWhitespace:
    def test_collapses_multiple_spaces(self) -> None:
        assert normalise_whitespace("hello   world") == "hello world"

    def test_replaces_tabs(self) -> None:
        assert normalise_whitespace("hello\tworld") == "hello world"

    def test_trims_lines(self) -> None:
        result = normalise_whitespace("  hello  \n  world  ")
        assert result == "hello\nworld"

    def test_preserves_single_newlines(self) -> None:
        result = normalise_whitespace("line1\nline2")
        assert result == "line1\nline2"


class TestFixHyphenatedLineBreaks:
    def test_rejoins_simple_hyphenation(self) -> None:
        assert fix_hyphenated_line_breaks("approxi-\nmately") == "approximately"

    def test_ignores_uppercase_next_line(self) -> None:
        # Should NOT join when next line starts with uppercase
        text = "some-\nWord"
        assert fix_hyphenated_line_breaks(text) == "some-\nWord"

    def test_ignores_non_word_hyphens(self) -> None:
        text = "item 1 -\nnext item"
        assert fix_hyphenated_line_breaks(text) == "item 1 -\nnext item"

    def test_multiple_hyphenations(self) -> None:
        text = "docu-\nment and para-\ngraph"
        assert fix_hyphenated_line_breaks(text) == "document and paragraph"


class TestRemoveRepeatedHeadersFooters:
    def test_removes_repeated_lines(self) -> None:
        docs = [
            Document(page_content="HEADER LINE\nContent page 1\nPage 1"),
            Document(page_content="HEADER LINE\nContent page 2\nPage 2"),
            Document(page_content="HEADER LINE\nContent page 3\nPage 3"),
            Document(page_content="HEADER LINE\nContent page 4\nPage 4"),
        ]
        result = remove_repeated_headers_footers(docs)
        for doc in result:
            assert "HEADER LINE" not in doc.page_content
            assert "Content page" in doc.page_content

    def test_fewer_than_three_docs_unchanged(self) -> None:
        docs = [
            Document(page_content="Header\nBody A"),
            Document(page_content="Header\nBody B"),
        ]
        result = remove_repeated_headers_footers(docs)
        assert all("Header" in d.page_content for d in result)

    def test_no_repeated_lines(self) -> None:
        docs = [
            Document(page_content="Unique content A"),
            Document(page_content="Unique content B"),
            Document(page_content="Unique content C"),
        ]
        result = remove_repeated_headers_footers(docs)
        assert len(result) == 3


class TestDropEmptyDocuments:
    def test_drops_whitespace_only(self) -> None:
        docs = [
            Document(page_content="Real content"),
            Document(page_content="   \n\n  "),
            Document(page_content="More content"),
        ]
        result = drop_empty_documents(docs)
        assert len(result) == 2

    def test_drops_empty_string(self) -> None:
        docs = [Document(page_content=""), Document(page_content="ok")]
        assert len(drop_empty_documents(docs)) == 1


class TestCleanDocumentsPipeline:
    def test_full_pipeline(self) -> None:
        docs = [
            Document(
                page_content="HEADER\napproxi-\nmately   100  items\nHEADER",
                metadata={"page": "1"},
            ),
            Document(
                page_content="HEADER\nAnother   para-\ngraph here\nHEADER",
                metadata={"page": "2"},
            ),
            Document(
                page_content="HEADER\nThird   page  content\nHEADER",
                metadata={"page": "3"},
            ),
            Document(
                page_content="   \n  ",
                metadata={"page": "4"},
            ),
        ]
        result = clean_documents(docs)
        # Empty doc should be dropped
        assert len(result) == 3
        # Hyphenation fixed
        assert "approximately" in result[0].page_content
        assert "paragraph" in result[1].page_content
        # Whitespace normalised
        assert "  " not in result[0].page_content
