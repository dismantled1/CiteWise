"""Tests for citewise.ingestion.loaders using generated sample files."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from citewise.ingestion.loaders import (
    CorruptFileError,
    EmptyFileError,
    UnsupportedFileTypeError,
    load_file,
)

# ── Fixtures ──────────────────────────────────────────────────────

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture(scope="session", autouse=True)
def generate_samples() -> None:
    """Generate sample files only if any expected sample is missing."""
    required = ("sample.pdf", "sample.docx", "sample.txt", "planets.csv", "world_data.xlsx")
    if all((SAMPLES_DIR / name).exists() for name in required):
        return

    import subprocess
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "make_samples.py"
    subprocess.run([sys.executable, str(script)], check=True)


# ── Helper ────────────────────────────────────────────────────────


def _assert_common_metadata(doc: Document, file_name: str, file_type: str) -> None:
    """Check that every document has the required metadata keys."""
    meta = doc.metadata
    assert meta["file_name"] == file_name
    assert meta["file_type"] == file_type
    assert "doc_id" in meta
    assert len(meta["doc_id"]) == 16
    assert "source_path" in meta


# ── PDF tests ─────────────────────────────────────────────────────


class TestPDFLoader:
    def test_loads_all_pages(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.pdf")
        assert len(docs) == 3

    def test_page_numbers(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.pdf")
        pages = [d.metadata["page"] for d in docs]
        assert pages == ["1", "2", "3"]

    def test_metadata_fields(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.pdf")
        for doc in docs:
            _assert_common_metadata(doc, "sample.pdf", "pdf")

    def test_page1_content(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.pdf")
        assert "Solar System" in docs[0].page_content
        assert "4.6 billion" in docs[0].page_content

    def test_page2_content(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.pdf")
        assert "Red Planet" in docs[1].page_content
        assert "Venus" in docs[1].page_content

    def test_page3_content(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.pdf")
        assert "Jupiter" in docs[2].page_content
        assert "Saturn" in docs[2].page_content


# ── DOCX tests ────────────────────────────────────────────────────


class TestDOCXLoader:
    def test_loads_sections(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.docx")
        # Expect sections: Introduction, Architecture (with sub Retrieval Pipeline), Evaluation
        assert len(docs) >= 3

    def test_section_titles(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.docx")
        titles = [d.metadata.get("section_title", "") for d in docs]
        assert "Introduction" in titles
        assert "Architecture" in titles or "Retrieval Pipeline" in titles

    def test_metadata_fields(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.docx")
        for doc in docs:
            _assert_common_metadata(doc, "sample.docx", "docx")

    def test_content_facts(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.docx")
        all_text = " ".join(d.page_content for d in docs)
        assert "LangGraph" in all_text
        assert "ChromaDB" in all_text
        assert "RAGAS" in all_text


# ── TXT tests ─────────────────────────────────────────────────────


class TestTXTLoader:
    def test_loads_paragraphs(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.txt")
        assert len(docs) == 3

    def test_paragraph_numbers(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.txt")
        paras = [d.metadata["paragraph"] for d in docs]
        assert paras == ["1", "2", "3"]

    def test_metadata_fields(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.txt")
        for doc in docs:
            _assert_common_metadata(doc, "sample.txt", "txt")

    def test_content_facts(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.txt")
        assert "Guido van Rossum" in docs[0].page_content
        assert "1991" in docs[0].page_content
        assert "Zen of Python" in docs[2].page_content


# ── CSV tests ─────────────────────────────────────────────────────


class TestCSVLoader:
    def test_loads_one_descriptor(self) -> None:
        docs = load_file(SAMPLES_DIR / "planets.csv")
        assert len(docs) == 1

    def test_descriptor_content(self) -> None:
        docs = load_file(SAMPLES_DIR / "planets.csv")
        content = docs[0].page_content
        assert "Columns (5)" in content
        assert "Rows: 8" in content
        assert "Mercury" in content  # sample row

    def test_metadata_fields(self) -> None:
        docs = load_file(SAMPLES_DIR / "planets.csv")
        doc = docs[0]
        _assert_common_metadata(doc, "planets.csv", "csv")
        assert "row_count" in doc.metadata
        assert doc.metadata["row_count"] == "8"
        assert "tabular_path" in doc.metadata

    def test_column_names_in_metadata(self) -> None:
        docs = load_file(SAMPLES_DIR / "planets.csv")
        cols = docs[0].metadata["columns"]
        assert "name" in cols
        assert "diameter_km" in cols


# ── XLSX tests ────────────────────────────────────────────────────


class TestXLSXLoader:
    def test_loads_both_sheets(self) -> None:
        docs = load_file(SAMPLES_DIR / "world_data.xlsx")
        assert len(docs) == 2

    def test_sheet_names(self) -> None:
        docs = load_file(SAMPLES_DIR / "world_data.xlsx")
        sheets = [d.metadata["sheet"] for d in docs]
        assert "Cities" in sheets
        assert "Countries" in sheets

    def test_cities_descriptor(self) -> None:
        docs = load_file(SAMPLES_DIR / "world_data.xlsx")
        cities_doc = next(d for d in docs if d.metadata["sheet"] == "Cities")
        assert "Tokyo" in cities_doc.page_content
        assert "population" in cities_doc.page_content

    def test_countries_descriptor(self) -> None:
        docs = load_file(SAMPLES_DIR / "world_data.xlsx")
        countries_doc = next(d for d in docs if d.metadata["sheet"] == "Countries")
        assert "capital" in countries_doc.page_content
        assert "gdp_trillion_usd" in countries_doc.page_content

    def test_metadata_fields(self) -> None:
        docs = load_file(SAMPLES_DIR / "world_data.xlsx")
        for doc in docs:
            _assert_common_metadata(doc, "world_data.xlsx", "xlsx")
            assert "tabular_path" in doc.metadata


# ── Error handling tests ──────────────────────────────────────────


class TestErrorHandling:
    def test_unsupported_extension(self, tmp_path: Path) -> None:
        fake = tmp_path / "file.mp3"
        fake.write_text("data")
        with pytest.raises(UnsupportedFileTypeError, match="Unsupported file type"):
            load_file(fake)

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_file(tmp_path / "nonexistent.pdf")

    def test_empty_file(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.txt"
        empty.write_bytes(b"")
        with pytest.raises(EmptyFileError, match="empty"):
            load_file(empty)

    def test_corrupt_pdf(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.pdf"
        bad.write_bytes(b"this is not a pdf")
        with pytest.raises(CorruptFileError, match="Corrupt"):
            load_file(bad)

    def test_corrupt_docx(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.docx"
        bad.write_bytes(b"not a docx file")
        with pytest.raises(CorruptFileError, match="Corrupt"):
            load_file(bad)

    def test_corrupt_csv(self, tmp_path: Path) -> None:
        # CSV with no parseable data
        bad = tmp_path / "bad.csv"
        bad.write_bytes(b"\x00\x01\x02")
        with pytest.raises((CorruptFileError, EmptyFileError)):
            load_file(bad)
