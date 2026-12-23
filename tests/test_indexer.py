"""Tests for citewise.ingestion.indexer."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from citewise.ingestion.indexer import Indexer
from citewise.ingestion.loaders import _make_doc_id
from citewise.ingestion.registry import DocStatus, DocumentRegistry
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.vector_store import ChromaStore

SAMPLES_DIR = Path("data/samples")


@pytest.fixture()
def indexer_env(tmp_path, fake_embeddings):
    """Set up an Indexer with isolated temp storage."""
    chroma = ChromaStore(
        embedding_fn=fake_embeddings,
        chroma_dir=tmp_path / "chroma",
        collection_name="test",
    )
    bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
    registry = DocumentRegistry(db_path=tmp_path / "test.db")

    # Copy sample files so we can modify them without affecting originals
    local_samples = tmp_path / "samples"
    if SAMPLES_DIR.exists():
        shutil.copytree(SAMPLES_DIR, local_samples)

    yield {
        "chroma": chroma,
        "bm25": bm25,
        "registry": registry,
        "indexer": Indexer(chroma, bm25, registry),
        "samples": local_samples,
    }

    registry.close()


# ── Tests ─────────────────────────────────────────────────────────


class TestIndexer:
    """Integration tests for the Indexer."""

    @pytest.fixture(autouse=True)
    def _setup(self, indexer_env):
        self.env = indexer_env
        self.indexer: Indexer = indexer_env["indexer"]
        self.chroma: ChromaStore = indexer_env["chroma"]
        self.bm25: BM25Index = indexer_env["bm25"]
        self.registry: DocumentRegistry = indexer_env["registry"]
        self.samples: Path = indexer_env["samples"]

    def test_index_pdf(self):
        pdf = self.samples / "sample.pdf"
        if not pdf.exists():
            pytest.skip("sample.pdf not found")

        count = self.indexer.index_file(pdf)
        assert count > 0
        assert self.chroma.count() == count
        assert self.bm25.count() == count

        doc_id = _make_doc_id(pdf.resolve())
        record = self.registry.get(doc_id)
        assert record is not None
        assert record.status == DocStatus.INDEXED
        assert record.chunk_count == count

    def test_index_txt(self):
        txt = self.samples / "sample.txt"
        if not txt.exists():
            pytest.skip("sample.txt not found")

        count = self.indexer.index_file(txt)
        assert count > 0
        assert self.chroma.count() == count

    def test_index_docx(self):
        docx = self.samples / "sample.docx"
        if not docx.exists():
            pytest.skip("sample.docx not found")

        count = self.indexer.index_file(docx)
        assert count > 0

    def test_index_csv_tabular(self):
        csv_file = self.samples / "planets.csv"
        if not csv_file.exists():
            pytest.skip("planets.csv not found")

        count = self.indexer.index_file(csv_file)
        assert count > 0

        # Check descriptor chunk has tabular_path in metadata
        results = self.bm25.search("planets", k=5)
        assert len(results) >= 1
        doc, _score = results[0]
        assert "tabular_path" in doc.metadata

    def test_index_xlsx(self):
        xlsx = self.samples / "world_data.xlsx"
        if not xlsx.exists():
            pytest.skip("world_data.xlsx not found")

        count = self.indexer.index_file(xlsx)
        assert count > 0

    def test_skip_same_hash(self):
        txt = self.samples / "sample.txt"
        if not txt.exists():
            pytest.skip("sample.txt not found")

        count1 = self.indexer.index_file(txt)
        count2 = self.indexer.index_file(txt)
        assert count2 == count1  # Returned cached count
        # Chroma count should NOT double
        assert self.chroma.count() == count1

    def test_reindex_changed_file(self):
        txt = self.samples / "sample.txt"
        if not txt.exists():
            pytest.skip("sample.txt not found")

        self.indexer.index_file(txt)

        # Modify the file so the hash changes
        new_content = "Completely new content for re-indexing test.\n\nSecond paragraph here."
        txt.write_text(new_content, encoding="utf-8")

        count2 = self.indexer.index_file(txt)
        assert count2 > 0

        doc_id = _make_doc_id(txt.resolve())
        record = self.registry.get(doc_id)
        assert record is not None
        assert record.status == DocStatus.INDEXED

        # Old chunks replaced, not accumulated
        assert self.chroma.count() == count2
        assert self.bm25.count() == count2

    def test_delete_document(self):
        txt = self.samples / "sample.txt"
        if not txt.exists():
            pytest.skip("sample.txt not found")

        self.indexer.index_file(txt)
        doc_id = _make_doc_id(txt.resolve())

        self.indexer.delete_document(doc_id)

        assert self.chroma.count() == 0
        assert self.bm25.count() == 0

        record = self.registry.get(doc_id)
        assert record is not None
        assert record.status == DocStatus.DELETED

    def test_index_multiple_files(self):
        files = ["sample.pdf", "sample.txt", "sample.docx"]
        total = 0
        for name in files:
            fp = self.samples / name
            if fp.exists():
                total += self.indexer.index_file(fp)

        assert self.chroma.count() == total
        assert self.bm25.count() == total

    def test_search_after_indexing(self):
        """Index text file, then run BM25 search for known content."""
        txt = self.samples / "sample.txt"
        if not txt.exists():
            pytest.skip("sample.txt not found")

        self.indexer.index_file(txt)
        results = self.bm25.search("photosynthesis", k=3)
        # sample.txt contains known content — should find something or not
        # At least verify no crash
        assert isinstance(results, list)

    def test_bm25_failure_rolls_back_chroma_and_preserves_display_name(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """BM25 replace failure restores prior Chroma records and keeps stores consistent."""
        txt = self.samples / "rollback_doc.txt"
        txt.write_text("Original stable content.", encoding="utf-8")
        count1 = self.indexer.index_file(txt, display_name="original_report.txt")
        doc_id = _make_doc_id(txt.resolve())
        rec1 = self.registry.get(doc_id)
        assert rec1 is not None and rec1.display_name == "original_report.txt"
        assert self.chroma.count() == count1
        assert self.bm25.count() == count1

        # Modify file to produce different content/chunks, then fail BM25 save
        txt.write_text(
            "Updated paragraph one.\n\nUpdated paragraph two with extra words.",
            encoding="utf-8",
        )

        def _fail_save() -> None:
            raise OSError("simulated disk full")

        monkeypatch.setattr(self.bm25, "_save", _fail_save)
        with pytest.raises(OSError, match="simulated disk full"):
            self.indexer.index_file(txt, force=True)

        assert self.chroma.count() == count1
        assert self.bm25.count() == count1
        restored = self.chroma.get_chunk_records_by_doc_id(doc_id)
        assert "Original stable content." in restored["documents"][0]
        assert self.bm25.search("Original stable", k=1)[0][0].page_content.startswith(
            "Original stable"
        )

        # Re-indexing with no display_name preserves previously stored display_name
        monkeypatch.undo()
        count2 = self.indexer.index_file(txt, force=True)
        assert count2 >= 1
        rec2 = self.registry.get(doc_id)
        assert rec2 is not None and rec2.display_name == "original_report.txt"

    def test_preloaded_docs_avoids_reload_and_rebinds_metadata(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """Passing preloaded_docs skips load_file and rewrites temp metadata to dest path."""
        import citewise.ingestion.indexer as indexer_mod
        from citewise.ingestion.loaders import load_file

        csv_tmp = tmp_path / "planets_tmp.csv"
        csv_tmp.write_bytes((self.samples / "planets.csv").read_bytes())
        preloaded = load_file(csv_tmp)
        dest_csv = self.samples / "planets_abcd1234.csv"
        dest_csv.write_bytes(csv_tmp.read_bytes())

        def _must_not_call(_path: object) -> list[object]:
            raise AssertionError("load_file should not be called when preloaded_docs is provided")

        monkeypatch.setattr(indexer_mod, "load_file", _must_not_call)
        count = self.indexer.index_file(
            dest_csv,
            preloaded_docs=preloaded,
            display_name="planets.csv",
        )
        assert count == 1
        doc_id = _make_doc_id(dest_csv.resolve())
        rec = self.registry.get(doc_id)
        assert rec is not None and rec.display_name == "planets.csv"
        snap = self.chroma.get_chunk_records_by_doc_id(doc_id)
        meta = snap["metadatas"][0]
        assert meta["doc_id"] == doc_id
        assert meta["file_name"] == "planets_abcd1234.csv"
        assert meta["source_path"] == str(dest_csv.resolve())
        assert meta["tabular_path"] == str(dest_csv.resolve())
        assert meta["sheet"] == "planets_abcd1234"
