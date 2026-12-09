"""Tests for citewise.ingestion.registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from citewise.ingestion.registry import (
    DocStatus,
    DocumentRegistry,
    file_content_hash,
)


@pytest.fixture()
def registry(tmp_path: Path) -> DocumentRegistry:
    """Create a fresh registry in a temp directory."""
    db_path = tmp_path / "test_registry.db"
    return DocumentRegistry(db_path=db_path)


@pytest.fixture()
def sample_file(tmp_path: Path) -> Path:
    """Create a small sample file for hashing."""
    f = tmp_path / "sample.txt"
    f.write_text("hello world", encoding="utf-8")
    return f


class TestFileContentHash:
    def test_deterministic(self, sample_file: Path) -> None:
        h1 = file_content_hash(sample_file)
        h2 = file_content_hash(sample_file)
        assert h1 == h2

    def test_returns_hex_string(self, sample_file: Path) -> None:
        h = file_content_hash(sample_file)
        assert len(h) == 64  # SHA-256 hex
        int(h, 16)  # should not raise

    def test_different_content_different_hash(self, tmp_path: Path) -> None:
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_text("content A")
        f2.write_text("content B")
        assert file_content_hash(f1) != file_content_hash(f2)


class TestDocumentRegistryBasics:
    def test_register_and_get(self, registry: DocumentRegistry) -> None:
        rec = registry.register("doc1", "file.pdf", "abc123")
        assert rec.doc_id == "doc1"
        assert rec.status == DocStatus.PENDING

        fetched = registry.get("doc1")
        assert fetched is not None
        assert fetched.file_name == "file.pdf"
        assert fetched.content_hash == "abc123"

    def test_get_nonexistent_returns_none(self, registry: DocumentRegistry) -> None:
        assert registry.get("nonexistent") is None

    def test_hash_exists(self, registry: DocumentRegistry) -> None:
        registry.register("doc1", "file.pdf", "hash_abc")
        assert registry.hash_exists("hash_abc") is True
        assert registry.hash_exists("unknown_hash") is False

    def test_list_all(self, registry: DocumentRegistry) -> None:
        registry.register("d1", "a.pdf", "h1")
        registry.register("d2", "b.pdf", "h2")
        records = registry.list_all()
        assert len(records) == 2


class TestDocumentRegistryUpdates:
    def test_update_status(self, registry: DocumentRegistry) -> None:
        registry.register("doc1", "file.pdf", "h1")
        registry.update_status("doc1", DocStatus.INDEXED, chunk_count=10)

        rec = registry.get("doc1")
        assert rec is not None
        assert rec.status == DocStatus.INDEXED
        assert rec.chunk_count == 10

    def test_update_status_without_chunk_count(
        self, registry: DocumentRegistry
    ) -> None:
        registry.register("doc1", "file.pdf", "h1")
        registry.update_status("doc1", DocStatus.FAILED)

        rec = registry.get("doc1")
        assert rec is not None
        assert rec.status == DocStatus.FAILED
        assert rec.chunk_count == 0  # unchanged


class TestDocumentRegistryDelete:
    def test_soft_delete(self, registry: DocumentRegistry) -> None:
        registry.register("doc1", "file.pdf", "h1")
        registry.delete("doc1")

        rec = registry.get("doc1")
        assert rec is not None
        assert rec.status == DocStatus.DELETED

        # Soft-deleted docs excluded from list_all by default
        assert len(registry.list_all()) == 0
        assert len(registry.list_all(include_deleted=True)) == 1

    def test_soft_deleted_hash_not_found(self, registry: DocumentRegistry) -> None:
        registry.register("doc1", "file.pdf", "h1")
        registry.delete("doc1")
        # hash_exists should return False for deleted docs
        assert registry.hash_exists("h1") is False

    def test_hard_delete(self, registry: DocumentRegistry) -> None:
        registry.register("doc1", "file.pdf", "h1")
        registry.hard_delete("doc1")
        assert registry.get("doc1") is None
        assert len(registry.list_all(include_deleted=True)) == 0


class TestDocumentRegistryReRegister:
    def test_re_register_overwrites(self, registry: DocumentRegistry) -> None:
        registry.register("doc1", "file_v1.pdf", "h1")
        registry.register("doc1", "file_v2.pdf", "h2")

        rec = registry.get("doc1")
        assert rec is not None
        assert rec.file_name == "file_v2.pdf"
        assert rec.content_hash == "h2"


class TestDocumentRegistryContextManager:
    def test_context_manager(self, tmp_path: Path) -> None:
        db_path = tmp_path / "ctx.db"
        with DocumentRegistry(db_path=db_path) as reg:
            reg.register("d1", "f.pdf", "h1")
            assert reg.get("d1") is not None
        # After close, a new connection should still see the data
        with DocumentRegistry(db_path=db_path) as reg2:
            assert reg2.get("d1") is not None
