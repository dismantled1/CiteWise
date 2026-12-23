"""SQLite-backed document registry for tracking ingested files.

Stores metadata about each ingested document: ID, file name, content
hash, ingestion status, chunk count, and upload timestamp.  Used to
detect duplicates (same content hash) and to track pipeline state.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from citewise.config import get_settings

logger = logging.getLogger(__name__)


class DocStatus(StrEnum):
    """Document lifecycle status."""

    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"
    DELETED = "deleted"


class DocRecord(BaseModel):
    """Pydantic model for a row in the document registry."""

    doc_id: str = Field(description="Deterministic ID from file path")
    file_name: str
    display_name: str = Field(default="", description="Original user-facing filename")
    content_hash: str = Field(description="SHA-256 hex digest of file bytes")
    status: DocStatus = Field(default=DocStatus.PENDING)
    chunk_count: int = Field(default=0)
    source_path: str = Field(default="", description="Absolute source file path on disk")
    upload_time: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_time: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    file_name    TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',
    chunk_count  INTEGER NOT NULL DEFAULT 0,
    source_path  TEXT NOT NULL DEFAULT '',
    upload_time  TEXT NOT NULL,
    updated_time TEXT NOT NULL
);
"""

_CREATE_HASH_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_documents_content_hash
ON documents (content_hash);
"""


def file_content_hash(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


class DocumentRegistry:
    """SQLite-backed registry of ingested documents.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Created automatically.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            settings = get_settings()
            db_path = settings.sqlite_db_path
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        """Create the documents table if it does not exist, migrating columns if needed."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(_CREATE_TABLE_SQL)
            cur.execute(_CREATE_HASH_INDEX_SQL)
            cols = {r[1] for r in cur.execute("PRAGMA table_info(documents)").fetchall()}
            if "source_path" not in cols:
                cur.execute("ALTER TABLE documents ADD COLUMN source_path TEXT NOT NULL DEFAULT ''")
            if "display_name" not in cols:
                cur.execute(
                    "ALTER TABLE documents ADD COLUMN display_name TEXT NOT NULL DEFAULT ''"
                )
            self._conn.commit()

    # ── Queries ────────────────────────────────────────────────────

    def hash_exists(self, content_hash: str) -> bool:
        """Check whether a file with this content hash is already registered."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT 1 FROM documents WHERE content_hash = ? AND status != ? LIMIT 1",
                (content_hash, DocStatus.DELETED.value),
            )
            return cur.fetchone() is not None

    def get(self, doc_id: str) -> DocRecord | None:
        """Retrieve a single document record by ID, or ``None``."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
            row = cur.fetchone()
        if row is None:
            return None
        return DocRecord(**dict(row))

    def list_all(self, *, include_deleted: bool = False) -> list[DocRecord]:
        """Return all document records."""
        with self._lock:
            cur = self._conn.cursor()
            if include_deleted:
                cur.execute("SELECT * FROM documents ORDER BY upload_time DESC")
            else:
                cur.execute(
                    "SELECT * FROM documents WHERE status != ? ORDER BY upload_time DESC",
                    (DocStatus.DELETED.value,),
                )
            rows = cur.fetchall()
        return [DocRecord(**dict(row)) for row in rows]

    # ── Mutations ─────────────────────────────────────────────────

    def register(
        self,
        doc_id: str,
        file_name: str,
        content_hash: str,
        source_path: str = "",
        display_name: str = "",
    ) -> DocRecord:
        """Register a new document.  Returns the created record."""
        now = datetime.now(UTC).isoformat()
        record = DocRecord(
            doc_id=doc_id,
            file_name=file_name,
            display_name=display_name or file_name,
            content_hash=content_hash,
            status=DocStatus.PENDING,
            chunk_count=0,
            source_path=source_path,
            upload_time=now,
            updated_time=now,
        )
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO documents
                    (doc_id, file_name, display_name, content_hash, status, chunk_count,
                     source_path, upload_time, updated_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.doc_id,
                    record.file_name,
                    record.display_name,
                    record.content_hash,
                    record.status.value,
                    record.chunk_count,
                    record.source_path,
                    record.upload_time,
                    record.updated_time,
                ),
            )
            self._conn.commit()
        logger.info("Registered document %s (%s)", doc_id, file_name)
        return record

    def update_status(
        self,
        doc_id: str,
        status: DocStatus,
        chunk_count: int | None = None,
    ) -> None:
        """Update the status (and optionally chunk count) of a document."""
        now = datetime.now(UTC).isoformat()
        with self._lock:
            if chunk_count is not None:
                self._conn.execute(
                    """
                    UPDATE documents
                    SET status = ?, chunk_count = ?, updated_time = ?
                    WHERE doc_id = ?
                    """,
                    (status.value, chunk_count, now, doc_id),
                )
            else:
                self._conn.execute(
                    "UPDATE documents SET status = ?, updated_time = ? WHERE doc_id = ?",
                    (status.value, now, doc_id),
                )
            self._conn.commit()

    def delete(self, doc_id: str) -> None:
        """Soft-delete a document by marking it as DELETED."""
        self.update_status(doc_id, DocStatus.DELETED)
        logger.info("Soft-deleted document %s", doc_id)

    def hard_delete(self, doc_id: str) -> None:
        """Permanently remove a document record from the database."""
        with self._lock:
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.commit()
        logger.info("Hard-deleted document %s", doc_id)

    # ── Lifecycle ─────────────────────────────────────────────────

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> DocumentRegistry:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
