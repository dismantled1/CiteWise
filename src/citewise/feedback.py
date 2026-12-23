"""SQLite-backed storage for user answer feedback (thumbs up / down)."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from citewise.config import get_settings

logger = logging.getLogger(__name__)

_CREATE_FEEDBACK_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id  TEXT UNIQUE NOT NULL,
    thread_id   TEXT NOT NULL,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    trace_json  TEXT NOT NULL,
    rating      TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    created_at  TEXT NOT NULL
);
"""


class FeedbackRecord(BaseModel):
    """Pydantic model for a persisted feedback entry."""

    message_id: str
    thread_id: str
    question: str
    answer: str
    trace: list[str] = Field(default_factory=list)
    rating: Literal["up", "down"]
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class FeedbackStore:
    """Thread-safe SQLite store for user thumbs-up / thumbs-down feedback."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            db_path = get_settings().sqlite_db_path
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute(_CREATE_FEEDBACK_TABLE_SQL)
            self._conn.commit()

    def save_feedback(
        self,
        message_id: str,
        thread_id: str,
        question: str,
        answer: str,
        trace: list[str],
        rating: Literal["up", "down"],
    ) -> FeedbackRecord:
        """Insert or update thumbs-up / thumbs-down feedback for a message."""
        now = datetime.now(UTC).isoformat()
        trace_json = json.dumps(trace)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO feedback
                    (message_id, thread_id, question, answer, trace_json, rating, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    thread_id  = excluded.thread_id,
                    question   = excluded.question,
                    answer     = excluded.answer,
                    trace_json = excluded.trace_json,
                    rating     = excluded.rating,
                    created_at = excluded.created_at
                """,
                (message_id, thread_id, question, answer, trace_json, rating, now),
            )
            self._conn.commit()
        logger.info("Saved %s feedback for message_id=%s", rating, message_id)
        return FeedbackRecord(
            message_id=message_id,
            thread_id=thread_id,
            question=question,
            answer=answer,
            trace=trace,
            rating=rating,
            created_at=now,
        )

    def get_feedback(self, message_id: str) -> FeedbackRecord | None:
        """Fetch saved feedback for a given message ID, if any."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM feedback WHERE message_id = ?",
                (message_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def list_feedback(self, limit: int = 100) -> list[FeedbackRecord]:
        """List recent feedback records newest-first."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            rows = cur.fetchall()
        return [self._row_to_record(r) for r in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> FeedbackRecord:
        d = dict(row)
        raw_trace = d.pop("trace_json", "[]")
        d["trace"] = json.loads(raw_trace) if raw_trace else []
        d.pop("id", None)
        return FeedbackRecord(**d)

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> FeedbackStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
