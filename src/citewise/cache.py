"""Content-hashed embedding cache and TTL-bounded session answer cache."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from citewise.schemas import AnswerResult

logger = logging.getLogger(__name__)

_CREATE_EMB_CACHE_SQL = """
CREATE TABLE IF NOT EXISTS embedding_cache (
    cache_key   TEXT PRIMARY KEY,
    vector_json TEXT NOT NULL,
    updated_at  REAL NOT NULL
);
"""


def _hash_text(namespace: str, text: str) -> str:
    return hashlib.sha256(f"{namespace}\x00{text}".encode()).hexdigest()


class CachedEmbeddings(Embeddings):
    """Wraps any ``Embeddings`` model with LRU memory + optional SQLite content-hash cache."""

    def __init__(
        self,
        base: Embeddings,
        *,
        namespace: str = "default",
        db_path: str | Path | None = None,
        max_memory_entries: int = 2048,
    ) -> None:
        self._base = base
        self._namespace = namespace
        self._max_memory = max(1, max_memory_entries)
        self._memory: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            path = Path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            self._conn.execute(_CREATE_EMB_CACHE_SQL)
            self._conn.commit()
        self.hits = 0
        self.misses = 0

    def _get_cached(self, key: str) -> list[float] | None:
        with self._lock:
            vec = self._memory.get(key)
            if vec is not None:
                self._memory.move_to_end(key)
                self.hits += 1
                return list(vec)
            if self._conn is not None:
                row = self._conn.execute(
                    "SELECT vector_json FROM embedding_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is not None:
                    parsed = [float(x) for x in json.loads(str(row[0]))]
                    self._put_memory(key, parsed)
                    self.hits += 1
                    return list(parsed)
            self.misses += 1
            return None

    def _put_memory(self, key: str, vec: list[float]) -> None:
        self._memory[key] = list(vec)
        self._memory.move_to_end(key)
        while len(self._memory) > self._max_memory:
            self._memory.popitem(last=False)

    def _store_batch(self, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        now = time.time()
        with self._lock:
            for key, vec in items:
                self._put_memory(key, vec)
            if self._conn is not None:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO embedding_cache (cache_key, vector_json, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    [(key, json.dumps(vec), now) for key, vec in items],
                )
                self._conn.commit()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        keys = [_hash_text(self._namespace, text) for text in texts]
        results: list[list[float] | None] = [self._get_cached(k) for k in keys]
        missing_indices = [idx for idx, val in enumerate(results) if val is None]
        if missing_indices:
            missing_texts = [texts[idx] for idx in missing_indices]
            computed = self._base.embed_documents(missing_texts)
            to_store: list[tuple[str, list[float]]] = []
            for idx, vec in zip(missing_indices, computed, strict=True):
                float_vec = [float(x) for x in vec]
                results[idx] = float_vec
                to_store.append((keys[idx], float_vec))
            self._store_batch(to_store)
        return [vec for vec in results if vec is not None]

    def embed_query(self, text: str) -> list[float]:
        key = _hash_text(self._namespace, text)
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        vec = [float(x) for x in self._base.embed_query(text)]
        self._store_batch([(key, vec)])
        return vec

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


class SessionAnswerCache:
    """Thread-safe LRU + TTL answer cache for repeated questions within a session."""

    def __init__(self, *, max_entries: int = 128, ttl_seconds: float = 1800.0) -> None:
        self._max_entries = max(1, max_entries)
        self._ttl_seconds = max(1.0, ttl_seconds)
        self._entries: OrderedDict[str, tuple[float, AnswerResult]] = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def make_key(
        question: str,
        *,
        thread_id: str = "",
        doc_filter: list[str] | None = None,
        web_fallback: bool = False,
        model_name: str = "",
        index_version: str = "",
    ) -> str:
        """Build a deterministic SHA-256 cache key scoped to question and active context."""
        payload: dict[str, Any] = {
            "q": " ".join(question.strip().lower().split()),
            "t": thread_id,
            "d": sorted(doc_filter or []),
            "w": bool(web_fallback),
            "m": model_name,
            "v": index_version,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> AnswerResult | None:
        """Return a deep copy of the cached ``AnswerResult`` if fresh, else ``None``."""
        now = time.monotonic()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            expires_at, result = item
            if now >= expires_at:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return result.model_copy(deep=True)

    def put(self, key: str, result: AnswerResult) -> None:
        """Store an answer copy with TTL and LRU eviction."""
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._entries[key] = (expires_at, result.model_copy(deep=True))
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def invalidate(self) -> None:
        """Clear all cached answers (call after document upload or deletion)."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
