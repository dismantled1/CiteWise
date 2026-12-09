"""Shared pytest fixtures for CiteWise tests."""

from __future__ import annotations

import hashlib
from typing import ClassVar

import pytest
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    """Deterministic embedding function for tests (no API calls).

    Produces 32-dimensional normalised vectors derived from SHA-256 so
    that identical texts always yield identical embeddings and similar
    texts yield *somewhat* similar vectors.
    """

    DIMENSIONS: ClassVar[int] = 32

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._hash_embed(text)

    @staticmethod
    def _hash_embed(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()  # 32 bytes
        vec = [b / 255.0 for b in digest]
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec] if norm > 0 else vec


@pytest.fixture()
def fake_embeddings() -> FakeEmbeddings:
    """Return a ``FakeEmbeddings`` instance."""
    return FakeEmbeddings()
