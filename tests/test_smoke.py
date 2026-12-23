"""Smoke tests: package imports and settings load."""

from __future__ import annotations


def test_package_imports() -> None:
    """Core package modules should be importable."""
    import citewise
    import citewise.config
    import citewise.llm
    import citewise.logging_setup
    import citewise.schemas

    assert citewise.__version__ == "0.1.0"


def test_settings_load() -> None:
    """Settings should load defaults without a .env file."""
    from citewise.config import get_settings

    s = get_settings()
    assert s.chunk_size == 900
    assert s.chunk_overlap == 120
    assert s.top_k_candidates == 25
    assert s.top_k_final == 5
    assert s.min_relevant_docs == 2
    assert s.max_retrieval_retries == 2
    assert s.max_generation_retries == 2
    assert s.web_fallback_enabled is True
    assert s.rerank_min_score is None
    assert s.local_rerank_min_score == -6.33
    assert s.effective_rerank_min_score == -6.33
    assert s.use_hybrid is True
    assert s.use_reranker is True
    assert s.use_parent_child is True
    assert s.llm_provider == "google"
    assert s.embedding_provider == "google"


def test_schemas_instantiation() -> None:
    """Pydantic models should instantiate with valid data."""
    from citewise.schemas import AnswerResult, Chunk, Citation

    chunk = Chunk(content="test text", source_file="doc.pdf", page=1, chunk_index=0)
    assert chunk.source_file == "doc.pdf"

    citation = Citation(source_file="doc.pdf", page=1, snippet="test text")
    assert citation.is_web is False

    result = AnswerResult(
        question="What is X?",
        answer="X is Y.",
        citations=[citation],
        confidence=0.95,
    )
    assert len(result.citations) == 1
    assert result.used_web is False
    assert result.trace == []
