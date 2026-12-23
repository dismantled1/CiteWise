#!/usr/bin/env python
"""Run the LangGraph workflow on sample questions.

Usage::

    python scripts/run_graph_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))

    from citewise.config import get_settings
    from citewise.graph.builder import build_graph, graph_answer
    from citewise.ingestion.indexer import Indexer
    from citewise.ingestion.registry import DocumentRegistry
    from citewise.llm import get_embeddings, get_fast_llm, get_llm
    from citewise.retrieval.bm25 import BM25Index
    from citewise.retrieval.vector_store import ChromaStore

    settings = get_settings()
    samples_dir = root / "data" / "samples"

    if not samples_dir.exists():
        print("ERROR: data/samples/ not found.")
        sys.exit(1)

    # ── Check credentials ──
    has_credentials = bool(
        settings.google_api_key
        or settings.openai_api_key
        or settings.anthropic_api_key
    )

    if has_credentials:
        print("Using live provider credentials from environment.")
        embedding_fn = get_embeddings(settings)
        llm = get_llm(settings)
        fast_llm = get_fast_llm(settings)
    else:
        print("No provider API key found in .env; using offline simulation mode.")
        from tests.conftest import FakeEmbeddings
        from tests.test_graph import FakeLLM

        embedding_fn = FakeEmbeddings()
        llm = FakeLLM(
            relevant_flags=[True, True, True],
            answer_text="Based on the retrieved context, this is the answer [1].",
        )
        fast_llm = llm

    print("Initialising stores and indexing samples ...")
    chroma = ChromaStore(embedding_fn=embedding_fn, settings=settings)
    bm25 = BM25Index(settings=settings)
    registry = DocumentRegistry()
    indexer = Indexer(chroma, bm25, registry)

    for f in sorted(samples_dir.iterdir()):
        if f.suffix.lower() in {".pdf", ".docx", ".txt", ".csv", ".xlsx"}:
            n = indexer.index_file(f)
            print(f"  {f.name} -> {n} chunks")

    app = build_graph(
        chroma_store=chroma,
        llm=llm,
        fast_llm=fast_llm,
        settings=settings,
        bm25_index=bm25,
    )

    test_questions = [
        "What is the largest planet in the Solar System?",
        "Who created Python and when was it released?",
        "What is the chemical formula for water?",
    ]

    print("\n" + "=" * 60)
    print("LANGGRAPH WORKFLOW DEMO")
    print("=" * 60)

    for q in test_questions:
        print(f"\nQuestion: {q}")
        res = graph_answer(
            q, app=app, chroma_store=chroma,
            llm=llm, fast_llm=fast_llm, settings=settings, bm25_index=bm25,
        )
        print(f"Answer: {res.answer}")
        print(f"Confidence: {res.confidence:.2f}")
        print(f"Trace: {' -> '.join(res.trace)}")
        print(f"Citations count: {len(res.citations)}")
        for c in res.citations:
            page_info = f", page {c.page}" if c.page else ""
            print(f"  - {c.source_file}{page_info}: {c.snippet[:80]}...")

    registry.close()
    print("\nDemo completed.")


if __name__ == "__main__":
    main()
