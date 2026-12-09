#!/usr/bin/env python
"""Index all sample files and run search queries.

Usage::

    python scripts/search_demo.py

Requires a valid ``.env`` with embedding provider credentials.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    # Ensure the project root is on sys.path
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "src"))

    from citewise.config import get_settings
    from citewise.ingestion.indexer import Indexer
    from citewise.ingestion.registry import DocumentRegistry
    from citewise.llm import get_embeddings
    from citewise.retrieval.bm25 import BM25Index
    from citewise.retrieval.vector_store import ChromaStore

    settings = get_settings()
    samples_dir = root / "data" / "samples"

    if not samples_dir.exists():
        print(
            "ERROR: data/samples/ not found. "
            "Run `python scripts/make_samples.py` first.",
        )
        sys.exit(1)

    # ── Bootstrap stores ──
    print("Initialising stores …")
    embedding_fn = get_embeddings(settings)
    chroma = ChromaStore(embedding_fn=embedding_fn, settings=settings)
    bm25 = BM25Index(settings=settings)
    registry = DocumentRegistry()
    indexer = Indexer(chroma, bm25, registry)

    # ── Index every sample file ──
    sample_files = sorted(samples_dir.iterdir())
    print(f"\nFound {len(sample_files)} sample files:")
    for f in sample_files:
        print(f"  - {f.name}")

    total_chunks = 0
    for f in sample_files:
        try:
            n = indexer.index_file(f)
            print(f"  OK {f.name} -> {n} chunks")
            total_chunks += n
        except Exception as exc:
            print(f"  FAIL {f.name} -> ERROR: {exc}")

    print(f"\nTotal: {total_chunks} chunks indexed")
    print(f"ChromaDB count: {chroma.count()}")
    print(f"BM25 count:     {bm25.count()}")

    # ── Run sample queries ──
    queries = [
        "What is photosynthesis?",
        "Which planet is the largest?",
        "Tell me about machine learning",
        "population data",
    ]

    print("\n" + "=" * 60)
    print("SEARCH RESULTS")
    print("=" * 60)

    for query in queries:
        print(f"\n-- Query: {query!r} --")

        print("  [ChromaDB]")
        vec_results = chroma.similarity_search(query, k=3)
        if not vec_results:
            print("    (no results)")
        for doc, score in vec_results:
            snippet = doc.page_content[:100].replace("\n", " ")
            fname = doc.metadata.get("file_name", "?")
            print(f"    score={score:.4f}  file={fname}")
            print(f"      {snippet}...")

        print("  [BM25]")
        bm25_results = bm25.search(query, k=3)
        if not bm25_results:
            print("    (no results)")
        for doc, score in bm25_results:
            snippet = doc.page_content[:100].replace("\n", " ")
            fname = doc.metadata.get("file_name", "?")
            print(f"    score={score:.4f}  file={fname}")
            print(f"      {snippet}...")

    registry.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
