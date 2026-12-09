"""Quick smoke test: one LLM call + one embeddings call using .env settings.

Usage:
    # Activate your venv first, then:
    python scripts/smoke_llm.py
"""

from __future__ import annotations

from citewise.llm import get_embeddings, get_llm
from citewise.logging_setup import setup_logging

setup_logging()


def main() -> None:
    print("Loading LLM and embeddings from env config …")

    llm = get_llm()
    print(f"LLM: {llm!r}")

    response = llm.invoke("Reply with exactly three words: CiteWise works correctly.")
    print(f"LLM response: {response.content!r}")

    embeddings = get_embeddings()
    print(f"\nEmbeddings: {embeddings!r}")

    vec = embeddings.embed_query("hello citewise")
    print(f"Embedding dim: {len(vec)}, first 5 values: {vec[:5]}")

    print("\n✓ Smoke test passed.")


if __name__ == "__main__":
    main()
