"""Print chunks for a file so you can visually inspect them.

Usage:
    python scripts/inspect_chunks.py data/samples/sample.pdf
    python scripts/inspect_chunks.py data/samples/sample.docx
    python scripts/inspect_chunks.py          # all sample files
"""

from __future__ import annotations

import sys
from pathlib import Path

from citewise.config import get_settings
from citewise.ingestion.chunkers import chunk_documents
from citewise.ingestion.cleaners import clean_documents
from citewise.ingestion.loaders import SUPPORTED_EXTENSIONS, load_file

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def inspect_file(path: Path) -> None:
    """Load, clean, chunk and print a single file."""
    settings = get_settings()

    print(f"\n{'='*72}")
    print(f"FILE: {path.name}  (chunk_size={settings.chunk_size}, "
          f"overlap={settings.chunk_overlap})")
    print(f"{'='*72}")

    # Load
    docs = load_file(path)
    print(f"  Loaded {len(docs)} raw document(s)")

    # Clean
    docs = clean_documents(docs)
    print(f"  After cleaning: {len(docs)} document(s)")

    # Chunk
    chunks = chunk_documents(docs, settings=settings)
    print(f"  Chunked into {len(chunks)} chunk(s)\n")

    parents = [c for c in chunks if c.metadata.get("is_parent") == "true"]
    children = [c for c in chunks if c.metadata.get("is_parent") == "false"]
    print(f"  Parents: {len(parents)}, Children: {len(children)}\n")

    for chunk in chunks:
        role = "PARENT" if chunk.metadata.get("is_parent") == "true" else "child"
        idx = chunk.metadata.get("chunk_index", "?")
        pid = chunk.metadata.get("parent_id", "")[:8]
        section = chunk.metadata.get("section_title", "")
        length = len(chunk.page_content)

        print(f"  [{idx}] {role}  len={length}  parent={pid}  "
              f"section={section!r}")

        # Show first 120 chars of content
        preview = chunk.page_content[:120].replace("\n", " ")
        if len(chunk.page_content) > 120:
            preview += " ..."
        print(f"       {preview}\n")


def main() -> None:
    if len(sys.argv) > 1:
        # Inspect specific file(s)
        for arg in sys.argv[1:]:
            path = Path(arg)
            if not path.exists():
                print(f"File not found: {arg}")
                continue
            inspect_file(path)
    else:
        # Inspect all sample files
        if not SAMPLES_DIR.exists():
            print("No samples directory. Run: python scripts/make_samples.py")
            return
        files = sorted(
            f for f in SAMPLES_DIR.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            print("No sample files found.")
            return
        for f in files:
            inspect_file(f)

    print(f"\n{'='*72}")
    print("Done.")


if __name__ == "__main__":
    main()
