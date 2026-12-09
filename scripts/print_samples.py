"""Print Documents and metadata for every sample file.

Usage:
    python scripts/print_samples.py
"""

from __future__ import annotations

from pathlib import Path

from citewise.ingestion.loaders import SUPPORTED_EXTENSIONS, load_file

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def main() -> None:
    sample_files = sorted(
        f for f in SAMPLES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not sample_files:
        print("No sample files found. Run: python scripts/make_samples.py")
        return

    for file_path in sample_files:
        print(f"\n{'='*70}")
        print(f"FILE: {file_path.name}")
        print(f"{'='*70}")

        docs = load_file(file_path)
        for i, doc in enumerate(docs):
            print(f"\n  --- Document {i + 1}/{len(docs)} ---")
            print(f"  Metadata: {doc.metadata}")
            preview = doc.page_content[:200]
            if len(doc.page_content) > 200:
                preview += " …"
            print(f"  Content:  {preview}")

    print(f"\n{'='*70}")
    print(f"Total: {sum(1 for _ in sample_files)} files loaded successfully.")


if __name__ == "__main__":
    main()
