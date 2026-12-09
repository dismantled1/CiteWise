"""Text cleaning and normalisation utilities.

Applied to LangChain Documents between loading and chunking to produce
cleaner text for embedding and retrieval.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ───────────────────────── Individual cleaners ────────────────────


def normalise_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs to a single space; trim lines."""
    # Replace tabs with spaces
    text = text.replace("\t", " ")
    # Collapse multiple spaces to one
    text = re.sub(r" {2,}", " ", text)
    # Trim each line
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines)


def fix_hyphenated_line_breaks(text: str) -> str:
    """Rejoin words split by a hyphen at a line break.

    Handles patterns like ``approxi-\\nmately`` → ``approximately``.
    Only joins when the next line starts with a lowercase letter
    (to avoid mangling bullet lists or proper nouns).
    """
    return re.sub(r"(\w)-\n([a-z])", r"\1\2", text)


def _find_repeated_lines(
    documents: list[Document],
    *,
    min_occurrences: int = 2,
    max_line_len: int = 200,
) -> set[str]:
    """Identify lines that repeat across multiple pages (headers/footers).

    Only short lines (up to *max_line_len* chars) are considered
    candidates.  Lines appearing in at least *min_occurrences* distinct
    documents are returned.
    """
    counter: Counter[str] = Counter()

    for doc in documents:
        seen_in_doc: set[str] = set()
        for line in doc.page_content.splitlines():
            stripped = line.strip()
            if not stripped or len(stripped) > max_line_len:
                continue
            if stripped not in seen_in_doc:
                seen_in_doc.add(stripped)
                counter[stripped] += 1

    threshold = max(min_occurrences, len(documents) // 2) if len(documents) > 3 else min_occurrences
    return {line for line, count in counter.items() if count >= threshold}


def remove_repeated_headers_footers(documents: list[Document]) -> list[Document]:
    """Remove lines that appear on many pages (likely headers/footers).

    Modifies documents in-place and returns the same list.
    Requires at least 3 documents to avoid false positives.
    """
    if len(documents) < 3:
        return documents

    repeated = _find_repeated_lines(documents)
    if not repeated:
        return documents

    logger.debug("Removing %d repeated header/footer lines", len(repeated))

    for doc in documents:
        lines = doc.page_content.splitlines()
        cleaned = [line for line in lines if line.strip() not in repeated]
        doc.page_content = "\n".join(cleaned)

    return documents


def drop_empty_documents(documents: list[Document]) -> list[Document]:
    """Remove documents whose content is empty or whitespace-only."""
    return [d for d in documents if d.page_content.strip()]


# ───────────────────────── Pipeline ───────────────────────────────


def clean_documents(documents: list[Document]) -> list[Document]:
    """Run the full cleaning pipeline on a list of Documents.

    Steps (in order):
    1. Fix hyphenated line breaks
    2. Normalise whitespace
    3. Remove repeated headers/footers across pages
    4. Drop empty documents

    Returns
    -------
    list[Document]
        The cleaned documents (modified in-place where possible).
    """
    for doc in documents:
        doc.page_content = fix_hyphenated_line_breaks(doc.page_content)
        doc.page_content = normalise_whitespace(doc.page_content)

    documents = remove_repeated_headers_footers(documents)
    documents = drop_empty_documents(documents)

    return documents
