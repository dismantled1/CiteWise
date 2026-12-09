"""Structure-aware text chunking with parent-child support.

Splits Documents on headings and section boundaries first, then by
character count using CHUNK_SIZE / CHUNK_OVERLAP from config.  Produces
both *child* chunks (small, for retrieval matching) and *parent* chunks
(larger section context kept for generation).
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid

from langchain_core.documents import Document

from citewise.config import Settings, get_settings

logger = logging.getLogger(__name__)

# ── Heading patterns used to detect section boundaries ───────────

_HEADING_RE = re.compile(
    r"^(?:"
    r"#{1,6}\s+"                  # markdown headings
    r"|Chapter\s+\d+"             # "Chapter 1 …"
    r"|CHAPTER\s+\d+"
    r"|\d+\.\s+[A-Z]"            # "1. Introduction"
    r"|[A-Z][A-Z ]{4,}$"         # ALL-CAPS lines (≥5 chars)
    r")",
    re.MULTILINE,
)


def _content_hash(text: str) -> str:
    """Short sha256 hex digest of chunk content."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# ───────────────────────── Section splitting ──────────────────────


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split *text* on heading-like lines.

    Returns a list of ``(heading, body)`` tuples.  The first tuple may
    have an empty heading if the text starts with body content.
    """
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped and _HEADING_RE.match(stripped):
            # Flush previous section
            body = "".join(current_lines).strip()
            if body or current_heading:
                sections.append((current_heading, body))
            current_heading = stripped
            current_lines = []
        else:
            current_lines.append(line)

    # Flush last section
    body = "".join(current_lines).strip()
    if body or current_heading:
        sections.append((current_heading, body))

    return sections


# ───────────────────────── Size-based splitting ───────────────────


def _split_text_by_size(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split *text* into overlapping windows of roughly *chunk_size* chars.

    Splits preferentially on paragraph breaks (``\\n\\n``), then on
    sentence boundaries, then on any whitespace.
    """
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    # Try paragraph-level splitting first
    paragraphs = re.split(r"\n{2,}", text)

    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # If a single paragraph exceeds chunk_size, force-split it
            if len(para) > chunk_size:
                sub_chunks = _force_split(para, chunk_size, chunk_overlap)
                chunks.extend(sub_chunks)
                current = ""
            else:
                current = para

    if current.strip():
        chunks.append(current)

    # Apply overlap: prepend tail of previous chunk
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped: list[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-chunk_overlap:]
            overlapped.append(f"{prev_tail} {chunks[i]}")
        chunks = overlapped

    return chunks


def _force_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a long text that has no convenient break points."""
    # Try splitting on sentence boundaries first
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1:
        return _split_text_by_size(
            "\n\n".join(sentences), chunk_size, chunk_overlap
        )

    # Last resort: hard split on whitespace boundaries
    words = text.split()
    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        new_len = current_len + len(word) + (1 if current_words else 0)
        if new_len > chunk_size and current_words:
            chunks.append(" ".join(current_words))
            # Keep overlap worth of words
            overlap_words: list[str] = []
            overlap_len = 0
            for w in reversed(current_words):
                if overlap_len + len(w) + 1 > chunk_overlap:
                    break
                overlap_words.insert(0, w)
                overlap_len += len(w) + 1
            current_words = [*overlap_words, word]
            current_len = sum(len(w) for w in current_words) + len(current_words) - 1
        else:
            current_words.append(word)
            current_len = new_len

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


# ───────────────────────── Public API ─────────────────────────────


def chunk_documents(
    documents: list[Document],
    settings: Settings | None = None,
) -> list[Document]:
    """Chunk a list of Documents using structure-aware splitting.

    Each output Document gets extended metadata:
    - ``chunk_index``: position within the parent document
    - ``content_hash``: short hash of the chunk text
    - ``parent_id``: ID linking child chunks back to their parent section

    Parameters
    ----------
    documents:
        Cleaned Documents from the loader/cleaner pipeline.
    settings:
        Optional Settings instance; defaults to ``get_settings()``.

    Returns
    -------
    list[Document]
        Chunked documents ready for indexing.
    """
    s = settings or get_settings()
    chunk_size = s.chunk_size
    chunk_overlap = s.chunk_overlap

    result: list[Document] = []
    global_idx = 0

    for doc in documents:
        text = doc.page_content.strip()
        if not text:
            continue

        # For tabular descriptors, don't chunk — keep as-is
        if doc.metadata.get("file_type") in ("csv", "xlsx"):
            enriched = Document(
                page_content=text,
                metadata={
                    **doc.metadata,
                    "chunk_index": str(global_idx),
                    "content_hash": _content_hash(text),
                    "parent_id": "",
                    "is_parent": "true",
                },
            )
            result.append(enriched)
            global_idx += 1
            continue

        # Split into sections by heading, then by size
        sections = _split_into_sections(text)

        for heading, body in sections:
            if not body:
                continue

            parent_id = uuid.uuid4().hex[:12]

            # Build the parent content (heading + body)
            parent_text = f"{heading}\n\n{body}".strip() if heading else body

            # Create parent chunk
            parent_meta = {
                **doc.metadata,
                "chunk_index": str(global_idx),
                "content_hash": _content_hash(parent_text),
                "parent_id": parent_id,
                "is_parent": "true",
            }
            if heading:
                parent_meta["section_title"] = heading

            result.append(
                Document(page_content=parent_text, metadata=parent_meta)
            )
            global_idx += 1

            # If the parent is already small enough, no children needed
            if len(parent_text) <= chunk_size:
                continue

            # Create child chunks from the body
            child_texts = _split_text_by_size(body, chunk_size, chunk_overlap)

            for child_text in child_texts:
                child_text = child_text.strip()
                if not child_text:
                    continue

                child_meta = {
                    **doc.metadata,
                    "chunk_index": str(global_idx),
                    "content_hash": _content_hash(child_text),
                    "parent_id": parent_id,
                    "is_parent": "false",
                }
                if heading:
                    child_meta["section_title"] = heading

                result.append(
                    Document(page_content=child_text, metadata=child_meta)
                )
                global_idx += 1

    logger.info(
        "Chunked %d documents into %d chunks (chunk_size=%d, overlap=%d)",
        len(documents),
        len(result),
        chunk_size,
        chunk_overlap,
    )
    return result
