"""Document loaders for PDF, DOCX, TXT, CSV, XLSX.

``load_file(path)`` dispatches by file extension and returns a list of
LangChain ``Document`` objects enriched with CiteWise-specific metadata.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import chardet
import pandas as pd
import pymupdf
from docx import Document as DocxDocument
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ── Minimum text length (chars) below which a PDF page is flagged ──
_MIN_TEXT_LENGTH_FOR_OCR = 30

# ── Supported extensions ──
SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".docx", ".txt", ".csv", ".xlsx"}


# ───────────────────────── Exceptions ─────────────────────────────


class LoaderError(Exception):
    """Base exception for all loader errors."""


class UnsupportedFileTypeError(LoaderError):
    """Raised when the file extension is not supported."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Unsupported file type '{path.suffix}' for file '{path.name}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )


class EmptyFileError(LoaderError):
    """Raised when the file is empty (zero bytes)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"File is empty (0 bytes): '{path.name}'")


class CorruptFileError(LoaderError):
    """Raised when the file cannot be parsed due to corruption."""

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"Corrupt or unreadable file '{path.name}': {reason}")


# ───────────────────────── Helpers ────────────────────────────────


def _make_doc_id(path: Path) -> str:
    """Deterministic document ID from absolute path."""
    return hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]


def _base_metadata(path: Path, file_type: str) -> dict[str, str]:
    """Metadata fields common to every Document produced by a loader."""
    return {
        "doc_id": _make_doc_id(path),
        "file_name": path.name,
        "file_type": file_type,
        "source_path": str(path.resolve()),
    }


# ───────────────────────── PDF ────────────────────────────────────


def _load_pdf(path: Path, *, max_pages: int = 500) -> list[Document]:
    """Load a PDF with PyMuPDF, one Document per page (capped at *max_pages*)."""
    try:
        doc = pymupdf.open(str(path))  # type: ignore[no-untyped-call]
    except Exception as exc:
        raise CorruptFileError(path, str(exc)) from exc

    if doc.page_count == 0:
        doc.close()  # type: ignore[no-untyped-call]
        raise EmptyFileError(path)
    if doc.page_count > max_pages:
        count = doc.page_count
        doc.close()  # type: ignore[no-untyped-call]
        raise CorruptFileError(path, f"PDF exceeds maximum allowed pages ({count} > {max_pages}).")

    documents: list[Document] = []
    for page_num in range(doc.page_count):
        page = doc[page_num]
        text = page.get_text("text")  # type: ignore[no-untyped-call]

        meta = _base_metadata(path, "pdf")
        meta["page"] = str(page_num + 1)

        if len(text.strip()) < _MIN_TEXT_LENGTH_FOR_OCR:
            meta["needs_ocr"] = "true"

        documents.append(Document(page_content=text, metadata=meta))

    doc.close()  # type: ignore[no-untyped-call]
    return documents


# ───────────────────────── DOCX ───────────────────────────────────


def _load_docx(path: Path) -> list[Document]:
    """Load a DOCX preserving heading hierarchy as section_title."""
    from citewise.ingestion.uploads import InvalidUploadError, validate_zip_archive

    try:
        validate_zip_archive(path, required_member="word/document.xml")
        doc = DocxDocument(str(path))
    except InvalidUploadError as exc:
        raise CorruptFileError(path, str(exc)) from exc
    except Exception as exc:
        raise CorruptFileError(path, str(exc)) from exc

    paragraphs = doc.paragraphs
    if not paragraphs or all(p.text.strip() == "" for p in paragraphs):
        raise EmptyFileError(path)

    documents: list[Document] = []
    current_heading: str = ""
    section_paragraphs: list[str] = []

    def _flush_section(heading: str, texts: list[str]) -> None:
        content = "\n\n".join(t for t in texts if t.strip())
        if not content.strip():
            return
        meta = _base_metadata(path, "docx")
        if heading:
            meta["section_title"] = heading
        documents.append(Document(page_content=content, metadata=meta))

    for para in paragraphs:
        style_name = (para.style.name or "").lower() if para.style else ""
        is_heading = style_name.startswith("heading")

        if is_heading:
            # Flush accumulated paragraphs under the previous heading
            _flush_section(current_heading, section_paragraphs)
            current_heading = para.text.strip()
            section_paragraphs = []
        else:
            section_paragraphs.append(para.text)

    # Flush the last section
    _flush_section(current_heading, section_paragraphs)

    if not documents:
        raise EmptyFileError(path)

    return documents


# ───────────────────────── TXT ────────────────────────────────────


def _load_txt(path: Path) -> list[Document]:
    """Load a text file, detect encoding, split on double-newlines."""
    raw = path.read_bytes()
    if not raw:
        raise EmptyFileError(path)

    detected = chardet.detect(raw)
    encoding = detected.get("encoding") or "utf-8"
    try:
        text = raw.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        text = raw.decode("utf-8", errors="replace")

    # Split on blank lines (paragraph boundaries) — handle \r\n (Windows) and \n (Unix)
    # Normalise line endings first so splitting works consistently
    text_normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in text_normalised.split("\n\n") if p.strip()]

    if not paragraphs:
        raise EmptyFileError(path)

    documents: list[Document] = []
    for idx, para in enumerate(paragraphs):
        meta = _base_metadata(path, "txt")
        meta["paragraph"] = str(idx + 1)
        documents.append(Document(page_content=para, metadata=meta))

    return documents


# ──────────────────── CSV / XLSX (Tabular) ────────────────────────


def _tabular_descriptor(
    df: pd.DataFrame,
    sheet_name: str,
    path: Path,
    file_type: str,
) -> Document:
    """Build a descriptor Document for a tabular sheet."""
    col_info = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns)
    sample_rows = df.head(5).to_string(index=False)

    content = (
        f"Sheet: {sheet_name}\n"
        f"Columns ({len(df.columns)}): {col_info}\n"
        f"Rows: {len(df)}\n"
        f"Sample data:\n{sample_rows}"
    )

    meta = _base_metadata(path, file_type)
    meta["sheet"] = sheet_name
    meta["row_count"] = str(len(df))
    meta["column_count"] = str(len(df.columns))
    meta["columns"] = ",".join(df.columns.tolist())
    meta["tabular_path"] = str(path.resolve())

    return Document(page_content=content, metadata=meta)


def _load_csv(path: Path, *, max_rows: int = 200_000) -> list[Document]:
    """Load a CSV as a descriptor Document (capped at *max_rows*)."""
    try:
        df = pd.read_csv(path, nrows=max_rows + 1)
    except Exception as exc:
        raise CorruptFileError(path, str(exc)) from exc

    if df.empty:
        raise EmptyFileError(path)
    if len(df) > max_rows:
        raise CorruptFileError(path, f"CSV exceeds maximum allowed rows ({max_rows}).")

    return [_tabular_descriptor(df, path.stem, path, "csv")]


def _load_xlsx(path: Path, *, max_rows: int = 200_000) -> list[Document]:
    """Load each sheet of an XLSX as a descriptor Document with zip-bomb guard."""
    from citewise.ingestion.uploads import InvalidUploadError, validate_zip_archive

    try:
        validate_zip_archive(path, required_member="xl/workbook.xml")
        sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl", nrows=max_rows + 1)
    except InvalidUploadError as exc:
        raise CorruptFileError(path, str(exc)) from exc
    except Exception as exc:
        raise CorruptFileError(path, str(exc)) from exc

    if not sheets:
        raise EmptyFileError(path)

    documents: list[Document] = []
    for sheet_name, df in sheets.items():
        if df.empty:
            logger.warning("Skipping empty sheet '%s' in '%s'", sheet_name, path.name)
            continue
        if len(df) > max_rows:
            raise CorruptFileError(
                path, f"Sheet '{sheet_name}' exceeds maximum allowed rows ({max_rows})."
            )
        documents.append(_tabular_descriptor(df, str(sheet_name), path, "xlsx"))

    if not documents:
        raise EmptyFileError(path)

    return documents


# ───────────────────────── Dispatcher ─────────────────────────────

_LOADER_MAP: dict[str, type[None] | None] = {}  # populated below

_EXTENSION_TO_LOADER = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
    ".csv": _load_csv,
    ".xlsx": _load_xlsx,
}


def load_file(path: str | Path, *, max_bytes: int | None = None) -> list[Document]:
    """Load a file and return LangChain Documents with CiteWise metadata.

    Parameters
    ----------
    path:
        Path to a PDF, DOCX, TXT, CSV or XLSX file.
    max_bytes:
        Optional maximum file size cap in bytes (defaults to ``settings.max_upload_size_mb``).

    Returns
    -------
    list[Document]
        One or more Documents with enriched metadata.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    UnsupportedFileTypeError
        If the extension is not in SUPPORTED_EXTENSIONS.
    EmptyFileError
        If the file has no content.
    CorruptFileError
        If the file cannot be parsed or exceeds safety limits.
    """
    from citewise.config import get_settings

    settings = get_settings()
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: '{path}'")

    file_size = path.stat().st_size
    if file_size == 0:
        raise EmptyFileError(path)

    size_limit = max_bytes if max_bytes is not None else settings.max_upload_size_mb * 1024 * 1024
    if file_size > size_limit:
        limit_mb = max(1, size_limit // (1024 * 1024))
        raise CorruptFileError(path, f"File exceeds maximum allowed size of {limit_mb} MB.")

    ext = path.suffix.lower()
    if ext not in _EXTENSION_TO_LOADER:
        raise UnsupportedFileTypeError(path)

    logger.info("Loading %s file: %s", ext.upper(), path.name)
    if ext == ".pdf":
        return _load_pdf(path, max_pages=settings.max_pdf_pages)
    if ext == ".csv":
        return _load_csv(path, max_rows=settings.max_tabular_rows_load)
    if ext == ".xlsx":
        return _load_xlsx(path, max_rows=settings.max_tabular_rows_load)
    return _EXTENSION_TO_LOADER[ext](path)
