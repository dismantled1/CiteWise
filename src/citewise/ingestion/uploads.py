"""Shared safe filename validation, content sniffing, zip-bomb checks, and upload parsing."""

from __future__ import annotations

import hashlib
import io
import re
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import unquote

from langchain_core.documents import Document

from citewise.ingestion.loaders import SUPPORTED_EXTENSIONS, LoaderError, load_file

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_STEM_LENGTH = 120
DEFAULT_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_ZIP_ENTRIES = 1000
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_ZIP_RATIO = 100.0
ALLOWED_EXTENSIONS_LABEL = ", ".join(
    ext.lstrip(".").upper() for ext in sorted(SUPPORTED_EXTENSIONS)
)


class InvalidUploadError(ValueError):
    """Raised when an uploaded filename, destination, or payload is invalid."""


class UnsupportedUploadTypeError(InvalidUploadError):
    """Raised when an uploaded file extension is not in ``SUPPORTED_EXTENSIONS``."""


def escape_markdown_text(text: str) -> str:
    """Escape Markdown link/formatting metacharacters in untrusted filenames or titles."""
    escaped = text
    for ch in ("\\", "[", "]", "(", ")", "<", ">", "`", "*"):
        escaped = escaped.replace(ch, f"\\{ch}")
    return escaped


def _decode_iteratively(raw: str, max_passes: int = 3) -> list[str]:
    """Return raw text plus up to *max_passes* iterative URL-decoded variants."""
    variants = [raw]
    current = raw
    for _ in range(max_passes):
        nxt = unquote(current)
        if nxt == current:
            break
        variants.append(nxt)
        current = nxt
    return variants


def validate_and_sanitize_filename(raw_name: str | None) -> tuple[str, str, str]:
    """Validate an uploaded filename against traversal and extension allow-list.

    Checks raw and iteratively percent-decoded forms to block ``%00``, ``%2e%2e``,
    and double-encoded ``%252e%252e`` bypass attempts.

    Returns ``(safe_name, display_name, ext)``.
    """
    if not raw_name:
        raise InvalidUploadError("Invalid filename.")

    for candidate in _decode_iteratively(raw_name):
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
            raise InvalidUploadError("Invalid filename.")
        parts = candidate.replace("\\", "/").split("/")
        if ".." in parts:
            raise InvalidUploadError("Invalid filename: path traversal segments are not allowed.")

    normalized = raw_name.replace("\\", "/")
    parts = normalized.split("/")
    base = parts[-1].strip()
    if not base or base in (".", "..") or ":" in base:
        raise InvalidUploadError("Invalid filename.")

    ext = Path(base).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedUploadTypeError(
            f"Unsupported file type '{ext or 'none'}'. Allowed types: {ALLOWED_EXTENSIONS_LABEL}."
        )

    raw_stem = Path(base).stem
    safe_stem = SAFE_FILENAME_RE.sub("_", raw_stem).strip("._-") or "document"
    safe_stem = safe_stem[:MAX_STEM_LENGTH]
    safe_name = f"{safe_stem}{ext}"
    display_name = base.strip()[: MAX_STEM_LENGTH + len(ext)]
    return safe_name, display_name, ext


def validate_zip_archive(
    raw_bytes: bytes | Path,
    *,
    required_member: str | None = None,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
    max_ratio: float = MAX_ZIP_RATIO,
) -> None:
    """Reject zip bombs, traversal member names, and malformed OOXML archives."""
    source: io.BytesIO | Path = io.BytesIO(raw_bytes) if isinstance(raw_bytes, bytes) else raw_bytes
    try:
        with zipfile.ZipFile(source, "r") as zf:
            infos = zf.infolist()
            if not infos:
                raise InvalidUploadError("Archive file is empty.")
            if len(infos) > max_entries:
                raise InvalidUploadError(
                    f"Archive contains too many entries ({len(infos)} > {max_entries})."
                )
            names: set[str] = set()
            total_uncompressed = 0
            total_compressed = 0
            for info in infos:
                member = info.filename.replace("\\", "/")
                if member.startswith("/") or ".." in member.split("/"):
                    raise InvalidUploadError("Archive contains unsafe member path.")
                names.add(member)
                total_uncompressed += max(0, info.file_size)
                total_compressed += max(0, info.compress_size)
                if total_uncompressed > max_uncompressed_bytes:
                    raise InvalidUploadError(
                        "Archive uncompressed size exceeds safety limit (possible zip bomb)."
                    )
                if info.compress_size > 0 and (info.file_size / info.compress_size) > max_ratio:
                    raise InvalidUploadError(
                        "Archive compression ratio exceeds safety limit (possible zip bomb)."
                    )
                elif info.compress_size == 0 and info.file_size > 1024 * 1024:
                    raise InvalidUploadError("Archive contains suspicious uncompressed entry.")
            if total_compressed > 0 and (total_uncompressed / total_compressed) > max_ratio:
                raise InvalidUploadError(
                    "Archive overall compression ratio exceeds safety limit (possible zip bomb)."
                )
            if required_member and required_member not in names:
                raise InvalidUploadError(
                    "File content does not match expected OOXML format "
                    f"(missing {required_member})."
                )
    except InvalidUploadError:
        raise
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise InvalidUploadError(f"Corrupt or invalid archive: {exc}") from exc


def sniff_and_verify_file_content(ext: str, raw_bytes: bytes) -> None:
    """Verify file magic bytes and archive structure match *ext*."""
    lower_ext = ext.lower()
    if lower_ext == ".pdf":
        if not raw_bytes.lstrip()[:1024].startswith(b"%PDF-"):
            raise InvalidUploadError(
                "File content does not match PDF format (%PDF- header missing)."
            )
        return
    if lower_ext == ".docx":
        if not raw_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
            raise InvalidUploadError("File content does not match DOCX ZIP format.")
        validate_zip_archive(raw_bytes, required_member="word/document.xml")
        return
    if lower_ext == ".xlsx":
        if not raw_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
            raise InvalidUploadError("File content does not match XLSX ZIP format.")
        validate_zip_archive(raw_bytes, required_member="xl/workbook.xml")
        return
    if lower_ext in (".txt", ".csv"):
        if b"\x00" in raw_bytes[:8192]:
            raise InvalidUploadError(
                "Binary content detected; file does not appear to be valid "
                f"{lower_ext.upper()} text."
            )
        return


def resolve_safe_upload_path(
    upload_dir: Path,
    safe_name: str,
    raw_bytes: bytes = b"",
) -> tuple[Path, bool]:
    """Build a collision-free path strictly inside *upload_dir*.

    Returns ``(destination_path, existed_before)``.
    """
    upload_root = upload_dir.resolve()
    upload_root.mkdir(parents=True, exist_ok=True)
    candidate = (upload_root / safe_name).resolve()
    if not candidate.is_relative_to(upload_root):
        raise InvalidUploadError("Invalid upload destination path.")

    if raw_bytes and candidate.exists():
        existing_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
        incoming_hash = hashlib.sha256(raw_bytes).hexdigest()
        if existing_hash != incoming_hash:
            stem = candidate.stem[: MAX_STEM_LENGTH - 9]
            suffix = candidate.suffix
            candidate = (upload_root / f"{stem}_{incoming_hash[:8]}{suffix}").resolve()
            if not candidate.is_relative_to(upload_root):
                raise InvalidUploadError("Invalid upload destination path.")

    return candidate, candidate.exists()


def validate_upload_bytes(
    safe_name: str,
    raw_bytes: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> list[Document]:
    """Validate size, magic bytes, zip-bomb guards, and parseability before saving."""
    if len(raw_bytes) == 0:
        raise InvalidUploadError("Uploaded file is empty (0 bytes).")
    if len(raw_bytes) > max_bytes:
        limit_mb = max(1, max_bytes // (1024 * 1024))
        raise InvalidUploadError(f"File exceeds maximum allowed size of {limit_mb} MB.")

    ext = Path(safe_name).suffix.lower()
    sniff_and_verify_file_content(ext, raw_bytes)

    with tempfile.TemporaryDirectory(
        prefix="citewise_val_",
        ignore_cleanup_errors=True,
    ) as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(raw_bytes)
        try:
            return load_file(tmp_path, max_bytes=max_bytes)
        except LoaderError as exc:
            raise InvalidUploadError(f"Could not read file: {exc}") from exc
