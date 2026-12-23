"""Read-only DuckDB engine for tabular (CSV/XLSX) files.

Loads each registered sheet into an immutable, LRU-bounded cached read-only
DuckDB snapshot keyed by ``(doc_id, path, content_hash, file_size, mtime_ns)``
so concurrent sessions never mutate each other's tables and deleted files are
evicted cleanly from disk.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pandas as pd
from pydantic import BaseModel, Field

from citewise.config import Settings, get_settings
from citewise.retrieval.sql_validator import (
    SQLValidationError,
    TabularError,
    escape_sql_literal,
    sanitize_table_name,
    validate_sql,
)

if TYPE_CHECKING:
    from citewise.ingestion.registry import DocumentRegistry
    from citewise.retrieval.bm25 import BM25Index
    from citewise.retrieval.vector_store import ChromaStore

logger = logging.getLogger(__name__)

__all__ = [
    "SQLExecutionError",
    "SQLValidationError",
    "TableSchema",
    "TabularEngine",
    "TabularError",
    "TabularExecutionResult",
    "TabularSnapshot",
    "escape_sql_literal",
    "sanitize_table_name",
    "validate_sql",
]


class SQLExecutionError(TabularError):
    """Raised when DuckDB fails to execute a validated query (or times out)."""

    def __init__(self, message: str, *, timed_out: bool = False) -> None:
        super().__init__(message)
        self.timed_out = timed_out


class TableSchema(BaseModel):
    """Schema metadata and sample rows for one loaded DuckDB table."""

    table_name: str
    source_file: str
    sheet_name: str
    source_path: str = ""
    columns: list[str] = Field(default_factory=list)
    column_types: dict[str, str] = Field(default_factory=dict)
    row_count: int = 0
    sample_rows_text: str = ""


class TabularExecutionResult(BaseModel):
    """Result returned from executing a validated read-only DuckDB SELECT."""

    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    tables_used: list[str] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)
    sheet_names: list[str] = Field(default_factory=list)

    def format_as_table(self, max_display_rows: int = 30) -> str:
        """Render the query result as a plain-text aligned table."""
        if not self.columns:
            return "(no columns)"
        if not self.rows:
            return "(0 rows)"

        display = self.rows[:max_display_rows]
        df = pd.DataFrame(display, columns=self.columns)
        text = str(df.to_string(index=False))
        if len(self.rows) > max_display_rows:
            text += f"\n... ({len(self.rows) - max_display_rows} more rows omitted)"
        return text


class TabularSnapshot:
    """Immutable read-only view over a specific set of tabular schemas."""

    def __init__(
        self,
        schemas: dict[str, TableSchema],
        db_path: Path,
        settings: Settings,
        *,
        doc_ids: frozenset[str] = frozenset(),
    ) -> None:
        self._schemas = dict(schemas)
        self._db_path = db_path
        self._settings = settings
        self.doc_ids = doc_ids

    @property
    def table_names(self) -> list[str]:
        return sorted(self._schemas.keys())

    @property
    def schemas(self) -> dict[str, TableSchema]:
        return dict(self._schemas)

    def has_tables(self) -> bool:
        return bool(self._schemas)

    def format_schemas_for_prompt(self, *, wrap_untrusted: bool = True) -> str:
        """Render snapshot table schemas and sample rows for SQL generation."""
        return _format_schemas(self._schemas, wrap_untrusted=wrap_untrusted)

    def validate(self, sql: str) -> tuple[str, list[str]]:
        """Validate *sql* against this snapshot's locked read-only DuckDB connection."""
        ro_conn = _open_readonly_conn(self._db_path)
        try:
            return validate_sql(
                sql,
                set(self._schemas.keys()),
                conn=ro_conn,
                max_rows=self._settings.tabular_max_rows,
            )
        finally:
            ro_conn.close()

    def execute_query(self, sql: str) -> TabularExecutionResult:
        """Validate and execute *sql* on a locked read-only DuckDB connection with timeout."""
        return _execute_on_readonly_db(
            db_path=self._db_path,
            schemas=self._schemas,
            sql=sql,
            max_rows=self._settings.tabular_max_rows,
            timeout_s=float(self._settings.tabular_timeout),
        )


def _format_schemas(schemas: dict[str, TableSchema], *, wrap_untrusted: bool = True) -> str:
    """Format table schema dict into prompt text with untrusted-content sanitization."""
    from citewise.graph.prompts import (
        UNTRUSTED_TABULAR_PREFIX,
        UNTRUSTED_TABULAR_SUFFIX,
        sanitize_untrusted_text,
    )

    if not schemas:
        return "No tabular tables are available."

    blocks: list[str] = []
    for table_name in sorted(schemas.keys()):
        sc = schemas[table_name]
        cols = "\n".join(
            f"  - {sanitize_untrusted_text(c)}: {sc.column_types.get(c, 'VARCHAR')}"
            for c in sc.columns
        )
        blocks.append(
            f"Table: {sanitize_untrusted_text(sc.table_name)} "
            f"(source file: {sanitize_untrusted_text(sc.source_file)}, "
            f"sheet: {sanitize_untrusted_text(sc.sheet_name)}, rows: {sc.row_count})\n"
            f"Columns:\n{cols}\n"
            f"Sample rows:\n{sanitize_untrusted_text(sc.sample_rows_text)}"
        )

    raw = "\n\n".join(blocks)
    if wrap_untrusted:
        return UNTRUSTED_TABULAR_PREFIX + raw + UNTRUSTED_TABULAR_SUFFIX
    return raw


def _open_readonly_conn(db_path: Path) -> duckdb.DuckDBPyConnection:
    """Open a locked read-only DuckDB connection with external access disabled."""
    ro_conn = duckdb.connect(
        str(db_path),
        read_only=True,
        config={"enable_external_access": False},
    )
    ro_conn.execute("SET lock_configuration = true;")
    return ro_conn


def _execute_on_readonly_db(
    *,
    db_path: Path,
    schemas: dict[str, TableSchema],
    sql: str,
    max_rows: int,
    timeout_s: float,
) -> TabularExecutionResult:
    """Validate and execute SQL against *db_path* strictly read-only with timeout."""
    ro_conn = _open_readonly_conn(db_path)
    timer: threading.Timer | None = None
    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        with contextlib.suppress(Exception):
            ro_conn.interrupt()

    try:
        clean_sql, tables_used = validate_sql(
            sql,
            set(schemas.keys()),
            conn=ro_conn,
            max_rows=max_rows,
        )
        timer = threading.Timer(timeout_s, _on_timeout)
        timer.daemon = True
        timer.start()

        cursor = ro_conn.execute(clean_sql)
        raw_rows = cursor.fetchmany(max_rows + 1)
        if len(raw_rows) > max_rows:
            raise SQLValidationError(
                f"Query returned more than the allowed row limit ({max_rows})."
            )
        col_names = [str(desc[0]) for desc in (cursor.description or [])]
    except SQLValidationError:
        raise
    except duckdb.InterruptException as exc:
        raise SQLExecutionError(
            f"Tabular query exceeded {timeout_s:.0f}s timeout.",
            timed_out=True,
        ) from exc
    except duckdb.Error as exc:
        if timed_out.is_set():
            raise SQLExecutionError(
                f"Tabular query exceeded {timeout_s:.0f}s timeout.",
                timed_out=True,
            ) from exc
        raise SQLExecutionError(f"DuckDB execution error: {exc}") from exc
    finally:
        if timer is not None:
            timer.cancel()
        ro_conn.close()

    rows = [dict(zip(col_names, row, strict=True)) for row in raw_rows]
    source_files = list(dict.fromkeys(schemas[t].source_file for t in tables_used))
    sheet_names = list(dict.fromkeys(schemas[t].sheet_name for t in tables_used))

    return TabularExecutionResult(
        sql=clean_sql,
        columns=col_names,
        rows=rows,
        row_count=len(rows),
        tables_used=tables_used,
        source_files=source_files,
        sheet_names=sheet_names,
    )


def _load_file_into_conn(
    conn: duckdb.DuckDBPyConnection,
    path: Path,
    schemas: dict[str, TableSchema],
) -> None:
    """Load non-empty CSV/XLSX sheets from *path* into *conn* and update *schemas*."""
    file_path = path.resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Tabular file not found: {file_path}")

    ext = file_path.suffix.lower()
    settings = get_settings()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    max_rows = settings.max_tabular_rows_load
    if file_path.stat().st_size > max_bytes:
        raise TabularError(
            f"Tabular file exceeds maximum allowed size of {settings.max_upload_size_mb} MB."
        )
    items: list[tuple[str, pd.DataFrame]]
    if ext == ".csv":
        df = pd.read_csv(file_path, nrows=max_rows + 1)
        if len(df) > max_rows:
            raise TabularError(f"CSV exceeds maximum allowed rows ({max_rows}).")
        items = [(file_path.stem, df)]
    elif ext == ".xlsx":
        from citewise.ingestion.uploads import InvalidUploadError, validate_zip_archive

        try:
            validate_zip_archive(file_path, required_member="xl/workbook.xml")
        except InvalidUploadError as exc:
            raise TabularError(str(exc)) from exc
        raw_sheets = pd.read_excel(
            file_path, sheet_name=None, engine="openpyxl", nrows=max_rows + 1
        )
        for name, df in raw_sheets.items():
            if len(df) > max_rows:
                raise TabularError(f"Sheet '{name}' exceeds maximum allowed rows ({max_rows}).")
        items = [(str(name), df) for name, df in raw_sheets.items()]
    else:
        raise TabularError(f"Unsupported tabular file extension: {ext!r}")

    for sheet_name, df in items:
        if df.empty:
            continue
        safe_name = sanitize_table_name(
            sheet_name,
            file_stem=file_path.stem,
            existing_tables=set(schemas.keys()),
        )
        view_name = "_citewise_stage_df"
        conn.register(view_name, df)
        try:
            conn.execute(f'CREATE OR REPLACE TABLE "{safe_name}" AS SELECT * FROM {view_name}')
        finally:
            conn.unregister(view_name)

        desc_rows = conn.execute(f'DESCRIBE "{safe_name}"').fetchall()
        columns = [str(r[0]) for r in desc_rows]
        column_types = {str(r[0]): str(r[1]) for r in desc_rows}
        count_rows = conn.execute(f'SELECT COUNT(*) FROM "{safe_name}"').fetchall()
        row_count = int(count_rows[0][0]) if count_rows else len(df)
        schemas[safe_name] = TableSchema(
            table_name=safe_name,
            source_file=file_path.name,
            sheet_name=sheet_name,
            source_path=str(file_path),
            columns=columns,
            column_types=column_types,
            row_count=row_count,
            sample_rows_text=str(df.head(3).to_string(index=False)),
        )


class TabularEngine:
    """Session-safe DuckDB tabular engine backed by LRU-bounded read-only snapshots."""

    def __init__(self, settings: Settings | None = None, *, max_snapshots: int = 8) -> None:
        self._settings = settings or get_settings()
        self._max_snapshots = max(1, max_snapshots)
        self._tmp_dir = tempfile.TemporaryDirectory(
            prefix="citewise_duckdb_",
            ignore_cleanup_errors=True,
        )
        self._tmp_path = Path(self._tmp_dir.name)
        self._default_db_path = self._tmp_path / "default.duckdb"
        self._schemas: dict[str, TableSchema] = {}
        self._snapshot_cache: OrderedDict[str, TabularSnapshot] = OrderedDict()
        self._synced_snapshot: TabularSnapshot | None = None
        self._lock = threading.RLock()

    @property
    def table_names(self) -> list[str]:
        with self._lock:
            return sorted(self._schemas.keys())

    @property
    def schemas(self) -> dict[str, TableSchema]:
        with self._lock:
            return dict(self._schemas)

    def has_tables(self) -> bool:
        with self._lock:
            return bool(self._schemas)

    def _ensure_default_snapshot_unlocked(self) -> Path:
        if not self._default_db_path.exists():
            conn = duckdb.connect(str(self._default_db_path))
            conn.close()
        return self._default_db_path

    def _unlink_snapshot_file(self, snap: TabularSnapshot) -> None:
        if snap._db_path == self._default_db_path:
            return
        with contextlib.suppress(OSError):
            snap._db_path.unlink(missing_ok=True)
            snap._db_path.with_suffix(".duckdb.wal").unlink(missing_ok=True)

    def _evict_lru_unlocked(self) -> None:
        """Evict oldest cached snapshots beyond ``_max_snapshots``."""
        while len(self._snapshot_cache) > self._max_snapshots:
            oldest_key, oldest_snap = self._snapshot_cache.popitem(last=False)
            if self._synced_snapshot is oldest_snap:
                # Re-insert active snapshot and move on
                self._snapshot_cache[oldest_key] = oldest_snap
                if len(self._snapshot_cache) == 1:
                    break
                continue
            self._unlink_snapshot_file(oldest_snap)

    def invalidate_doc(self, doc_id: str) -> int:
        """Evict and delete cached snapshots that contain *doc_id*."""
        removed = 0
        with self._lock:
            stale_keys = [k for k, snap in self._snapshot_cache.items() if doc_id in snap.doc_ids]
            for key in stale_keys:
                snap = self._snapshot_cache.pop(key)
                if self._synced_snapshot is snap:
                    self._synced_snapshot = None
                    self._schemas.clear()
                self._unlink_snapshot_file(snap)
                removed += 1
        return removed

    def load_dataframe(
        self,
        table_name: str,
        df: pd.DataFrame,
        *,
        source_file: str = "",
        sheet_name: str = "",
        source_path: str = "",
    ) -> TableSchema:
        """Load a pandas DataFrame into the engine's direct DB snapshot."""
        if df.empty:
            raise TabularError(f"Cannot load empty DataFrame for sheet {sheet_name!r}.")

        with self._lock:
            # Clear any synced snapshot so direct loads become immediately visible
            if self._synced_snapshot is not None:
                self._synced_snapshot = None
                self._schemas.clear()

            stem = Path(source_file).stem if source_file else ""
            safe_name = sanitize_table_name(
                table_name,
                file_stem=stem,
                existing_tables=set(self._schemas.keys()),
            )
            conn = duckdb.connect(str(self._default_db_path))
            try:
                view_name = "_citewise_stage_df"
                conn.register(view_name, df)
                try:
                    conn.execute(
                        f'CREATE OR REPLACE TABLE "{safe_name}" AS SELECT * FROM {view_name}'
                    )
                finally:
                    conn.unregister(view_name)

                desc_rows = conn.execute(f'DESCRIBE "{safe_name}"').fetchall()
                columns = [str(r[0]) for r in desc_rows]
                column_types = {str(r[0]): str(r[1]) for r in desc_rows}
                count_rows = conn.execute(f'SELECT COUNT(*) FROM "{safe_name}"').fetchall()
                row_count = int(count_rows[0][0]) if count_rows else len(df)
            finally:
                conn.close()

            schema = TableSchema(
                table_name=safe_name,
                source_file=source_file or f"{safe_name}.csv",
                sheet_name=sheet_name or safe_name,
                source_path=source_path,
                columns=columns,
                column_types=column_types,
                row_count=row_count,
                sample_rows_text=str(df.head(3).to_string(index=False)),
            )
            self._schemas[safe_name] = schema
            return schema

    def load_file(self, path: str | Path) -> list[TableSchema]:
        """Load all non-empty sheets from a CSV or XLSX file into the direct DB."""
        file_path = Path(path).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"Tabular file not found: {file_path}")

        with self._lock:
            if self._synced_snapshot is not None:
                self._synced_snapshot = None
                self._schemas.clear()

            before = set(self._schemas.keys())
            conn = duckdb.connect(str(self._default_db_path))
            try:
                _load_file_into_conn(conn, file_path, self._schemas)
            finally:
                conn.close()
            return [self._schemas[k] for k in sorted(set(self._schemas.keys()) - before)]

    def get_session_snapshot(
        self,
        chroma_store: ChromaStore | None = None,
        bm25_index: BM25Index | None = None,
        registry: DocumentRegistry | None = None,
        doc_ids: list[str] | None = None,
    ) -> TabularSnapshot:
        """Return an immutable read-only ``TabularSnapshot`` scoped to *doc_ids*."""
        from citewise.ingestion.registry import DocStatus

        candidates: list[dict[str, str]] = []
        if chroma_store is not None:
            candidates.extend(chroma_store.get_tabular_sources())

        if not candidates and bm25_index is not None:
            seen: set[str] = set()
            for doc in bm25_index._documents:
                if doc.metadata.get("file_type") in ("csv", "xlsx"):
                    tpath = str(
                        doc.metadata.get("tabular_path") or doc.metadata.get("source_path") or ""
                    )
                    if tpath and tpath not in seen:
                        seen.add(tpath)
                        candidates.append(
                            {
                                "doc_id": str(doc.metadata.get("doc_id", "")),
                                "file_name": str(doc.metadata.get("file_name", "")),
                                "file_type": str(doc.metadata.get("file_type", "")),
                                "tabular_path": tpath,
                            }
                        )

        active: list[tuple[str, str, str, int, int]] = []
        seen_paths: set[str] = set()
        allowed_doc_ids = set(doc_ids) if doc_ids else None
        for src in candidates:
            tpath = src.get("tabular_path", "")
            doc_id = src.get("doc_id", "")
            if not tpath or tpath in seen_paths:
                continue
            if allowed_doc_ids is not None and doc_id not in allowed_doc_ids:
                continue
            content_hash = ""
            if registry is not None and doc_id:
                rec = registry.get(doc_id)
                if rec is not None:
                    if rec.status != DocStatus.INDEXED:
                        continue
                    content_hash = rec.content_hash
            path_obj = Path(tpath)
            try:
                stat = path_obj.stat()
            except OSError:
                continue
            seen_paths.add(tpath)
            active.append((doc_id, tpath, content_hash, stat.st_size, stat.st_mtime_ns))

        sig_raw = repr(sorted(active))
        sig_key = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:16]
        active_doc_ids = frozenset(item[0] for item in active if item[0])

        with self._lock:
            cached = self._snapshot_cache.get(sig_key)
            if cached is not None:
                self._snapshot_cache.move_to_end(sig_key)
                return cached

            snap_path = self._tmp_path / f"snap_{sig_key}.duckdb"
            schemas: dict[str, TableSchema] = {}
            conn: duckdb.DuckDBPyConnection | None = None
            try:
                conn = duckdb.connect(str(snap_path))
                for _doc_id, tpath, _chash, _sz, _mtime in sorted(active, key=lambda x: x[1]):
                    try:
                        _load_file_into_conn(conn, Path(tpath), schemas)
                    except Exception as exc:
                        logger.warning("Failed loading tabular file %s: %s", tpath, exc)
            except Exception:
                if conn is not None:
                    conn.close()
                with contextlib.suppress(OSError):
                    snap_path.unlink(missing_ok=True)
                raise
            finally:
                if conn is not None:
                    conn.close()

            snapshot = TabularSnapshot(
                schemas=schemas,
                db_path=snap_path,
                settings=self._settings,
                doc_ids=active_doc_ids,
            )
            self._snapshot_cache[sig_key] = snapshot
            self._evict_lru_unlocked()
            return snapshot

    def sync_from_stores(
        self,
        chroma_store: ChromaStore | None = None,
        bm25_index: BM25Index | None = None,
        registry: DocumentRegistry | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[TableSchema]:
        """Build/refresh snapshot for active tabular files without mutating direct DB."""
        snapshot = self.get_session_snapshot(
            chroma_store=chroma_store,
            bm25_index=bm25_index,
            registry=registry,
            doc_ids=doc_ids,
        )
        with self._lock:
            self._synced_snapshot = snapshot
            self._schemas = snapshot.schemas
            return list(self._schemas.values())

    def format_schemas_for_prompt(self, *, wrap_untrusted: bool = True) -> str:
        with self._lock:
            return _format_schemas(self._schemas, wrap_untrusted=wrap_untrusted)

    def _active_readonly_target(self) -> tuple[Path, dict[str, TableSchema]]:
        if self._synced_snapshot is not None:
            return self._synced_snapshot._db_path, self._synced_snapshot.schemas
        return self._ensure_default_snapshot_unlocked(), dict(self._schemas)

    def validate(self, sql: str) -> tuple[str, list[str]]:
        with self._lock:
            db_path, schemas = self._active_readonly_target()
        ro_conn = _open_readonly_conn(db_path)
        try:
            return validate_sql(
                sql,
                set(schemas.keys()),
                conn=ro_conn,
                max_rows=self._settings.tabular_max_rows,
            )
        finally:
            ro_conn.close()

    def execute_query(self, sql: str) -> TabularExecutionResult:
        with self._lock:
            db_path, schemas = self._active_readonly_target()
        return _execute_on_readonly_db(
            db_path=db_path,
            schemas=schemas,
            sql=sql,
            max_rows=self._settings.tabular_max_rows,
            timeout_s=float(self._settings.tabular_timeout),
        )

    def close(self) -> None:
        with self._lock:
            self._snapshot_cache.clear()
            self._synced_snapshot = None
            self._schemas.clear()
            self._tmp_dir.cleanup()
