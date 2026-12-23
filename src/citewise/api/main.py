"""FastAPI application for CiteWise.

Run locally with ``make run-api`` (``uvicorn citewise.api.main:app --reload``)
and explore interactive OpenAPI docs at ``/docs``.
Note: when ``API_KEY`` is unset, authentication is disabled for local dev.
Place rate limiting and TLS termination at your reverse proxy in production.
"""

from __future__ import annotations

import hmac
import json
import logging
import re
import sqlite3
import threading
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    Security,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from citewise.cache import SessionAnswerCache
from citewise.config import Settings, get_settings
from citewise.feedback import FeedbackRecord, FeedbackStore
from citewise.graph.builder import (
    build_graph,
    create_sqlite_checkpointer,
    graph_answer,
    stream_graph_events,
)
from citewise.ingestion.indexer import Indexer
from citewise.ingestion.loaders import LoaderError, _make_doc_id
from citewise.ingestion.registry import DocRecord, DocStatus, DocumentRegistry
from citewise.ingestion.uploads import (
    InvalidUploadError,
    UnsupportedUploadTypeError,
    resolve_safe_upload_path,
    validate_and_sanitize_filename,
    validate_upload_bytes,
)
from citewise.llm import check_provider_credentials, get_embeddings, get_fast_llm, get_llm
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.reranker import BaseReranker, get_reranker
from citewise.retrieval.tabular import TabularEngine
from citewise.retrieval.vector_store import ChromaStore
from citewise.schemas import AnswerResult

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

    from citewise.graph.state import GraphState

logger = logging.getLogger(__name__)

_API_VERSION = "0.1.0"
_SAFE_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_MAX_GRAPH_CACHE = 8
_MAX_LLM_CACHE = 8
_MAX_HISTORY_MSG_CHARS = 10_000
_MAX_TRACE_ITEM_CHARS = 128

_STATUS_CODE_LABELS: dict[int, str] = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "VALIDATION_ERROR",
    500: "INTERNAL_ERROR",
    503: "SERVICE_UNAVAILABLE",
}

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


# ── Pydantic API schemas ──────────────────────────────────────────


class ErrorDetail(BaseModel):
    """Structured error body returned by all API error responses."""

    code: str
    message: str
    status_code: int
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    """Consistent JSON envelope for every HTTP error response."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Service liveness and non-sensitive configuration summary."""

    status: Literal["ok"] = "ok"
    version: str = _API_VERSION
    indexed_documents: int = 0
    llm_provider: str
    embedding_provider: str
    web_fallback_enabled: bool


class DocumentInfo(BaseModel):
    """Public metadata for an indexed document (omits server filesystem paths)."""

    doc_id: str
    file_name: str
    display_name: str
    content_hash: str
    status: DocStatus
    chunk_count: int
    upload_time: str
    updated_time: str


class DocumentListResponse(BaseModel):
    """Response payload for ``GET /documents``."""

    documents: list[DocumentInfo] = Field(default_factory=list)
    total: int = 0


class DocumentUploadResponse(DocumentInfo):
    """Response payload for ``POST /documents``."""


class DeleteDocumentResponse(BaseModel):
    """Response payload for ``DELETE /documents/{doc_id}``."""

    doc_id: str
    deleted: bool = True
    message: str


class AskRequest(BaseModel):
    """Request payload for ``POST /ask`` and ``POST /ask/stream``."""

    question: str = Field(min_length=1, max_length=4000, description="User question")
    thread_id: str | None = Field(
        default=None,
        max_length=128,
        description="Conversation thread ID for checkpointer memory",
    )
    doc_ids: list[str] | None = Field(
        default=None,
        max_length=100,
        description="Optional list of doc_ids to restrict retrieval/tabular queries",
    )
    web_fallback: bool | None = Field(
        default=None,
        description="Optional per-request override for web search fallback",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional per-request override for top_k_final",
    )
    model_name: str | None = Field(
        default=None,
        max_length=128,
        description="Optional per-request override for chat LLM model name",
    )
    chat_history: list[tuple[str, str]] | None = Field(
        default=None,
        max_length=50,
        description="Optional prior (human, assistant) message pairs",
    )

    @field_validator("question")
    @classmethod
    def _strip_non_empty_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped

    @field_validator("thread_id")
    @classmethod
    def _clean_thread_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("doc_ids")
    @classmethod
    def _validate_doc_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for item in value:
            doc_id = item.strip()
            if not _SAFE_DOC_ID_RE.match(doc_id):
                raise ValueError(f"invalid doc_id: {doc_id!r}")
            cleaned.append(doc_id)
        return cleaned

    @field_validator("model_name")
    @classmethod
    def _clean_model_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not _SAFE_MODEL_NAME_RE.match(stripped):
            raise ValueError(f"invalid model_name: {stripped!r}")
        return stripped

    @field_validator("chat_history")
    @classmethod
    def _bound_chat_history(
        cls, value: list[tuple[str, str]] | None
    ) -> list[tuple[str, str]] | None:
        if value is None:
            return None
        for human, assistant in value:
            if len(human) > _MAX_HISTORY_MSG_CHARS or len(assistant) > _MAX_HISTORY_MSG_CHARS:
                raise ValueError(
                    f"each chat_history message must be at most {_MAX_HISTORY_MSG_CHARS} chars"
                )
        return value


class FeedbackRequest(BaseModel):
    """Request payload for ``POST /feedback``."""

    message_id: str = Field(min_length=1, max_length=128)
    thread_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=20000)
    trace: list[str] = Field(default_factory=list, max_length=100)
    rating: Literal["up", "down"]

    @field_validator("trace")
    @classmethod
    def _bound_trace_items(cls, value: list[str]) -> list[str]:
        for item in value:
            if len(item) > _MAX_TRACE_ITEM_CHARS:
                raise ValueError(f"each trace entry must be at most {_MAX_TRACE_ITEM_CHARS} chars")
        return value


# ── Helpers ───────────────────────────────────────────────────────


class ServiceConfigError(RuntimeError):
    """Raised when required provider credentials or reranker setup is missing."""


def _error_response(
    status_code: int,
    message: str,
    *,
    code: str | None = None,
    details: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    error_code = code or _STATUS_CODE_LABELS.get(status_code, f"HTTP_{status_code}")
    payload = ErrorResponse(
        error=ErrorDetail(
            code=error_code,
            message=message,
            status_code=status_code,
            details=details,
        )
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _record_to_info(record: DocRecord) -> DocumentInfo:
    return DocumentInfo(
        doc_id=record.doc_id,
        file_name=record.file_name,
        display_name=record.display_name or record.file_name,
        content_hash=record.content_hash,
        status=record.status,
        chunk_count=record.chunk_count,
        upload_time=record.upload_time,
        updated_time=record.updated_time,
    )


def _ensure_credentials(settings: Settings, *, kind: Literal["llm", "embeddings"]) -> None:
    ok, msg = check_provider_credentials(
        settings,
        kind=kind,
        hint_suffix="Set it in the server environment.",
    )
    if not ok:
        raise ServiceConfigError(msg or "Provider API key is not configured.")


async def _read_upload_bounded(upload: UploadFile, *, max_bytes: int) -> bytes:
    """Read *upload* incrementally, aborting immediately if size exceeds *max_bytes*."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = max_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {limit_mb} MB.",
            )
        chunks.append(chunk)
    raw = b"".join(chunks)
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")
    return raw


def _sse_event(event: str, data: str) -> str:
    """Format a single Server-Sent Events frame."""
    return f"event: {event}\ndata: {data}\n\n"


# ── Service container ─────────────────────────────────────────────


class APIServices:
    """Manages lazy local stores, provider clients, locking, and cached graphs.

    Lock ordering invariant: always acquire ``_index_lock`` before ``_lock``
    (never the reverse) to guarantee deadlock freedom.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        registry: DocumentRegistry | None = None,
        feedback: FeedbackStore | None = None,
        bm25: BM25Index | None = None,
        tabular: TabularEngine | None = None,
        chroma_store: ChromaStore | None = None,
        llm: BaseChatModel | None = None,
        fast_llm: BaseChatModel | None = None,
        reranker: BaseReranker | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._index_lock = threading.RLock()
        self._owns_registry = registry is None
        self._owns_feedback = feedback is None
        self._owns_tabular = tabular is None
        self._owns_checkpointer = checkpointer is None

        # Stores initialize lazily so importing citewise.api.main performs no disk I/O.
        self._registry: DocumentRegistry | None = registry
        self._feedback: FeedbackStore | None = feedback
        self._bm25: BM25Index | None = bm25
        self._tabular: TabularEngine | None = tabular
        self._chroma: ChromaStore | None = chroma_store
        self._raw_chroma: ChromaStore | None = None
        self._llm: BaseChatModel | None = llm
        self._fast_llm: BaseChatModel | None = fast_llm
        self._llm_cache: OrderedDict[tuple[str, str, str], tuple[BaseChatModel, BaseChatModel]] = (
            OrderedDict()
        )
        self._reranker: BaseReranker | None = reranker
        self._checkpointer: BaseCheckpointSaver[Any] | None = checkpointer
        self.answer_cache = SessionAnswerCache(
            max_entries=128,
            ttl_seconds=float(settings.answer_cache_ttl_seconds),
        )
        self._index_version = 0
        self._graph_cache: OrderedDict[
            tuple[Any, ...],
            CompiledStateGraph[GraphState, None, GraphState, GraphState],
        ] = OrderedDict()

    @property
    def registry(self) -> DocumentRegistry:
        with self._lock:
            if self._registry is None:
                self._registry = DocumentRegistry(db_path=self.settings.sqlite_db_path)
            return self._registry

    @property
    def feedback(self) -> FeedbackStore:
        with self._lock:
            if self._feedback is None:
                self._feedback = FeedbackStore(db_path=self.settings.sqlite_db_path)
            return self._feedback

    @property
    def bm25(self) -> BM25Index:
        with self._lock:
            if self._bm25 is None:
                self._bm25 = BM25Index(
                    persist_path=self.settings.bm25_index_path,
                    settings=self.settings,
                )
            return self._bm25

    @property
    def tabular(self) -> TabularEngine:
        with self._lock:
            if self._tabular is None:
                self._tabular = TabularEngine(settings=self.settings)
            return self._tabular

    def get_chroma_for_write(self) -> ChromaStore:
        """Return embedding-enabled ChromaStore, raising ServiceConfigError if unconfigured."""
        with self._lock:
            if self._chroma is not None:
                return self._chroma
            _ensure_credentials(self.settings, kind="embeddings")
            # Drop any embedding-free handle before opening the active PersistentClient.
            self._raw_chroma = None
            emb = get_embeddings(self.settings)
            self._chroma = ChromaStore(
                embedding_fn=emb,
                chroma_dir=self.settings.chroma_dir,
                settings=self.settings,
            )
            return self._chroma

    def get_chroma_for_delete(self) -> ChromaStore:
        """Return active ChromaStore or an embedding-free handle for deletion."""
        with self._lock:
            if self._chroma is not None:
                return self._chroma
            if self._raw_chroma is None:
                self._raw_chroma = ChromaStore(
                    embedding_fn=None,
                    chroma_dir=self.settings.chroma_dir,
                    settings=self.settings,
                )
            return self._raw_chroma

    def _get_checkpointer(self) -> BaseCheckpointSaver[Any]:
        if self._checkpointer is None:
            self._checkpointer = create_sqlite_checkpointer(self.settings.sqlite_db_path)
        return self._checkpointer

    def _get_llms(self, effective: Settings) -> tuple[BaseChatModel, BaseChatModel]:
        if self._llm is not None:
            fast = self._fast_llm if self._fast_llm is not None else self._llm
            return self._llm, fast
        _ensure_credentials(effective, kind="llm")
        cache_key = (
            effective.llm_provider,
            effective.llm_model_name,
            effective.fast_model_name,
        )
        cached = self._llm_cache.get(cache_key)
        if cached is not None:
            self._llm_cache.move_to_end(cache_key)
            return cached
        pair = (get_llm(effective), get_fast_llm(effective))
        self._llm_cache[cache_key] = pair
        while len(self._llm_cache) > _MAX_LLM_CACHE:
            self._llm_cache.popitem(last=False)
        return pair

    def _get_reranker(self, effective: Settings) -> BaseReranker | None:
        if not effective.use_reranker:
            return None
        if self._reranker is not None:
            return self._reranker
        try:
            self._reranker = get_reranker(effective)
        except Exception as exc:
            raise ServiceConfigError(f"Failed to initialize reranker: {exc}") from exc
        return self._reranker

    def effective_settings_for_request(self, req: AskRequest) -> Settings:
        """Apply safe per-request overrides from *req* onto server settings."""
        updates: dict[str, Any] = {}
        if req.web_fallback is not None and not self.settings.local_mode:
            updates["web_fallback_enabled"] = req.web_fallback
        elif self.settings.local_mode:
            updates["web_fallback_enabled"] = False
        if req.top_k is not None:
            updates["top_k_final"] = req.top_k
            updates["top_k_candidates"] = max(self.settings.top_k_candidates, req.top_k * 4)
        if req.model_name is not None:
            updates["llm_model_name"] = req.model_name
        return self.settings.model_copy(update=updates) if updates else self.settings

    def get_graph(
        self,
        effective: Settings,
    ) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
        """Compile and LRU-cache a graph for *effective* settings."""
        cache_key = (
            effective.llm_provider,
            effective.llm_model_name,
            effective.fast_model_name,
            effective.top_k_final,
            effective.top_k_candidates,
            effective.web_fallback_enabled,
            effective.use_hybrid,
            effective.use_reranker,
            effective.use_parent_child,
        )
        with self._lock:
            cached = self._graph_cache.get(cache_key)
            if cached is not None:
                self._graph_cache.move_to_end(cache_key)
                return cached

            chroma = self.get_chroma_for_write()
            llm, fast_llm = self._get_llms(effective)
            reranker = self._get_reranker(effective)
            compiled = build_graph(
                chroma_store=chroma,
                llm=llm,
                fast_llm=fast_llm,
                checkpointer=self._get_checkpointer(),
                settings=effective,
                bm25_index=self.bm25,
                reranker=reranker,
                tabular_engine=self.tabular,
                registry=self.registry,
            )
            self._graph_cache[cache_key] = compiled
            while len(self._graph_cache) > _MAX_GRAPH_CACHE:
                self._graph_cache.popitem(last=False)
            return compiled

    def index_uploaded_bytes(
        self,
        *,
        safe_name: str,
        display_name: str,
        raw_bytes: bytes,
    ) -> DocumentInfo:
        """Validate, save, and index uploaded bytes under ``_index_lock``."""
        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        try:
            raw_docs = validate_upload_bytes(safe_name, raw_bytes, max_bytes=max_bytes)
        except InvalidUploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with self._index_lock:
            chroma = self.get_chroma_for_write()
            try:
                dest_path, existed_before = resolve_safe_upload_path(
                    self.settings.upload_dir,
                    safe_name,
                    raw_bytes,
                )
            except InvalidUploadError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            doc_id = _make_doc_id(dest_path.resolve())
            wrote_new_file = False
            try:
                if not existed_before:
                    dest_path.write_bytes(raw_bytes)
                    wrote_new_file = True
                indexer = Indexer(chroma, self.bm25, self.registry, settings=self.settings)
                indexer.index_file(dest_path, preloaded_docs=raw_docs, display_name=display_name)
                self.tabular.invalidate_doc(doc_id)
                self.tabular.sync_from_stores(
                    chroma_store=chroma,
                    bm25_index=self.bm25,
                    registry=self.registry,
                )
                self._index_version += 1
                self.answer_cache.invalidate()
            except LoaderError as exc:
                if wrote_new_file and dest_path.exists():
                    dest_path.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail=f"Could not read file: {exc}") from exc
            except ServiceConfigError:
                if wrote_new_file and dest_path.exists():
                    dest_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                if wrote_new_file and dest_path.exists():
                    dest_path.unlink(missing_ok=True)
                logger.exception("Failed indexing uploaded file %s", safe_name)
                raise HTTPException(
                    status_code=500, detail="Failed to index uploaded document."
                ) from exc

            record = self.registry.get(doc_id)
            if record is None:
                raise HTTPException(status_code=500, detail="Document record missing after index.")
            return _record_to_info(record)

    def delete_registered_document(self, doc_id: str) -> DeleteDocumentResponse:
        """Delete a document from all stores and ``upload_dir`` under ``_index_lock``."""
        if not _SAFE_DOC_ID_RE.match(doc_id):
            raise HTTPException(status_code=400, detail="Invalid document ID format.")

        with self._index_lock:
            record = self.registry.get(doc_id)
            if record is None or record.status == DocStatus.DELETED:
                raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

            chroma = self.get_chroma_for_delete()
            indexer = Indexer(chroma, self.bm25, self.registry, settings=self.settings)
            indexer.delete_document(doc_id)

            if record.source_path:
                try:
                    upload_root = self.settings.upload_dir.resolve()
                    target = Path(record.source_path).resolve()
                    if target.is_relative_to(upload_root) and target.is_file():
                        target.unlink()
                except OSError as exc:
                    logger.warning("Could not delete uploaded file %s: %s", record.source_path, exc)

            self.tabular.invalidate_doc(doc_id)
            self.tabular.sync_from_stores(
                chroma_store=chroma,
                bm25_index=self.bm25,
                registry=self.registry,
            )
            self._index_version += 1
            self.answer_cache.invalidate()
            display_label = record.display_name or record.file_name
            return DeleteDocumentResponse(
                doc_id=doc_id,
                deleted=True,
                message=f"Deleted {display_label}.",
            )

    def close(self) -> None:
        """Close owned database and DuckDB handles on shutdown."""
        with self._lock:
            if self._owns_tabular and self._tabular is not None:
                try:
                    self._tabular.close()
                except Exception:
                    logger.exception("Error closing TabularEngine")
            if self._owns_checkpointer and self._checkpointer is not None:
                conn = getattr(self._checkpointer, "conn", None)
                if isinstance(conn, sqlite3.Connection):
                    try:
                        conn.close()
                    except Exception:
                        logger.exception("Error closing checkpointer SQLite connection")
            if self._owns_registry and self._registry is not None:
                try:
                    self._registry.close()
                except Exception:
                    logger.exception("Error closing DocumentRegistry")
            if self._owns_feedback and self._feedback is not None:
                try:
                    self._feedback.close()
                except Exception:
                    logger.exception("Error closing FeedbackStore")


def _get_services(request: Request) -> APIServices:
    """Fetch the ``APIServices`` container attached to ``app.state``."""
    svc: APIServices = request.app.state.services
    return svc


ServicesDep = Annotated[APIServices, Depends(_get_services)]


def _require_api_key(
    svc: ServicesDep,
    x_api_key: Annotated[str | None, Security(_api_key_header)] = None,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer_scheme)] = None,
) -> None:
    """Verify ``X-API-Key`` or ``Authorization: Bearer`` when ``API_KEY`` is configured."""
    expected = svc.settings.api_key.strip()
    if not expected:
        return
    provided = (x_api_key or (bearer.credentials if bearer else "")).strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# ── App factory ───────────────────────────────────────────────────


def create_app(
    settings: Settings | None = None,
    *,
    services: APIServices | None = None,
) -> FastAPI:
    """Create and configure the CiteWise FastAPI application."""
    cfg = settings or (services.settings if services is not None else get_settings())
    app_services = services or APIServices(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not app_services.settings.api_key.strip():
            logger.warning("API_KEY is not set; CiteWise API authentication is disabled.")
        try:
            yield
        finally:
            if services is None:
                app_services.close()

    api = FastAPI(
        title="CiteWise API",
        description="Grounded document & tabular question answering with citations.",
        version=_API_VERSION,
        lifespan=lifespan,
        responses={
            400: {"model": ErrorResponse},
            401: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    api.state.settings = cfg
    api.state.services = app_services

    origins = cfg.cors_origins_list
    if origins:
        allow_creds = "*" not in origins
        api.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=allow_creds,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization", "X-API-Key"],
            expose_headers=["X-Thread-Id"],
        )

    # ── Consistent error handlers ───────────────────────────────────

    @api.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        return _error_response(exc.status_code, str(exc.detail))

    @api.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        details: list[dict[str, Any]] = []
        for err in exc.errors():
            details.append(
                {
                    "loc": [str(part) for part in err.get("loc", ())],
                    "msg": str(err.get("msg", "")),
                    "type": str(err.get("type", "")),
                }
            )
        return _error_response(
            422,
            "Request validation failed.",
            code="VALIDATION_ERROR",
            details=details,
        )

    @api.exception_handler(ServiceConfigError)
    async def _service_config_error_handler(
        _request: Request,
        exc: ServiceConfigError,
    ) -> JSONResponse:
        return _error_response(503, str(exc), code="SERVICE_UNAVAILABLE")

    @api.exception_handler(Exception)
    async def _unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", exc)
        return _error_response(500, "Internal server error.", code="INTERNAL_ERROR")

    auth_dep = [Depends(_require_api_key)]

    # ── Routes ────────────────────────────────────────────────────

    @api.get("/health", response_model=HealthResponse, tags=["system"])
    def health(svc: ServicesDep) -> HealthResponse:
        """Return service health without requiring authentication or exposing secrets."""
        indexed_count = sum(1 for rec in svc.registry.list_all() if rec.status == DocStatus.INDEXED)
        return HealthResponse(
            status="ok",
            version=_API_VERSION,
            indexed_documents=indexed_count,
            llm_provider=svc.settings.llm_provider,
            embedding_provider=svc.settings.embedding_provider,
            web_fallback_enabled=svc.settings.web_fallback_enabled,
        )

    @api.post(
        "/documents",
        response_model=DocumentUploadResponse,
        status_code=201,
        dependencies=auth_dep,
        tags=["documents"],
    )
    async def upload_document(
        svc: ServicesDep,
        file: Annotated[UploadFile, File(description="PDF, DOCX, TXT, CSV, or XLSX file")],
    ) -> DocumentUploadResponse:
        """Upload, validate, and index a single document off the event loop."""
        try:
            safe_name, display_name, _ext = validate_and_sanitize_filename(file.filename)
        except UnsupportedUploadTypeError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except InvalidUploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        max_bytes = svc.settings.max_upload_size_mb * 1024 * 1024
        raw_bytes = await _read_upload_bounded(file, max_bytes=max_bytes)

        info = await run_in_threadpool(
            svc.index_uploaded_bytes,
            safe_name=safe_name,
            display_name=display_name,
            raw_bytes=raw_bytes,
        )
        return DocumentUploadResponse(**info.model_dump())

    @api.get(
        "/documents",
        response_model=DocumentListResponse,
        dependencies=auth_dep,
        tags=["documents"],
    )
    def list_documents(
        svc: ServicesDep,
        include_deleted: Annotated[bool, Query(description="Include soft-deleted records")] = False,
    ) -> DocumentListResponse:
        """List registered documents without exposing server filesystem paths."""
        records = svc.registry.list_all(include_deleted=include_deleted)
        docs = [_record_to_info(rec) for rec in records]
        return DocumentListResponse(documents=docs, total=len(docs))

    @api.delete(
        "/documents/{doc_id}",
        response_model=DeleteDocumentResponse,
        dependencies=auth_dep,
        tags=["documents"],
    )
    def delete_document(
        doc_id: str,
        svc: ServicesDep,
    ) -> DeleteDocumentResponse:
        """Delete a document from Chroma, BM25, registry, DuckDB cache, and upload_dir."""
        return svc.delete_registered_document(doc_id)

    @api.post(
        "/ask",
        response_model=AnswerResult,
        dependencies=auth_dep,
        tags=["qa"],
    )
    def ask(
        payload: AskRequest,
        response: Response,
        svc: ServicesDep,
    ) -> AnswerResult:
        """Run the CiteWise QA graph (with session answer cache) and return ``AnswerResult``."""
        effective = svc.effective_settings_for_request(payload)
        tid = payload.thread_id or uuid.uuid4().hex
        response.headers["X-Thread-Id"] = tid

        cache_key = ""
        if effective.answer_cache_enabled and not payload.chat_history:
            cache_key = SessionAnswerCache.make_key(
                payload.question,
                thread_id=tid,
                doc_filter=payload.doc_ids,
                web_fallback=effective.web_fallback_enabled,
                model_name=effective.llm_model_name,
                index_version=str(svc._index_version),
            )
            cached = svc.answer_cache.get(cache_key)
            if cached is not None:
                return cached

        compiled = svc.get_graph(effective)
        result = graph_answer(
            payload.question,
            chat_history=payload.chat_history,
            thread_id=tid,
            app=compiled,
            settings=effective,
            doc_filter=payload.doc_ids,
        )
        if cache_key and result.confidence > 0.0:
            svc.answer_cache.put(cache_key, result)
        return result

    @api.post(
        "/ask/stream",
        dependencies=auth_dep,
        tags=["qa"],
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    def ask_stream(
        payload: AskRequest,
        svc: ServicesDep,
    ) -> StreamingResponse:
        """Stream LangGraph node progress and final ``AnswerResult`` via SSE."""
        effective = svc.effective_settings_for_request(payload)
        # Validate credentials and compile before opening the streaming response.
        compiled = svc.get_graph(effective)
        tid = payload.thread_id or uuid.uuid4().hex

        def _event_gen() -> Iterator[str]:
            try:
                for event_type, item in stream_graph_events(
                    payload.question,
                    app=compiled,
                    chat_history=payload.chat_history,
                    thread_id=tid,
                    doc_filter=payload.doc_ids,
                ):
                    if event_type == "node":
                        yield _sse_event("node", json.dumps({"node": str(item)}))
                    elif event_type == "result" and isinstance(item, AnswerResult):
                        yield _sse_event("result", item.model_dump_json())
            except Exception as exc:
                logger.exception("Error during streaming QA: %s", exc)
                err_payload = ErrorResponse(
                    error=ErrorDetail(
                        code="INTERNAL_ERROR",
                        message="Failed to complete streamed answer.",
                        status_code=500,
                    )
                )
                yield _sse_event("error", err_payload.model_dump_json())

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Thread-Id": tid,
            },
        )

    @api.post(
        "/feedback",
        response_model=FeedbackRecord,
        dependencies=auth_dep,
        tags=["feedback"],
    )
    def submit_feedback(
        payload: FeedbackRequest,
        svc: ServicesDep,
    ) -> FeedbackRecord:
        """Persist thumbs-up / thumbs-down feedback for a generated answer."""
        return svc.feedback.save_feedback(
            message_id=payload.message_id,
            thread_id=payload.thread_id,
            question=payload.question,
            answer=payload.answer,
            trace=payload.trace,
            rating=payload.rating,
        )

    return api


app = create_app()
