"""Sidebar component: multi-file uploader, indexed document manager, filters, settings."""

from __future__ import annotations

import hashlib
import logging
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.documents import Document

from citewise.config import Settings
from citewise.ingestion.indexer import Indexer
from citewise.ingestion.loaders import LoaderError, _make_doc_id
from citewise.ingestion.registry import DocRecord, DocStatus, DocumentRegistry
from citewise.ingestion.summarizer import generate_document_insights
from citewise.ingestion.uploads import (
    ALLOWED_EXTENSIONS_LABEL,
    InvalidUploadError,
    escape_markdown_text,
    resolve_safe_upload_path,
    validate_and_sanitize_filename,
    validate_upload_bytes,
)
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.tabular import TabularEngine

from .api_client import CiteWiseAPIClient, CiteWiseAPIError
from .resources import (
    check_provider_credentials,
    format_chunk_count,
    model_options_for_settings,
    resolve_chroma_for_delete,
    resolve_optional_chroma,
    resolve_optional_llm,
)

logger = logging.getLogger(__name__)


def _format_chunk_count(count: int) -> str:
    """Backward-compatible wrapper around shared :func:`format_chunk_count`."""
    return format_chunk_count(count)


def _safe_upload_path(upload_dir: Path, original_name: str, raw_bytes: bytes = b"") -> Path:
    """Create a collision-free safe path under upload_dir using shared upload validation."""
    safe_name, _display_name, _ext = validate_and_sanitize_filename(original_name)
    dest_path, _existed = resolve_safe_upload_path(upload_dir, safe_name, raw_bytes)
    return dest_path


def _validate_upload_locally(
    file_name: str,
    raw_bytes: bytes,
    *,
    max_bytes: int | None = None,
) -> tuple[list[Document] | None, str | None]:
    """Validate filename, size, magic bytes, zip guards, and parseability without API keys."""
    try:
        safe_name, _display_name, _ext = validate_and_sanitize_filename(file_name)
        kwargs: dict[str, Any] = {}
        if max_bytes is not None:
            kwargs["max_bytes"] = max_bytes
        docs = validate_upload_bytes(safe_name, raw_bytes, **kwargs)
        return docs, None
    except InvalidUploadError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Could not validate '{file_name}': {exc}"


def _record_upload_insight(
    *,
    doc_id: str,
    display_name: str,
    file_name: str,
    chunk_count: int,
    raw_docs: list[Document],
    llm: Any | None,
    token: str,
    processed_tokens: set[str],
    upload_notices: list[dict[str, str]],
) -> None:
    """Generate and persist post-upload insights, token tracking, and success notice."""
    insights = generate_document_insights(raw_docs, display_name, llm=llm)
    insights_store: list[dict[str, Any]] = st.session_state.setdefault("upload_insights", [])
    insights_store[:] = [item for item in insights_store if item.get("doc_id") != doc_id]
    insights_store.insert(
        0,
        {
            "doc_id": doc_id,
            "display_name": display_name,
            "file_name": file_name,
            "chunk_count": chunk_count,
            "summary": insights.summary,
            "suggested_questions": insights.suggested_questions,
        },
    )
    if "session_answer_cache" in st.session_state:
        st.session_state["session_answer_cache"].invalidate()
    processed_tokens.add(token)
    upload_notices.append(
        {
            "token": token,
            "level": "success",
            "message": f"Indexed {display_name} ({_format_chunk_count(chunk_count)}).",
        }
    )


def _record_upload_error(
    *,
    token: str,
    message: str,
    processed_tokens: set[str],
    upload_notices: list[dict[str, str]],
) -> None:
    if "session_answer_cache" in st.session_state:
        st.session_state["session_answer_cache"].invalidate()
    processed_tokens.add(token)
    upload_notices.append({"token": token, "level": "error", "message": message})


def _process_uploads(
    uploaded_files: list[Any],
    *,
    settings: Settings,
    registry: DocumentRegistry | None,
    bm25: BM25Index | None,
    tabular: TabularEngine | None,
    api_client: CiteWiseAPIClient | None = None,
) -> None:
    """Validate uploads locally first, then index valid files with progress feedback."""
    processed_tokens: set[str] = st.session_state.setdefault("processed_uploads", set())
    upload_notices: list[dict[str, str]] = st.session_state.setdefault("upload_notices", [])

    active_items: list[tuple[Any, bytes, str]] = []
    active_tokens: set[str] = set()
    for uf in uploaded_files:
        raw_bytes = uf.getvalue()
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        token = f"{uf.name}:{len(raw_bytes)}:{digest}"
        active_tokens.add(token)
        active_items.append((uf, raw_bytes, token))

    processed_tokens.intersection_update(active_tokens)
    upload_notices[:] = [n for n in upload_notices if n.get("token") in active_tokens]
    pending = [item for item in active_items if item[2] not in processed_tokens]

    if pending:
        # Step 1: Validate locally (extension, traversal, 0-byte, corrupt) BEFORE indexing.
        valid_pending: list[tuple[Any, bytes, str, list[Document]]] = []
        max_bytes = settings.max_upload_size_mb * 1024 * 1024
        for uf, raw_bytes, token in pending:
            raw_docs, err_msg = _validate_upload_locally(uf.name, raw_bytes, max_bytes=max_bytes)
            if err_msg is not None or raw_docs is None:
                _record_upload_error(
                    token=token,
                    message=err_msg or f"Could not read '{uf.name}'.",
                    processed_tokens=processed_tokens,
                    upload_notices=upload_notices,
                )
                continue
            valid_pending.append((uf, raw_bytes, token, raw_docs))

        # Step 2: Index valid files via FastAPI backend or local stores.
        if valid_pending:
            chroma: Any = None
            llm: Any = None
            indexer: Indexer | None = None
            if api_client is None:
                assert registry is not None and bm25 is not None and tabular is not None
                chroma, chroma_err = resolve_optional_chroma(settings)
                if chroma is None:
                    st.sidebar.error(
                        chroma_err
                        or "Cannot index uploaded files until embedding credentials are configured."
                    )
                    valid_pending = []
                else:
                    llm, _llm_err = resolve_optional_llm(settings)
                    indexer = Indexer(chroma, bm25, registry, settings=settings)

        if valid_pending:
            mode_label = " via API" if api_client is not None else ""
            progress_bar = st.sidebar.progress(0, text=f"Starting upload indexing{mode_label}...")
            for idx, (uf, raw_bytes, token, raw_docs) in enumerate(valid_pending, start=1):
                pct = int(((idx - 1) / len(valid_pending)) * 100)
                progress_bar.progress(
                    pct,
                    text=f"Indexing {uf.name} ({idx}/{len(valid_pending)}){mode_label}...",
                )
                try:
                    if api_client is not None:
                        uploaded = api_client.upload_document(uf.name, raw_bytes)
                        doc_id = str(uploaded.get("doc_id", ""))
                        chunk_count = int(uploaded.get("chunk_count", 0))
                        display_name = str(uploaded.get("display_name") or uf.name)
                        file_name = str(uploaded.get("file_name") or uf.name)
                        # API mode uses offline local extraction so UI needs no provider keys.
                        insight_llm: Any = None
                    else:
                        assert indexer is not None
                        safe_name, display_name, _ext = validate_and_sanitize_filename(uf.name)
                        dest_path, _existed = resolve_safe_upload_path(
                            settings.upload_dir, safe_name, raw_bytes
                        )
                        dest_path.write_bytes(raw_bytes)
                        doc_id = _make_doc_id(dest_path.resolve())
                        chunk_count = indexer.index_file(
                            dest_path,
                            preloaded_docs=raw_docs,
                            display_name=display_name,
                        )
                        file_name = dest_path.name
                        insight_llm = llm

                    _record_upload_insight(
                        doc_id=doc_id,
                        display_name=display_name,
                        file_name=file_name,
                        chunk_count=chunk_count,
                        raw_docs=raw_docs,
                        llm=insight_llm,
                        token=token,
                        processed_tokens=processed_tokens,
                        upload_notices=upload_notices,
                    )
                except (CiteWiseAPIError, LoaderError, InvalidUploadError) as exc:
                    _record_upload_error(
                        token=token,
                        message=f"Could not index '{uf.name}': {exc}",
                        processed_tokens=processed_tokens,
                        upload_notices=upload_notices,
                    )
                except Exception as exc:
                    logger.exception("Failed uploading/indexing %s", uf.name)
                    _record_upload_error(
                        token=token,
                        message=f"Failed indexing '{uf.name}': {exc}",
                        processed_tokens=processed_tokens,
                        upload_notices=upload_notices,
                    )
                progress_bar.progress(
                    int((idx / len(valid_pending)) * 100),
                    text=f"Processed {uf.name}",
                )

            if (
                api_client is None
                and tabular is not None
                and bm25 is not None
                and registry is not None
            ):
                tabular.sync_from_stores(chroma_store=chroma, bm25_index=bm25, registry=registry)
            progress_bar.empty()

    for notice in upload_notices:
        if notice.get("level") == "error":
            st.sidebar.error(notice["message"])
        else:
            st.sidebar.success(notice["message"])


def _handle_delete_document(
    record: DocRecord,
    *,
    settings: Settings,
    registry: DocumentRegistry | None,
    bm25: BM25Index | None,
    tabular: TabularEngine | None,
    api_client: CiteWiseAPIClient | None = None,
) -> None:
    """Delete document via API or local stores without needing embedding keys."""
    display_label = record.display_name or record.file_name
    try:
        if api_client is not None:
            api_client.delete_document(record.doc_id)
        else:
            assert registry is not None and bm25 is not None and tabular is not None
            chroma = resolve_chroma_for_delete(settings)
            indexer = Indexer(chroma, bm25, registry, settings=settings)
            indexer.delete_document(record.doc_id)
            if record.source_path:
                try:
                    upload_root = settings.upload_dir.resolve()
                    target = Path(record.source_path).resolve()
                    if target.is_relative_to(upload_root) and target.is_file():
                        target.unlink()
                except OSError as exc:
                    logger.warning("Could not delete uploaded file %s: %s", record.source_path, exc)
            tabular.invalidate_doc(record.doc_id)
            tabular.sync_from_stores(chroma_store=chroma, bm25_index=bm25, registry=registry)
        insights_store: list[dict[str, Any]] = st.session_state.get("upload_insights", [])
        st.session_state["upload_insights"] = [
            item
            for item in insights_store
            if item.get("doc_id") != record.doc_id
            and (bool(item.get("doc_id")) or item.get("file_name") != record.file_name)
        ]
        current_filter: list[str] = st.session_state.get("doc_filter_ids", [])
        if record.doc_id in current_filter:
            st.session_state["doc_filter_ids"] = [d for d in current_filter if d != record.doc_id]
        if "session_answer_cache" in st.session_state:
            st.session_state["session_answer_cache"].invalidate()
        st.session_state["sidebar_notice"] = ("success", f"Deleted {display_label}.")
        st.rerun()
    except Exception as exc:
        st.sidebar.error(f"Failed to delete {display_label}: {exc}")


def _handle_reindex_document(
    record: DocRecord,
    *,
    settings: Settings,
    registry: DocumentRegistry,
    bm25: BM25Index,
    tabular: TabularEngine,
) -> None:
    """Re-index an existing registered document from its stored path or upload_dir."""
    display_label = record.display_name or record.file_name
    chroma, chroma_err = resolve_optional_chroma(settings)
    if chroma is None:
        st.sidebar.error(chroma_err or "Vector store unavailable; cannot re-index.")
        return

    candidate_paths = []
    if record.source_path:
        candidate_paths.append(Path(record.source_path))
    candidate_paths.append(settings.upload_dir / record.file_name)

    target_path = next((p for p in candidate_paths if p.exists()), None)
    if target_path is None:
        st.sidebar.error(
            f"Source file for {display_label} was not found on disk; please re-upload it."
        )
        return

    try:
        indexer = Indexer(chroma, bm25, registry, settings=settings)
        chunk_count = indexer.index_file(target_path, force=True, display_name=display_label)
        tabular.sync_from_stores(chroma_store=chroma, bm25_index=bm25, registry=registry)
        if "session_answer_cache" in st.session_state:
            st.session_state["session_answer_cache"].invalidate()
        st.session_state["sidebar_notice"] = (
            "success",
            f"Re-indexed {display_label} ({_format_chunk_count(chunk_count)}).",
        )
        st.rerun()
    except Exception as exc:
        st.sidebar.error(f"Failed to re-index {display_label}: {exc}")


def render_sidebar(
    *,
    settings: Settings,
    registry: DocumentRegistry | None = None,
    bm25: BM25Index | None = None,
    tabular: TabularEngine | None = None,
    api_client: CiteWiseAPIClient | None = None,
    api_url_error: str | None = None,
) -> list[str]:
    """Render the CiteWise sidebar and return selected ``doc_filter_ids``."""
    is_api_mode = api_client is not None or api_url_error is not None
    with st.sidebar:
        st.title("CiteWise")
        caption = "Grounded document & tabular Q&A"
        if is_api_mode:
            caption += " · FastAPI mode"
        st.caption(caption)

        sidebar_notice = st.session_state.pop("sidebar_notice", None)
        if sidebar_notice:
            level, msg = sidebar_notice
            if level == "success":
                st.success(msg)
            else:
                st.error(msg)

        if api_url_error:
            st.error(api_url_error)

        # ── Multi-file uploader ──
        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "PDF, DOCX, TXT, CSV, or XLSX",
            accept_multiple_files=True,
            key="file_uploader",
            help=(
                f"Allowed file types: {ALLOWED_EXTENSIONS_LABEL}. "
                "Empty or unsupported files are rejected with a clear message."
            ),
        )
        st.caption(f"Supported: {ALLOWED_EXTENSIONS_LABEL} · Non-empty files only")
        if uploaded_files and not api_url_error:
            _process_uploads(
                uploaded_files,
                settings=settings,
                registry=registry,
                bm25=bm25,
                tabular=tabular,
                api_client=api_client,
            )
        elif not uploaded_files:
            st.session_state["processed_uploads"] = set()
            st.session_state["upload_notices"] = []

        st.divider()

        # ── Indexed documents list ──
        st.subheader("Indexed Documents")
        records: list[DocRecord] = []
        if api_client is not None:
            try:
                records = api_client.list_documents()
            except CiteWiseAPIError as exc:
                st.error(f"Could not load documents from API: {exc}")
        elif registry is not None:
            records = registry.list_all()
        if not records:
            st.info("No documents indexed yet. Upload files above to get started.")
        else:
            if is_api_mode:
                st.caption("API mode: re-upload a file to update it (summaries run offline).")
            for rec in records:
                status_icon = {
                    DocStatus.INDEXED: "🟢",
                    DocStatus.PENDING: "🟡",
                    DocStatus.FAILED: "🔴",
                    DocStatus.DELETED: "⚪",
                }.get(rec.status, "⚪")
                with st.container():
                    display_label = rec.display_name or rec.file_name
                    safe_label = escape_markdown_text(display_label)
                    st.markdown(
                        f"**{status_icon} {safe_label}**  \n"
                        f"`{rec.status.value}` · {_format_chunk_count(rec.chunk_count)}"
                    )
                    if api_client is not None:
                        if st.button(
                            "Delete",
                            key=f"delete_{rec.doc_id}",
                            use_container_width=True,
                        ):
                            _handle_delete_document(
                                rec,
                                settings=settings,
                                registry=registry,
                                bm25=bm25,
                                tabular=tabular,
                                api_client=api_client,
                            )
                    elif registry is not None and bm25 is not None and tabular is not None:
                        col_re, col_del = st.columns(2)
                        if col_re.button(
                            "Re-index",
                            key=f"reindex_{rec.doc_id}",
                            use_container_width=True,
                        ):
                            _handle_reindex_document(
                                rec,
                                settings=settings,
                                registry=registry,
                                bm25=bm25,
                                tabular=tabular,
                            )
                        if col_del.button(
                            "Delete",
                            key=f"delete_{rec.doc_id}",
                            use_container_width=True,
                        ):
                            _handle_delete_document(
                                rec,
                                settings=settings,
                                registry=registry,
                                bm25=bm25,
                                tabular=tabular,
                            )

        st.divider()

        # ── Document filter ──
        st.subheader("Document Filter")
        indexed_docs = [r for r in records if r.status == DocStatus.INDEXED]
        name_by_id = {r.doc_id: (r.display_name or r.file_name) for r in indexed_docs}
        selected_doc_ids = st.multiselect(
            "Restrict answers to selected files",
            options=list(name_by_id.keys()),
            format_func=lambda did: name_by_id.get(did, did),
            key="doc_filter_ids",
            placeholder="All indexed documents",
        )

        st.divider()

        # ── Settings ──
        st.subheader("Settings")
        st.session_state.setdefault("web_fallback_enabled", False)
        if settings.local_mode:
            st.toggle(
                "Web search fallback (disabled in LOCAL_MODE)",
                value=False,
                disabled=True,
                key="web_fallback_local_disabled",
                help="LOCAL_MODE=true forces web search fallback off.",
            )
        else:
            st.toggle(
                "Web search fallback",
                key="web_fallback_enabled",
                help="When off, answers strictly use your uploaded documents.",
            )

        st.session_state.setdefault("top_k_final", int(settings.top_k_final))
        st.slider(
            "Top-K chunks",
            min_value=1,
            max_value=15,
            key="top_k_final",
            help="Maximum number of chunks kept after reranking.",
        )

        if is_api_mode:
            st.text_input(
                "Model override (API server)",
                key="api_model_override",
                placeholder="Use server default",
                help="Optional model name passed to the FastAPI backend.",
            )
        else:
            model_choices = model_options_for_settings(settings)
            if st.session_state.get("selected_model") not in model_choices:
                st.session_state["selected_model"] = (
                    settings.llm_model_name
                    if settings.llm_model_name in model_choices
                    else model_choices[0]
                )
            st.selectbox(
                f"Model ({settings.llm_provider})",
                options=model_choices,
                key="selected_model",
            )

        st.session_state.setdefault("use_api_backend", bool(settings.api_url.strip()))
        st.session_state.setdefault(
            "api_base_url",
            settings.api_url.strip() or "http://localhost:8000",
        )
        with st.expander(
            "Backend API (optional)",
            expanded=bool(settings.api_url.strip() or api_url_error),
        ):
            st.toggle(
                "Use FastAPI backend",
                key="use_api_backend",
                help="Route uploads, QA, and feedback to `make run-api` instead of local stores.",
            )
            st.text_input(
                "API Base URL",
                key="api_base_url",
                placeholder="http://localhost:8000",
            )
            st.text_input(
                "CiteWise API Key",
                type="password",
                key="session_citewise_api_key",
                placeholder="Optional X-API-Key header",
            )

        if not is_api_mode:
            llm_ok, llm_msg = check_provider_credentials(settings, kind="llm")
            emb_ok, emb_msg = check_provider_credentials(settings, kind="embeddings")
            with st.expander("API credentials (session only)", expanded=not (llm_ok and emb_ok)):
                if not llm_ok and llm_msg:
                    st.warning(llm_msg)
                elif not emb_ok and emb_msg:
                    st.warning(emb_msg)
                st.text_input(
                    "Google API Key",
                    type="password",
                    key="session_google_api_key",
                    placeholder="Optional override for this session",
                )
                st.text_input(
                    "OpenAI API Key",
                    type="password",
                    key="session_openai_api_key",
                    placeholder="Optional override for this session",
                )
                st.text_input(
                    "Anthropic API Key",
                    type="password",
                    key="session_anthropic_api_key",
                    placeholder="Optional override for this session",
                )
                st.text_input(
                    "Tavily API Key",
                    type="password",
                    key="session_tavily_api_key",
                    placeholder="Required for Tavily web search",
                )

        if st.button("New conversation", use_container_width=True, key="new_conv_btn"):
            st.session_state["thread_id"] = uuid.uuid4().hex
            st.session_state["messages"] = []
            st.rerun()

    return list(selected_doc_ids)
