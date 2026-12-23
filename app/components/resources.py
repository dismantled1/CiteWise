"""Cached resource loaders and settings/credential helpers for Streamlit."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import streamlit as st

from citewise.config import Settings, get_settings
from citewise.feedback import FeedbackStore
from citewise.graph.builder import create_sqlite_checkpointer
from citewise.ingestion.registry import DocumentRegistry
from citewise.llm import (
    check_provider_credentials as _shared_check_credentials,
)
from citewise.llm import (
    get_embeddings,
    get_fast_llm,
    get_llm,
)
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.reranker import BaseReranker, get_reranker
from citewise.retrieval.tabular import TabularEngine
from citewise.retrieval.vector_store import ChromaStore

from .api_client import CiteWiseAPIClient

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models import BaseChatModel
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph.state import CompiledStateGraph

    from citewise.graph.state import GraphState

logger = logging.getLogger(__name__)

_MODEL_OPTIONS_BY_PROVIDER: dict[str, list[str]] = {
    "google": [
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
        "gemini-1.5-pro",
    ],
    "openai": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
    "anthropic": ["claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"],
    "ollama": ["llama3.2", "qwen2.5", "mistral"],
}


class ConfigurationError(RuntimeError):
    """Raised cleanly when required provider credentials are missing."""


def format_chunk_count(count: int) -> str:
    """Return grammatically correct singular/plural chunk label."""
    return "1 chunk" if count == 1 else f"{count} chunks"


def model_options_for_settings(settings: Settings) -> list[str]:
    """Return curated selectable chat models for the configured provider."""
    provider = settings.llm_provider.lower()
    options = list(_MODEL_OPTIONS_BY_PROVIDER.get(provider, []))
    if settings.llm_model_name and settings.llm_model_name not in options:
        options.insert(0, settings.llm_model_name)
    return options or [settings.llm_model_name]


def check_provider_credentials(
    settings: Settings,
    *,
    kind: Literal["llm", "embeddings"] = "llm",
) -> tuple[bool, str | None]:
    """Verify whether credentials exist for the configured LLM or embedding provider."""
    return _shared_check_credentials(
        settings,
        kind=kind,
        hint_suffix="Set it in .env or enter it under API credentials in the sidebar.",
    )


def _api_key_fingerprint(settings: Settings) -> str:
    """Short non-reversible hash so cache keys invalidate without storing raw secrets."""
    combined = "|".join(
        [
            settings.google_api_key,
            settings.openai_api_key,
            settings.anthropic_api_key,
            settings.tavily_api_key,
        ]
    )
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:12]


@st.cache_resource(show_spinner=False)
def get_base_settings() -> Settings:
    """Load application Settings once per server process."""
    return get_settings()


@st.cache_resource(show_spinner=False)
def get_core_stores(
    bm25_path: str,
    sqlite_path: str,
) -> dict[str, Any]:
    """Create cached SQLite registry, feedback store, BM25, DuckDB, and checkpointer."""
    base = get_base_settings()
    registry = DocumentRegistry(db_path=sqlite_path)
    feedback = FeedbackStore(db_path=sqlite_path)
    bm25 = BM25Index(persist_path=bm25_path, settings=base)
    tabular = TabularEngine(settings=base)
    checkpointer: SqliteSaver = create_sqlite_checkpointer(sqlite_path)
    return {
        "registry": registry,
        "feedback": feedback,
        "bm25": bm25,
        "tabular": tabular,
        "checkpointer": checkpointer,
    }


@st.cache_resource(show_spinner=False)
def get_cached_reranker(
    provider: str,
    model_name: str,
    api_key_fingerprint: str,
    api_url: str,
    timeout: int,
    _api_key: str,
) -> tuple[BaseReranker | None, str | None]:
    """Load cross-encoder reranker once (raw API key excluded from cache key)."""
    s = get_base_settings().model_copy(
        update={
            "reranker_provider": provider,
            "reranker_model_name": model_name,
            "reranker_api_key": _api_key,
            "reranker_api_url": api_url,
            "reranker_timeout": timeout,
        }
    )
    try:
        return get_reranker(s), None
    except Exception as exc:
        msg = f"Failed to initialize reranker ({provider}): {exc}"
        logger.warning(msg)
        return None, msg


@st.cache_resource(max_entries=4, show_spinner=False)
def get_cached_chroma_store(
    embedding_provider: str,
    embedding_model_name: str,
    chroma_dir: str,
    ollama_base_url: str,
    key_fingerprint: str,
    _google_api_key: str,
    _openai_api_key: str,
) -> ChromaStore:
    """Load embedding model and ChromaStore once per config (secrets excluded from key)."""
    s = get_base_settings().model_copy(
        update={
            "embedding_provider": embedding_provider,
            "embedding_model_name": embedding_model_name,
            "chroma_dir": Path(chroma_dir),
            "ollama_base_url": ollama_base_url,
            "google_api_key": _google_api_key,
            "openai_api_key": _openai_api_key,
        }
    )
    ok, msg = check_provider_credentials(s, kind="embeddings")
    if not ok:
        raise ConfigurationError(msg or "Embedding provider credentials missing.")

    # Release any cached embedding-free handle so a single PersistentClient stays open.
    get_cached_raw_chroma_store.clear()
    emb: Embeddings = get_embeddings(s)
    return ChromaStore(embedding_fn=emb, chroma_dir=chroma_dir, settings=s)


@st.cache_resource(max_entries=8, show_spinner=False)
def get_cached_llms(
    llm_provider: str,
    model_name: str,
    fast_model_name: str,
    ollama_base_url: str,
    key_fingerprint: str,
    _google_api_key: str,
    _openai_api_key: str,
    _anthropic_api_key: str,
) -> tuple[BaseChatModel, BaseChatModel]:
    """Load primary and fast chat models once per config (secrets excluded from key)."""
    s = get_base_settings().model_copy(
        update={
            "llm_provider": llm_provider,
            "llm_model_name": model_name,
            "fast_model_name": fast_model_name,
            "ollama_base_url": ollama_base_url,
            "google_api_key": _google_api_key,
            "openai_api_key": _openai_api_key,
            "anthropic_api_key": _anthropic_api_key,
        }
    )
    ok, msg = check_provider_credentials(s, kind="llm")
    if not ok:
        raise ConfigurationError(msg or "LLM provider credentials missing.")

    return get_llm(s), get_fast_llm(s)


@st.cache_resource(max_entries=8, show_spinner=False)
def get_cached_graph(
    llm_provider: str,
    model_name: str,
    fast_model_name: str,
    embedding_provider: str,
    embedding_model_name: str,
    chroma_dir: str,
    bm25_path: str,
    sqlite_path: str,
    ollama_base_url: str,
    top_k_final: int,
    web_fallback_enabled: bool,
    use_hybrid: bool,
    use_reranker: bool,
    use_parent_child: bool,
    key_fingerprint: str,
    _google_api_key: str,
    _openai_api_key: str,
    _anthropic_api_key: str,
    _tavily_api_key: str,
) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
    """Compile and cache the LangGraph workflow (secrets excluded from cache key)."""
    from citewise.graph.builder import build_graph

    base = get_base_settings()
    top_k_candidates = max(base.top_k_candidates, top_k_final * 4)
    effective_settings = base.model_copy(
        update={
            "llm_provider": llm_provider,
            "llm_model_name": model_name,
            "fast_model_name": fast_model_name,
            "embedding_provider": embedding_provider,
            "embedding_model_name": embedding_model_name,
            "chroma_dir": Path(chroma_dir),
            "bm25_index_path": Path(bm25_path),
            "sqlite_db_path": Path(sqlite_path),
            "ollama_base_url": ollama_base_url,
            "top_k_final": top_k_final,
            "top_k_candidates": top_k_candidates,
            "web_fallback_enabled": web_fallback_enabled,
            "use_hybrid": use_hybrid,
            "use_reranker": use_reranker,
            "use_parent_child": use_parent_child,
            "google_api_key": _google_api_key,
            "openai_api_key": _openai_api_key,
            "anthropic_api_key": _anthropic_api_key,
            "tavily_api_key": _tavily_api_key,
        }
    )

    stores = get_core_stores(bm25_path, sqlite_path)
    chroma = get_cached_chroma_store(
        embedding_provider,
        embedding_model_name,
        chroma_dir,
        ollama_base_url,
        key_fingerprint,
        _google_api_key,
        _openai_api_key,
    )
    llm, fast_llm = get_cached_llms(
        llm_provider,
        model_name,
        fast_model_name,
        ollama_base_url,
        key_fingerprint,
        _google_api_key,
        _openai_api_key,
        _anthropic_api_key,
    )
    reranker_fp = hashlib.sha256(effective_settings.reranker_api_key.encode("utf-8")).hexdigest()[
        :12
    ]
    reranker: BaseReranker | None = None
    if use_reranker:
        reranker, reranker_err = get_cached_reranker(
            effective_settings.reranker_provider,
            effective_settings.reranker_model_name,
            reranker_fp,
            effective_settings.reranker_api_url,
            effective_settings.reranker_timeout,
            effective_settings.reranker_api_key,
        )
        if reranker is None:
            raise ConfigurationError(
                reranker_err or "Reranker is enabled but could not be initialized."
            )

    return build_graph(
        chroma_store=chroma,
        llm=llm,
        fast_llm=fast_llm,
        checkpointer=stores["checkpointer"],
        settings=effective_settings,
        bm25_index=stores["bm25"],
        reranker=reranker,
        tabular_engine=stores["tabular"],
        registry=stores["registry"],
    )


def _same_origin(url_a: str, url_b: str) -> bool:
    """Return True iff both URLs have matching non-empty ``(scheme, netloc)``."""
    pa = urlparse(url_a.strip())
    pb = urlparse(url_b.strip())
    return bool(pa.scheme and pa.netloc) and (
        pa.scheme.lower(),
        pa.netloc.lower(),
    ) == (pb.scheme.lower(), pb.netloc.lower())


@st.cache_resource(max_entries=4, show_spinner=False)
def get_cached_api_client(
    base_url: str,
    api_key_fingerprint: str,
    _api_key: str,
) -> CiteWiseAPIClient:
    """Cache pooled ``CiteWiseAPIClient`` per URL (raw key excluded from cache key)."""
    return CiteWiseAPIClient(base_url, api_key=_api_key)


def build_effective_settings(base: Settings) -> Settings:
    """Apply user-selected sidebar settings and session credentials cleanly."""
    updates: dict[str, Any] = {}

    if "selected_model" in st.session_state and st.session_state.selected_model:
        updates["llm_model_name"] = st.session_state.selected_model
    if "top_k_final" in st.session_state:
        tk = int(st.session_state.top_k_final)
        updates["top_k_final"] = tk
        updates["top_k_candidates"] = max(base.top_k_candidates, tk * 4)
    if "web_fallback_enabled" in st.session_state:
        updates["web_fallback_enabled"] = (
            False if base.local_mode else bool(st.session_state.web_fallback_enabled)
        )
    if base.local_mode:
        updates["web_fallback_enabled"] = False

    # Optional per-session API key overrides (never persisted to disk)
    for field_name, ss_key in (
        ("google_api_key", "session_google_api_key"),
        ("openai_api_key", "session_openai_api_key"),
        ("anthropic_api_key", "session_anthropic_api_key"),
        ("tavily_api_key", "session_tavily_api_key"),
    ):
        val = str(st.session_state.get(ss_key, "")).strip()
        if val:
            updates[field_name] = val

    target_api_url = base.api_url.strip()
    if "use_api_backend" in st.session_state:
        if bool(st.session_state["use_api_backend"]):
            raw_url = str(st.session_state.get("api_base_url", "") or base.api_url).strip()
            target_api_url = raw_url or "http://localhost:8000"
        else:
            target_api_url = ""
    updates["api_url"] = target_api_url

    # Prevent leaking env API_KEY to a user-changed origin in the sidebar.
    session_cw_key = str(st.session_state.get("session_citewise_api_key", "")).strip()
    if session_cw_key:
        updates["api_key"] = session_cw_key
    elif target_api_url and not _same_origin(target_api_url, base.api_url):
        updates["api_key"] = ""

    return base.model_copy(update=updates) if updates else base


@st.cache_resource(max_entries=4, show_spinner=False)
def get_cached_raw_chroma_store(
    chroma_dir: str,
    collection_name: str = "citewise",
) -> ChromaStore:
    """Open ChromaStore without embeddings for metadata/delete operations."""
    return ChromaStore(
        embedding_fn=None,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
    )


def resolve_chroma_for_delete(settings: Settings) -> ChromaStore:
    """Return active ChromaStore if configured, otherwise an embedding-free handle."""
    chroma, _err = resolve_optional_chroma(settings)
    if chroma is not None:
        return chroma
    return get_cached_raw_chroma_store(str(settings.chroma_dir))


def resolve_optional_chroma(settings: Settings) -> tuple[ChromaStore | None, str | None]:
    """Return cached ChromaStore if configured, or (None, friendly_message)."""
    try:
        chroma = get_cached_chroma_store(
            settings.embedding_provider,
            settings.embedding_model_name,
            str(settings.chroma_dir),
            settings.ollama_base_url,
            _api_key_fingerprint(settings),
            settings.google_api_key,
            settings.openai_api_key,
        )
        return chroma, None
    except ConfigurationError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Could not initialize vector store: {exc}"


def resolve_optional_llm(settings: Settings) -> tuple[BaseChatModel | None, str | None]:
    """Return cached primary chat LLM if configured, or (None, friendly_message)."""
    try:
        llm, _fast = get_cached_llms(
            settings.llm_provider,
            settings.llm_model_name,
            settings.fast_model_name,
            settings.ollama_base_url,
            _api_key_fingerprint(settings),
            settings.google_api_key,
            settings.openai_api_key,
            settings.anthropic_api_key,
        )
        return llm, None
    except ConfigurationError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Could not initialize LLM: {exc}"


def resolve_compiled_graph(
    settings: Settings,
) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
    """Return cached compiled graph for *settings* or raise ConfigurationError."""
    return get_cached_graph(
        settings.llm_provider,
        settings.llm_model_name,
        settings.fast_model_name,
        settings.embedding_provider,
        settings.embedding_model_name,
        str(settings.chroma_dir),
        str(settings.bm25_index_path),
        str(settings.sqlite_db_path),
        settings.ollama_base_url,
        settings.top_k_final,
        settings.web_fallback_enabled,
        settings.use_hybrid,
        settings.use_reranker,
        settings.use_parent_child,
        _api_key_fingerprint(settings),
        settings.google_api_key,
        settings.openai_api_key,
        settings.anthropic_api_key,
        settings.tavily_api_key,
    )
