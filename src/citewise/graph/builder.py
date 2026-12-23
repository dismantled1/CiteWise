"""Builds and compiles the LangGraph workflow.

Full graph topology (Phase 7):
  START -> condense_question -> route_question
  route_question -> {documents: retrieve, tabular: tabular_query, chitchat: generate}
  retrieve -> grade_documents
  grade_documents -[conditional]-> {generate, rewrite_query, web_search, not_found}
  rewrite_query -> retrieve           (retry loop, capped by max_retrieval_retries)
  web_search -> generate
  generate -> verify_answer
  verify_answer -[conditional]-> {END, generate, not_found}
  tabular_query -> verify_answer
  not_found -> END
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from citewise.config import Settings, get_settings
from citewise.graph.edges import (
    make_route_after_grading,
    make_route_after_question,
    make_route_after_verify,
)
from citewise.graph.nodes import GraphNodes
from citewise.graph.state import GraphState
from citewise.observability import build_tracing_callbacks
from citewise.schemas import AnswerResult

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langgraph.graph.state import CompiledStateGraph

    from citewise.ingestion.registry import DocumentRegistry
    from citewise.retrieval.bm25 import BM25Index
    from citewise.retrieval.reranker import BaseReranker
    from citewise.retrieval.tabular import TabularEngine
    from citewise.retrieval.vector_store import ChromaStore

logger = logging.getLogger(__name__)


def create_sqlite_checkpointer(db_path: str | Path | None = None) -> SqliteSaver:
    """Create and initialize a persistent SQLite checkpointer."""
    s = get_settings()
    path = Path(db_path or s.sqlite_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def build_graph(
    chroma_store: ChromaStore | None = None,
    llm: BaseChatModel | None = None,
    fast_llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    settings: Settings | None = None,
    bm25_index: BM25Index | None = None,
    reranker: BaseReranker | None = None,
    tabular_engine: TabularEngine | None = None,
    registry: DocumentRegistry | None = None,
) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
    """Build and compile the CiteWise LangGraph workflow.

    Parameters
    ----------
    chroma_store:
        Optional ChromaStore instance for retrieval.
    llm:
        Optional BaseChatModel for generation and verification.
    fast_llm:
        Optional BaseChatModel for routing and grading (small/fast model).
    checkpointer:
        Optional checkpointer; defaults to persistent SQLite checkpointer.
    settings:
        Optional Settings override.

    Returns
    -------
    CompiledStateGraph
        The runnable compiled workflow.
    """
    s = settings or get_settings()
    nodes = GraphNodes(
        chroma_store=chroma_store,
        llm=llm,
        fast_llm=fast_llm,
        settings=s,
        bm25_index=bm25_index,
        reranker=reranker,
        tabular_engine=tabular_engine,
        registry=registry,
    )

    # Routing functions bound to settings
    route_question_fn = make_route_after_question()
    route_grading_fn = make_route_after_grading(settings=s)
    route_verify_fn = make_route_after_verify(settings=s)

    workflow = StateGraph(GraphState)

    # ── Add nodes ──
    workflow.add_node("condense_question", nodes.condense_question)
    workflow.add_node("route_question", nodes.route_question)
    workflow.add_node("retrieve", nodes.retrieve)
    workflow.add_node("grade_documents", nodes.grade_documents)
    workflow.add_node("rewrite_query", nodes.rewrite_query)
    workflow.add_node("web_search", nodes.web_search)
    workflow.add_node("generate", nodes.generate)
    workflow.add_node("verify_answer", nodes.verify_answer)
    workflow.add_node("tabular_query", nodes.tabular_query)
    workflow.add_node("not_found", nodes.not_found)

    # ── Entry ──
    workflow.add_edge(START, "condense_question")
    workflow.add_edge("condense_question", "route_question")

    # ── Route after classification ──
    workflow.add_conditional_edges(
        "route_question",
        route_question_fn,
        {
            "documents": "retrieve",
            "tabular": "tabular_query",
            "chitchat": "generate",
        },
    )

    # ── Document retrieval path ──
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        route_grading_fn,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "web_search": "web_search",
            "not_found": "not_found",
        },
    )

    # ── Retry loop ──
    workflow.add_edge("rewrite_query", "retrieve")

    # ── Web search feeds generate ──
    workflow.add_edge("web_search", "generate")

    # ── Tabular path ──
    workflow.add_edge("tabular_query", "verify_answer")

    # ── Generate -> verify ──
    workflow.add_edge("generate", "verify_answer")

    # ── Verify conditional exit ──
    workflow.add_conditional_edges(
        "verify_answer",
        route_verify_fn,
        {
            END: END,
            "generate": "generate",
            "not_found": "not_found",
        },
    )

    # ── Terminal ──
    workflow.add_edge("not_found", END)

    if checkpointer is None:
        checkpointer = create_sqlite_checkpointer(s.sqlite_db_path)

    app = workflow.compile(checkpointer=checkpointer)
    logger.info("Compiled LangGraph workflow (Phase 7) successfully")
    return app


def build_initial_state(
    question: str,
    chat_history: list[tuple[str, str]] | None = None,
    doc_filter: list[str] | None = None,
) -> GraphState:
    """Create initial GraphState for a single user turn."""
    return {
        "question": question,
        "chat_history": chat_history or [],
        "standalone_query": "",
        "route": "",
        "doc_filter": doc_filter or [],
        "documents": [],
        "relevant_docs": [],
        "retrieved_count": 0,
        "passed_count": 0,
        "rerank_top_score": None,
        "web_results": [],
        "used_web": False,
        "answer": "",
        "citations": [],
        "cited_docs": [],
        "confidence": 0.0,
        "strict_generation": False,
        "retries": 0,
        "generation_retries": 0,
        "verified": False,
        "trace": [],
    }


def answer_from_state(question: str, final_state: Mapping[str, Any]) -> AnswerResult:
    """Convert a completed GraphState dictionary into an AnswerResult."""
    return AnswerResult(
        question=question,
        answer=str(final_state.get("answer", "")),
        citations=list(final_state.get("citations", [])),
        confidence=float(final_state.get("confidence", 0.0)),
        used_web=bool(final_state.get("used_web", False)),
        trace=list(final_state.get("trace", [])),
        route=str(final_state.get("route", "")),
        retrieved_count=int(final_state.get("retrieved_count", 0)),
        passed_count=int(final_state.get("passed_count", 0)),
        retries=int(final_state.get("retries", 0)),
        generation_retries=int(final_state.get("generation_retries", 0)),
    )


_MAX_RESTORED_HISTORY_TURNS = 20


def _restore_thread_history(
    compiled_app: CompiledStateGraph[GraphState, None, GraphState, GraphState],
    config: RunnableConfig,
) -> list[tuple[str, str]]:
    """Recover prior ``(question, answer)`` turns from checkpointer state."""
    try:
        snapshot = compiled_app.get_state(config)
    except Exception:
        return []
    values = getattr(snapshot, "values", None)
    if not isinstance(values, Mapping):
        return []
    history = [
        (str(pair[0]), str(pair[1]))
        for pair in (values.get("chat_history") or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    prev_q = str(values.get("question") or "").strip()
    prev_a = str(values.get("answer") or "").strip()
    if prev_q and prev_a and (not history or history[-1] != (prev_q, prev_a)):
        history.append((prev_q, prev_a))
    return history[-_MAX_RESTORED_HISTORY_TURNS:]


def graph_answer(
    question: str,
    chat_history: list[tuple[str, str]] | None = None,
    thread_id: str | None = None,
    app: CompiledStateGraph[GraphState, None, GraphState, GraphState] | None = None,
    chroma_store: ChromaStore | None = None,
    llm: BaseChatModel | None = None,
    fast_llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    settings: Settings | None = None,
    bm25_index: BM25Index | None = None,
    reranker: BaseReranker | None = None,
    tabular_engine: TabularEngine | None = None,
    registry: DocumentRegistry | None = None,
    doc_filter: list[str] | None = None,
) -> AnswerResult:
    """Run the workflow end to end and return an AnswerResult."""
    s = settings or get_settings()
    compiled_app = app or build_graph(
        chroma_store=chroma_store,
        llm=llm,
        fast_llm=fast_llm,
        checkpointer=checkpointer,
        settings=s,
        bm25_index=bm25_index,
        reranker=reranker,
        tabular_engine=tabular_engine,
        registry=registry,
    )

    tid = thread_id or uuid.uuid4().hex
    callbacks, _telemetry = build_tracing_callbacks(s)
    config: RunnableConfig = {
        "configurable": {"thread_id": tid},
        "recursion_limit": s.graph_recursion_limit,
        "callbacks": callbacks,
    }
    effective_history = (
        chat_history
        if chat_history is not None
        else (_restore_thread_history(compiled_app, config) if thread_id else [])
    )
    initial_state = build_initial_state(
        question,
        chat_history=effective_history,
        doc_filter=doc_filter,
    )
    final_state = compiled_app.invoke(initial_state, config=config)
    return answer_from_state(question, final_state)


def stream_graph_events(
    question: str,
    *,
    app: CompiledStateGraph[GraphState, None, GraphState, GraphState],
    chat_history: list[tuple[str, str]] | None = None,
    thread_id: str | None = None,
    doc_filter: list[str] | None = None,
    settings: Settings | None = None,
) -> Iterator[tuple[str, Any]]:
    """Stream ``(event_type, payload)`` pairs from compiled graph execution.

    Yields ``("node", node_name)`` after each node finishes, followed by
    ``("result", AnswerResult)`` once the full graph terminates.
    """
    s = settings or get_settings()
    tid = thread_id or uuid.uuid4().hex
    callbacks, _telemetry = build_tracing_callbacks(s)
    config: RunnableConfig = {
        "configurable": {"thread_id": tid},
        "recursion_limit": s.graph_recursion_limit,
        "callbacks": callbacks,
    }
    effective_history = (
        chat_history
        if chat_history is not None
        else (_restore_thread_history(app, config) if thread_id else [])
    )
    initial_state = build_initial_state(
        question,
        chat_history=effective_history,
        doc_filter=doc_filter,
    )
    for chunk in app.stream(initial_state, config=config, stream_mode="updates"):
        if isinstance(chunk, dict):
            for node_name in chunk:
                yield ("node", str(node_name))

    snapshot = app.get_state(config)
    yield ("result", answer_from_state(question, snapshot.values))
