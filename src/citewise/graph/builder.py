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
from citewise.schemas import AnswerResult

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langgraph.graph.state import CompiledStateGraph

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
) -> AnswerResult:
    """Run the workflow end to end and return an AnswerResult.

    Parameters
    ----------
    question:
        The question to answer.
    chat_history:
        Optional list of (human, assistant) turn pairs for follow-up condensation.
    thread_id:
        Conversation thread ID for checkpointing; generated if None.
    app:
        CompiledStateGraph instance; built if None.
    chroma_store:
        ChromaStore for retrieval if building a new graph.
    llm:
        BaseChatModel for generation if building a new graph.
    fast_llm:
        Fast BaseChatModel for routing/grading if building a new graph.
    checkpointer:
        Checkpointer if building a new graph.
    settings:
        Settings override.

    Returns
    -------
    AnswerResult
        The grounded answer with citations and trace.
    """
    s = settings or get_settings()
    compiled_app = app or build_graph(
        chroma_store=chroma_store,
        llm=llm,
        fast_llm=fast_llm,
        checkpointer=checkpointer,
        settings=s,
    )

    tid = thread_id or uuid.uuid4().hex
    config: RunnableConfig = {"configurable": {"thread_id": tid}}

    initial_state: GraphState = {
        "question": question,
        "chat_history": chat_history or [],
        "standalone_query": "",
        "route": "",
        "documents": [],
        "relevant_docs": [],
        "web_results": [],
        "used_web": False,
        "answer": "",
        "citations": [],
        "confidence": 0.0,
        "strict_generation": False,
        "retries": 0,
        "generation_retries": 0,
        "verified": False,
        "trace": [],
    }

    final_state = compiled_app.invoke(initial_state, config=config)

    return AnswerResult(
        question=question,
        answer=final_state.get("answer", ""),
        citations=final_state.get("citations", []),
        confidence=final_state.get("confidence", 0.0),
        used_web=final_state.get("used_web", False),
        trace=final_state.get("trace", []),
    )
