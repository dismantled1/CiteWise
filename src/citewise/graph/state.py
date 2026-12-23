"""LangGraph state definition for the CiteWise QA workflow.

The ``GraphState`` TypedDict carries data through every node.  Each field
matches the SPEC: question, chat_history, standalone_query, route,
documents, relevant_docs, web_results, used_web, answer, citations,
confidence, retries, generation_retries, verified, trace.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document

from citewise.schemas import Citation


class GraphState(TypedDict, total=False):
    """State passed through the LangGraph workflow.

    All fields are optional (``total=False``) so nodes only need to
    return the keys they update.
    """

    # ── Input ──
    question: str
    chat_history: list[tuple[str, str]]

    # ── Query processing ──
    standalone_query: str
    route: str  # "documents" | "tabular" | "chitchat"
    doc_filter: list[str]  # Optional list of doc_ids to restrict retrieval/tabular queries

    # ── Retrieval ──
    documents: list[Document]
    relevant_docs: list[Document]
    retrieved_count: int
    passed_count: int
    rerank_top_score: float | None
    web_results: list[Document]
    used_web: bool

    # ── Generation ──
    answer: str
    citations: list[Citation]
    cited_docs: list[Document]  # Cited docs ordered 1..m matching remapped [n] markers
    confidence: float
    strict_generation: bool  # True when verify_answer requested stricter retry

    # ── Control flow ──
    retries: int  # retrieval retry counter
    generation_retries: int  # generation retry counter (verify_answer)
    verified: bool  # whether verify_answer approved the answer
    trace: list[str]
