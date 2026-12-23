"""LangGraph conditional edge functions for routing.

All routing functions are pure (no LLM calls); they read state fields
set by the nodes and return string route keys.

Edge topology (Phase 7):
  START -> condense_question -> route_question
  route_question -> {documents: retrieve, tabular: tabular_query, chitchat: generate}
  retrieve -> grade_documents
  grade_documents -> {generate, rewrite_query, web_search, not_found}
  rewrite_query -> retrieve  (loop)
  web_search -> generate
  generate -> verify_answer
  verify_answer -> {END, generate, not_found}
  tabular_query -> verify_answer
  not_found -> END
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from citewise.config import Settings, get_settings
from citewise.graph.state import GraphState

if TYPE_CHECKING:
    from collections.abc import Callable


# ── route_after_question ──────────────────────────────────────────


def route_after_question(state: GraphState) -> str:
    """Route after route_question node based on the classified route.

    Returns
    -------
    str
        "documents" | "tabular" | "chitchat"
    """
    return state.get("route", "documents")


def make_route_after_question() -> Callable[[GraphState], str]:
    """Create a route_after_question callable."""
    return route_after_question


# ── route_after_grading ───────────────────────────────────────────


def route_after_grading(
    state: GraphState,
    settings: Settings | None = None,
) -> str:
    """Route after grade_documents.

    Decision tree (checked in order):
    1. Enough relevant docs -> "generate"
    2. Not enough + retries remaining -> "rewrite_query"
    3. Not enough + retries exhausted + web enabled -> "web_search"
    4. Otherwise -> "not_found"

    Parameters
    ----------
    state:
        Current workflow state.
    settings:
        Optional Settings override for thresholds.

    Returns
    -------
    str
        Route target: "generate" | "rewrite_query" | "web_search" | "not_found".
    """
    s = settings or get_settings()
    relevant_docs = state.get("relevant_docs", [])
    retries = state.get("retries", 0)
    rerank_top_score = state.get("rerank_top_score")
    min_score = s.effective_rerank_min_score

    if min_score is not None and rerank_top_score is not None and rerank_top_score < min_score:
        if retries < s.max_retrieval_retries:
            return "rewrite_query"
        if s.web_fallback_enabled:
            return "web_search"
        return "not_found"

    if len(relevant_docs) >= s.min_relevant_docs:
        return "generate"
    if retries < s.max_retrieval_retries:
        return "rewrite_query"
    if s.web_fallback_enabled:
        return "web_search"
    return "not_found"


def make_route_after_grading(
    settings: Settings | None = None,
) -> Callable[[GraphState], str]:
    """Create a route_after_grading callable bound to specific settings."""
    s = settings or get_settings()

    def _route(state: GraphState) -> str:
        return route_after_grading(state, settings=s)

    return _route


# ── route_after_verify ────────────────────────────────────────────


def route_after_verify(
    state: GraphState,
    settings: Settings | None = None,
) -> str:
    """Route after verify_answer.

    Decision tree:
    1. Verified -> "END"
    2. Not verified + generation retries remaining -> "generate" (strict)
    3. Not verified + retries exhausted -> "not_found"

    Parameters
    ----------
    state:
        Current workflow state.
    settings:
        Optional Settings override.

    Returns
    -------
    str
        Route target: "__end__" | "generate" | "not_found".
    """
    from langgraph.graph import END

    s = settings or get_settings()
    verified = state.get("verified", True)
    generation_retries = state.get("generation_retries", 0)

    if verified:
        return END
    if generation_retries < s.max_generation_retries:
        return "generate"
    return "not_found"


def make_route_after_verify(
    settings: Settings | None = None,
) -> Callable[[GraphState], str]:
    """Create a route_after_verify callable bound to specific settings."""
    s = settings or get_settings()

    def _route(state: GraphState) -> str:
        return route_after_verify(state, settings=s)

    return _route
