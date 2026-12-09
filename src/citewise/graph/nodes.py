"""LangGraph node functions for the CiteWise QA workflow.

Implements all graph nodes:
- ``condense_question``: rewrites follow-ups into standalone queries.
- ``route_question``: classifies question as documents/tabular/chitchat.
- ``retrieve``: fetches top candidates from ChromaDB.
- ``grade_documents``: grades retrieved chunks for relevance in parallel.
- ``rewrite_query``: improves the search query for a retry.
- ``web_search``: falls back to Tavily/DuckDuckGo when retrieval fails.
- ``generate``: generates grounded answer with inline citations.
- ``verify_answer``: checks the answer is grounded and addresses the question.
- ``tabular_query``: stub (full DuckDB impl in a later phase).
- ``not_found``: produces honest not-found answer when context is insufficient.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from citewise.config import Settings, get_settings
from citewise.graph.prompts import (
    CHITCHAT_SYSTEM,
    CHITCHAT_USER,
    CONDENSE_SYSTEM,
    CONDENSE_USER,
    GENERATE_STRICT_SYSTEM,
    GENERATE_STRICT_USER,
    GENERATE_SYSTEM,
    GENERATE_USER,
    GRADER_SYSTEM,
    GRADER_USER,
    NOT_FOUND_ANSWER,
    REWRITE_SYSTEM,
    REWRITE_USER,
    ROUTE_SYSTEM,
    ROUTE_USER,
    UNTRUSTED_DOC_PREFIX,
    UNTRUSTED_DOC_SUFFIX,
    UNTRUSTED_WEB_PREFIX,
    UNTRUSTED_WEB_SUFFIX,
    VERIFY_SYSTEM,
    VERIFY_USER,
)
from citewise.graph.state import GraphState
from citewise.llm import get_embeddings, get_fast_llm, get_llm
from citewise.retrieval.vector_store import ChromaStore
from citewise.schemas import AnswerResult, Citation
from citewise.web.search import get_web_client, web_results_to_documents

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

_ModelT = TypeVar("_ModelT", bound=BaseModel)

_CITE_RE = re.compile(r"\[(\d+)\]")

_NOT_FOUND_PHRASES = [
    "could not find",
    "not found",
    "cannot find",
    "no information",
    "not available",
    "don't have",
    "do not have",
    "not mentioned",
    "not contain",
    "unable to find",
]


# ── Pydantic models for structured LLM output ─────────────────────


class DocumentGrade(BaseModel):
    """Structured output for the document grading step."""

    relevant: bool = Field(
        description="Whether the document chunk contains information relevant to the question",
    )
    reason: str = Field(
        default="",
        description="Brief explanation for the grading decision",
    )


class RouteDecision(BaseModel):
    """Structured output for the route_question step."""

    route: Literal["documents", "tabular", "chitchat"] = Field(
        description="Classification of the question type",
    )


class VerifyResult(BaseModel):
    """Structured output for the verify_answer step."""

    grounded: bool = Field(
        description="Whether every factual claim in the answer is supported by the context",
    )
    addresses_question: bool = Field(
        description="Whether the answer actually addresses the user question",
    )
    reason: str = Field(default="", description="One-sentence explanation")


# ── Helper functions ──────────────────────────────────────────────


def _response_text(response: object) -> str:
    """Normalize a LangChain response or AIMessage content into plain text."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def _system_refused(answer: str) -> bool:
    """Return True if answer text indicates missing information."""
    lower = answer.lower()
    return any(phrase in lower for phrase in _NOT_FOUND_PHRASES)


def _format_context(docs: list[Document], *, wrap_untrusted: bool = True) -> str:
    """Format relevant documents into numbered context strings.

    When wrap_untrusted=True (default), wraps in security delimiters.
    """
    parts: list[str] = []
    for idx, doc in enumerate(docs, 1):
        file_name = doc.metadata.get("file_name", "unknown")
        page = doc.metadata.get("page", "")
        sheet = doc.metadata.get("sheet", "")
        url = doc.metadata.get("url", "")
        source_type = doc.metadata.get("source_type", "")
        if url and source_type == "web":
            loc = f", url: {url}"
        elif page:
            loc = f", page {page}"
        elif sheet:
            loc = f", sheet {sheet}"
        else:
            loc = ""
        parts.append(f"[{idx}] (source: {file_name}{loc})\n{doc.page_content}")
    raw = "\n\n".join(parts)
    if not wrap_untrusted:
        return raw
    if docs and docs[0].metadata.get("source_type") == "web":
        return UNTRUSTED_WEB_PREFIX + raw + UNTRUSTED_WEB_SUFFIX
    return UNTRUSTED_DOC_PREFIX + raw + UNTRUSTED_DOC_SUFFIX


def _extract_citations(
    answer_text: str,
    docs: list[Document],
) -> list[Citation]:
    """Extract [n] citation markers from answer text and map to documents."""
    cited_indices: list[int] = []
    for match in _CITE_RE.finditer(answer_text):
        idx = int(match.group(1))
        if 1 <= idx <= len(docs) and idx not in cited_indices:
            cited_indices.append(idx)

    citations: list[Citation] = []
    for idx in cited_indices:
        doc = docs[idx - 1]
        is_web = doc.metadata.get("source_type") == "web"
        url = str(doc.metadata.get("url") or "") or None
        page_raw = doc.metadata.get("page", "")
        page = None if is_web else (int(page_raw) if page_raw else None)
        source_file = (
            str(doc.metadata.get("title") or url or doc.metadata.get("file_name", "web"))
            if is_web
            else str(doc.metadata.get("file_name", "unknown"))
        )
        citations.append(
            Citation(
                source_file=source_file,
                page=page,
                snippet=doc.page_content[:200],
                is_web=is_web,
                url=url if is_web else None,
            )
        )
    return citations


def _grade_single_doc(
    doc: Document,
    question: str,
    llm: BaseChatModel,
) -> tuple[Document, bool, str]:
    """Grade a single document chunk for relevance to the question."""
    messages: list[BaseMessage] = [
        SystemMessage(content=GRADER_SYSTEM),
        HumanMessage(
            content=GRADER_USER.format(
                question=question,
                document=doc.page_content,
            )
        ),
    ]

    try:
        grader = llm.with_structured_output(DocumentGrade)
        res = grader.invoke(messages)
        if isinstance(res, DocumentGrade):
            return doc, res.relevant, res.reason
        if isinstance(res, dict):
            return doc, bool(res.get("relevant", False)), str(res.get("reason", ""))
    except Exception as exc:
        logger.debug("Structured grading error, falling back to raw output: %s", exc)

    try:
        res = llm.invoke(messages)
        content = _response_text(res)
        match = re.search(r"\{.*?\}", content, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            return doc, bool(parsed.get("relevant", False)), str(parsed.get("reason", ""))
    except Exception as exc:
        logger.warning("Document grading parsing failed: %s", exc)

    return doc, False, "Grading error"


def _invoke_structured(
    llm: BaseChatModel,
    schema: type[_ModelT],
    messages: Sequence[BaseMessage],
    fallback_field: str | None = None,
    fallback_value: object = None,
) -> _ModelT:
    """Invoke LLM with structured output; fall back to raw JSON, then defaults."""
    try:
        runner = llm.with_structured_output(schema)
        res = runner.invoke(list(messages))
        if isinstance(res, schema):
            return res
        if isinstance(res, dict):
            return schema(**res)
    except Exception as exc:
        logger.debug("Structured output error (%s): %s", schema.__name__, exc)

    try:
        res = llm.invoke(list(messages))
        content = _response_text(res)
        match = re.search(r"\{.*?\}", content, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return schema(**parsed)
    except Exception as exc:
        logger.debug("Structured JSON fallback error (%s): %s", schema.__name__, exc)

    if fallback_field and fallback_value is not None:
        try:
            return schema(**{fallback_field: fallback_value})
        except Exception:
            pass
    return schema()


# ── Main nodes class ──────────────────────────────────────────────


class GraphNodes:
    """Container for LangGraph nodes with configurable dependencies."""

    def __init__(
        self,
        chroma_store: ChromaStore | None = None,
        llm: BaseChatModel | None = None,
        fast_llm: BaseChatModel | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.chroma_store = chroma_store
        self.llm = llm
        self.fast_llm = fast_llm

    def _get_store(self) -> ChromaStore:
        if self.chroma_store is None:
            embedding_fn = get_embeddings(self.settings)
            self.chroma_store = ChromaStore(
                embedding_fn=embedding_fn,
                settings=self.settings,
            )
        return self.chroma_store

    def _get_llm(self) -> BaseChatModel:
        if self.llm is None:
            self.llm = get_llm(self.settings)
        return self.llm

    def _get_fast_llm(self) -> BaseChatModel:
        if self.fast_llm is None:
            self.fast_llm = get_fast_llm(self.settings)
        return self.fast_llm

    # ── condense_question ─────────────────────────────────────────

    def condense_question(self, state: GraphState) -> dict[str, Any]:
        """Rewrite a follow-up question into a standalone query.

        Skips the LLM call when there is no chat history.
        """
        question = state.get("question", "")
        chat_history = state.get("chat_history", [])
        trace = [*state.get("trace", []), "condense_question"]

        if not chat_history:
            return {"standalone_query": question, "trace": trace}

        history_str = "\n".join(
            f"Human: {h}\nAssistant: {a}" for h, a in chat_history
        )
        messages: list[BaseMessage] = [
            SystemMessage(content=CONDENSE_SYSTEM),
            HumanMessage(
                content=CONDENSE_USER.format(
                    chat_history=history_str,
                    question=question,
                )
            ),
        ]
        llm = self._get_fast_llm()
        try:
            response = llm.invoke(messages)
            condensed = _response_text(response).strip()
        except Exception as exc:
            logger.warning("condense_question LLM call failed: %s", exc)
            condensed = question

        return {"standalone_query": condensed or question, "trace": trace}

    # ── route_question ────────────────────────────────────────────

    def route_question(self, state: GraphState) -> dict[str, Any]:
        """Classify the question as documents, tabular, or chitchat."""
        query = state.get("standalone_query") or state.get("question", "")
        trace = [*state.get("trace", []), "route_question"]

        messages: list[BaseMessage] = [
            SystemMessage(content=ROUTE_SYSTEM),
            HumanMessage(content=ROUTE_USER.format(question=query)),
        ]
        llm = self._get_fast_llm()
        result = _invoke_structured(
            llm,
            RouteDecision,
            messages,
            fallback_field="route",
            fallback_value="documents",
        )
        route = result.route
        logger.info("route_question: %r -> %r", query, route)
        return {"route": route, "trace": trace}

    # ── retrieve ──────────────────────────────────────────────────

    def retrieve(self, state: GraphState) -> dict[str, Any]:
        """Retrieve top candidate documents from ChromaDB."""
        query = state.get("standalone_query") or state.get("question", "")
        store = self._get_store()
        k = self.settings.top_k_candidates
        results = store.similarity_search(query, k=k)
        documents = [doc for doc, _score in results]
        trace = [*state.get("trace", []), "retrieve"]
        logger.info("Retrieved %d candidate chunks for query: %s", len(documents), query)
        return {"documents": documents, "trace": trace}

    # ── grade_documents ───────────────────────────────────────────

    def grade_documents(self, state: GraphState) -> dict[str, Any]:
        """Grade retrieved documents in parallel, keeping relevant ones."""
        query = state.get("standalone_query") or state.get("question", "")
        documents = state.get("documents", [])
        llm = self._get_fast_llm()

        if not documents:
            trace = [*state.get("trace", []), "grade_documents"]
            return {"relevant_docs": [], "trace": trace}

        max_workers = min(10, len(documents))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(_grade_single_doc, doc, query, llm)
                for doc in documents
            ]
            graded = [f.result() for f in futures]

        relevant_docs = [doc for doc, is_rel, _reason in graded if is_rel]
        trace = [*state.get("trace", []), "grade_documents"]
        logger.info(
            "Graded %d documents -> %d relevant",
            len(documents),
            len(relevant_docs),
        )
        return {"relevant_docs": relevant_docs, "trace": trace}

    # ── rewrite_query ─────────────────────────────────────────────

    def rewrite_query(self, state: GraphState) -> dict[str, Any]:
        """Rewrite the standalone query to improve retrieval on retry."""
        query = state.get("standalone_query") or state.get("question", "")
        retries = state.get("retries", 0) + 1
        trace = [*state.get("trace", []), "rewrite_query"]

        messages: list[BaseMessage] = [
            SystemMessage(content=REWRITE_SYSTEM),
            HumanMessage(content=REWRITE_USER.format(question=query)),
        ]
        llm = self._get_fast_llm()
        try:
            response = llm.invoke(messages)
            rewritten = _response_text(response).strip()
        except Exception as exc:
            logger.warning("rewrite_query LLM call failed: %s", exc)
            rewritten = query

        logger.info("rewrite_query: %r -> %r (retry %d)", query, rewritten, retries)
        return {
            "standalone_query": rewritten or query,
            "retries": retries,
            "trace": trace,
        }

    # ── web_search ────────────────────────────────────────────────

    def web_search(self, state: GraphState) -> dict[str, Any]:
        """Fall back to web search when document retrieval is insufficient.

        Sends only the standalone/rewritten query — never document text.
        """
        query = state.get("standalone_query") or state.get("question", "")
        trace = [*state.get("trace", []), "web_search"]

        if not self.settings.web_fallback_enabled:
            logger.warning("web_search called but WEB_FALLBACK_ENABLED=False")
            return {"web_results": [], "used_web": False, "trace": trace}

        client = get_web_client(self.settings)
        raw_results = client.search(query, k=self.settings.top_k_final)
        web_docs = web_results_to_documents(raw_results)
        logger.info("web_search: %d results for query: %s", len(web_docs), query)
        return {
            "web_results": web_docs,
            "used_web": bool(web_docs),
            "trace": trace,
        }

    # ── generate ──────────────────────────────────────────────────

    def generate(self, state: GraphState) -> dict[str, Any]:
        """Generate grounded answer with citations, or chitchat reply."""
        if state.get("route") == "chitchat":
            return self.chitchat_generate(state)

        original_question = state.get("question", "")
        query = state.get("standalone_query") or original_question
        trace = [*state.get("trace", []), "generate"]
        strict = state.get("strict_generation", False)
        generation_retries = state.get("generation_retries", 0) + (1 if strict else 0)

        used_web = state.get("used_web", False)
        web_attempted = used_web or ("web_search" in state.get("trace", []))
        context_docs = (
            state.get("web_results", []) if web_attempted else state.get("relevant_docs", [])
        )

        if not context_docs:
            return {
                "answer": NOT_FOUND_ANSWER,
                "citations": [],
                "confidence": 0.0,
                "used_web": False,
                "generation_retries": generation_retries,
                "strict_generation": False,
                "trace": trace,
            }

        context = _format_context(context_docs)
        llm = self._get_llm()

        if strict:
            system_prompt = GENERATE_STRICT_SYSTEM
            user_template = GENERATE_STRICT_USER
        else:
            system_prompt = GENERATE_SYSTEM
            user_template = GENERATE_USER

        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=user_template.format(
                    context=context,
                    question=query,
                )
            ),
        ]
        response = llm.invoke(messages)
        answer_text = _response_text(response)

        citations = _extract_citations(answer_text, context_docs)
        if _system_refused(answer_text) or not citations:
            answer_text = NOT_FOUND_ANSWER
            citations = []
            confidence = 0.0
            final_used_web = False
        else:
            confidence = min(1.0, len(citations) / max(1, self.settings.top_k_final))
            final_used_web = bool(used_web)

        result = AnswerResult(
            question=original_question,
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            used_web=final_used_web,
            trace=trace,
        )

        return {
            "answer": result.answer,
            "citations": result.citations,
            "confidence": result.confidence,
            "used_web": result.used_web,
            "generation_retries": generation_retries,
            "strict_generation": False,
            "trace": trace,
        }

    # ── verify_answer ─────────────────────────────────────────────

    def verify_answer(self, state: GraphState) -> dict[str, Any]:
        """Verify the generated answer is grounded and addresses the question."""
        query = state.get("standalone_query") or state.get("question", "")
        answer = state.get("answer", "")
        trace = [*state.get("trace", []), "verify_answer"]

        if state.get("route") == "chitchat" or answer == NOT_FOUND_ANSWER or not answer:
            return {"verified": True, "strict_generation": False, "trace": trace}

        used_web = state.get("used_web", False)
        context_docs = (
            state.get("web_results", []) if used_web else state.get("relevant_docs", [])
        )
        context = _format_context(context_docs, wrap_untrusted=True)
        messages: list[BaseMessage] = [
            SystemMessage(content=VERIFY_SYSTEM),
            HumanMessage(
                content=VERIFY_USER.format(
                    question=query,
                    context=context,
                    answer=answer,
                )
            ),
        ]
        llm = self._get_llm()
        result = _invoke_structured(
            llm,
            VerifyResult,
            messages,
            fallback_field="grounded",
            fallback_value=True,
        )
        verified = result.grounded and result.addresses_question
        logger.info(
            "verify_answer: grounded=%s, addresses=%s, reason=%s",
            result.grounded,
            result.addresses_question,
            result.reason,
        )

        update: dict[str, Any] = {"verified": verified, "trace": trace}
        if not verified:
            update["strict_generation"] = True
        else:
            update["strict_generation"] = False
        return update

    # ── chitchat_generate ─────────────────────────────────────────

    def chitchat_generate(self, state: GraphState) -> dict[str, Any]:
        """Generate a conversational response (no document context needed)."""
        query = state.get("standalone_query") or state.get("question", "")
        trace = [*state.get("trace", []), "generate"]

        messages: list[BaseMessage] = [
            SystemMessage(content=CHITCHAT_SYSTEM),
            HumanMessage(content=CHITCHAT_USER.format(question=query)),
        ]
        llm = self._get_llm()
        try:
            response = llm.invoke(messages)
            answer = _response_text(response)
        except Exception as exc:
            logger.warning("chitchat_generate failed: %s", exc)
            answer = "I am here to help! Could you rephrase your question?"

        return {
            "answer": answer,
            "citations": [],
            "confidence": 1.0,
            "used_web": False,
            "trace": trace,
        }

    # ── tabular_query stub ────────────────────────────────────────

    def tabular_query(self, state: GraphState) -> dict[str, Any]:
        """Stub for tabular query node (full DuckDB impl in a later phase)."""
        query = state.get("standalone_query") or state.get("question", "")
        trace = [*state.get("trace", []), "tabular_query"]
        logger.info("tabular_query stub called for question: %s", query)
        return {
            "relevant_docs": [],
            "answer": NOT_FOUND_ANSWER,
            "citations": [],
            "confidence": 0.0,
            "trace": trace,
        }

    # ── not_found ─────────────────────────────────────────────────

    def not_found(self, state: GraphState) -> dict[str, Any]:
        """Produce an honest not-found answer when context is insufficient."""
        question = state.get("question", "")
        trace = [*state.get("trace", []), "not_found"]
        result = AnswerResult(
            question=question,
            answer=NOT_FOUND_ANSWER,
            citations=[],
            confidence=0.0,
            used_web=False,
            trace=trace,
        )
        return {
            "answer": result.answer,
            "citations": result.citations,
            "confidence": result.confidence,
            "trace": trace,
        }


# ── Module-level functions using default settings ─────────────────

_default_nodes = GraphNodes()


def condense_question(state: GraphState) -> dict[str, Any]:
    """Rewrite follow-up into a standalone query."""
    return _default_nodes.condense_question(state)


def route_question(state: GraphState) -> dict[str, Any]:
    """Classify the question as documents, tabular, or chitchat."""
    return _default_nodes.route_question(state)


def retrieve(state: GraphState) -> dict[str, Any]:
    """Retrieve candidate documents from vector store."""
    return _default_nodes.retrieve(state)


def grade_documents(state: GraphState) -> dict[str, Any]:
    """Grade documents for relevance to the question."""
    return _default_nodes.grade_documents(state)


def rewrite_query(state: GraphState) -> dict[str, Any]:
    """Rewrite the search query for retrieval retry."""
    return _default_nodes.rewrite_query(state)


def web_search(state: GraphState) -> dict[str, Any]:
    """Search the web as a fallback."""
    return _default_nodes.web_search(state)


def generate(state: GraphState) -> dict[str, Any]:
    """Generate answer from relevant documents."""
    return _default_nodes.generate(state)


def verify_answer(state: GraphState) -> dict[str, Any]:
    """Verify the generated answer is grounded."""
    return _default_nodes.verify_answer(state)


def chitchat_generate(state: GraphState) -> dict[str, Any]:
    """Generate conversational response."""
    return _default_nodes.chitchat_generate(state)


def tabular_query(state: GraphState) -> dict[str, Any]:
    """Stub tabular query node."""
    return _default_nodes.tabular_query(state)


def not_found(state: GraphState) -> dict[str, Any]:
    """Produce honest not-found response."""
    return _default_nodes.not_found(state)
