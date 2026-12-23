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
    TABULAR_EXPLAIN_STRICT_SYSTEM,
    TABULAR_EXPLAIN_SYSTEM,
    TABULAR_EXPLAIN_USER,
    TABULAR_SQL_ERROR_SECTION,
    TABULAR_SQL_SYSTEM,
    TABULAR_SQL_USER,
    UNTRUSTED_DOC_PREFIX,
    UNTRUSTED_DOC_SUFFIX,
    UNTRUSTED_TABULAR_PREFIX,
    UNTRUSTED_TABULAR_SUFFIX,
    UNTRUSTED_WEB_PREFIX,
    UNTRUSTED_WEB_SUFFIX,
    VERIFY_SYSTEM,
    VERIFY_USER,
    sanitize_untrusted_text,
)
from citewise.graph.state import GraphState
from citewise.llm import get_embeddings, get_fast_llm, get_llm
from citewise.logging_setup import query_fingerprint
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.hybrid import HybridRetriever, expand_parent_chunks, mmr_filter
from citewise.retrieval.reranker import BaseReranker, get_reranker
from citewise.retrieval.tabular import (
    TabularEngine,
    TabularError,
    TabularExecutionResult,
    TabularSnapshot,
)
from citewise.retrieval.vector_store import ChromaStore
from citewise.schemas import AnswerResult, Citation
from citewise.web.search import get_web_client, web_results_to_documents

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from citewise.ingestion.registry import DocumentRegistry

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
        default="documents",
        description="Classification of the question type",
    )


class VerifyResult(BaseModel):
    """Structured output for the verify_answer step."""

    grounded: bool = Field(
        default=True,
        description="Whether every factual claim in the answer is supported by the context",
    )
    addresses_question: bool = Field(
        default=True,
        description="Whether the answer actually addresses the user question",
    )
    reason: str = Field(default="", description="One-sentence explanation")


class TabularSQLQuery(BaseModel):
    """Structured output for generating a read-only DuckDB SELECT query."""

    answerable: bool = Field(
        default=False,
        description="Whether the registered tabular schemas contain data to answer the question",
    )
    sql: str = Field(
        default="",
        description="A single read-only DuckDB SELECT query with LIMIT",
    )
    tables_used: list[str] = Field(
        default_factory=list,
        description="Names of registered tables queried",
    )
    columns_used: list[str] = Field(
        default_factory=list,
        description="Names of columns referenced in the query",
    )
    reason: str = Field(
        default="",
        description="Brief explanation of the query plan or why unanswerable",
    )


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


def system_refused(answer: str) -> bool:
    """Return True if answer text indicates missing information."""
    lower = answer.lower()
    return any(phrase in lower for phrase in _NOT_FOUND_PHRASES)


def _system_refused(answer: str) -> bool:
    """Backward-compatible internal alias for :func:`system_refused`."""
    return system_refused(answer)


def _format_context(docs: list[Document], *, wrap_untrusted: bool = True) -> str:
    """Format relevant documents into numbered context strings.

    When wrap_untrusted=True (default), wraps in security delimiters.
    """
    parts: list[str] = []
    for idx, doc in enumerate(docs, 1):
        file_name = sanitize_untrusted_text(str(doc.metadata.get("file_name", "unknown"))).replace(
            "\n", " "
        )
        page = sanitize_untrusted_text(str(doc.metadata.get("page", ""))).replace("\n", " ")
        sheet = sanitize_untrusted_text(str(doc.metadata.get("sheet", ""))).replace("\n", " ")
        url = sanitize_untrusted_text(str(doc.metadata.get("url", ""))).replace("\n", " ")
        source_type = doc.metadata.get("source_type", "")
        if url and source_type == "web":
            loc = f", url: {url}"
        elif page:
            loc = f", page {page}"
        elif sheet:
            loc = f", sheet {sheet}"
        else:
            loc = ""
        body = sanitize_untrusted_text(doc.page_content) if wrap_untrusted else doc.page_content
        parts.append(f"[{idx}] (source: {file_name}{loc})\n{body}")
    raw = "\n\n".join(parts)
    if not wrap_untrusted:
        return raw
    if docs and docs[0].metadata.get("source_type") == "web":
        return UNTRUSTED_WEB_PREFIX + raw + UNTRUSTED_WEB_SUFFIX
    if docs and docs[0].metadata.get("source_type") == "tabular":
        return UNTRUSTED_TABULAR_PREFIX + raw + UNTRUSTED_TABULAR_SUFFIX
    return UNTRUSTED_DOC_PREFIX + raw + UNTRUSTED_DOC_SUFFIX


def _normalize_citations(
    answer_text: str,
    docs: list[Document],
) -> tuple[str, list[Citation], list[Document]]:
    """Build citations and ordered docs aligned 1..m with remapped ``[n]`` markers.

    Valid markers are renumbered sequentially in order of first appearance so the
    UI citation chips and verification context always match the inline numbers in
    the answer text. Citation-sized out-of-range markers (``len(docs) < n < 100``,
    e.g. hallucinated ``[99]``) are stripped cleanly while ``[0]`` and values
    ``>= 100`` (e.g. ``array[0]``, ``[2024]``) are preserved verbatim.
    """
    remap: dict[int, int] = {}
    cited_orig_indices: list[int] = []
    for match in _CITE_RE.finditer(answer_text):
        orig_idx = int(match.group(1))
        if 1 <= orig_idx <= len(docs) and orig_idx not in remap:
            remap[orig_idx] = len(cited_orig_indices) + 1
            cited_orig_indices.append(orig_idx)

    stripped_any = False

    def _replace_marker(match: re.Match[str]) -> str:
        nonlocal stripped_any
        orig_idx = int(match.group(1))
        new_idx = remap.get(orig_idx)
        if new_idx is not None:
            return f"[{new_idx}]"
        if len(docs) < orig_idx < 100:
            stripped_any = True
            return ""
        return match.group(0)

    normalized_text = _CITE_RE.sub(_replace_marker, answer_text)
    if stripped_any:
        normalized_text = re.sub(r"[ \t]{2,}", " ", normalized_text)
        normalized_text = re.sub(r"\s+([.,;:!?])", r"\1", normalized_text)
    normalized_text = normalized_text.strip()

    citations: list[Citation] = []
    ordered_cited_docs: list[Document] = []
    for orig_idx in cited_orig_indices:
        doc = docs[orig_idx - 1]
        ordered_cited_docs.append(doc)
        source_type = doc.metadata.get("source_type", "")
        is_web = source_type == "web"
        is_tabular = source_type == "tabular"
        url = str(doc.metadata.get("url") or "") or None
        page_raw = doc.metadata.get("page", "")
        page = None if (is_web or is_tabular) else (int(page_raw) if page_raw else None)
        sheet = str(doc.metadata.get("sheet") or "") or None
        source_file = (
            str(doc.metadata.get("title") or url or doc.metadata.get("file_name", "web"))
            if is_web
            else str(doc.metadata.get("file_name", "unknown"))
        )
        raw_cols = str(doc.metadata.get("columns_used") or "")
        columns_used = [c.strip() for c in raw_cols.split(",") if c.strip()] if is_tabular else []
        table_name = (str(doc.metadata.get("table_name") or "") or None) if is_tabular else None
        sql = (str(doc.metadata.get("sql") or "") or None) if is_tabular else None

        citations.append(
            Citation(
                source_file=source_file,
                page=page,
                sheet=sheet,
                snippet=doc.page_content[:300],
                chunk_text=doc.page_content,
                is_web=is_web,
                url=url if is_web else None,
                table_name=table_name,
                columns_used=columns_used,
                sql=sql,
            )
        )
    return normalized_text, citations, ordered_cited_docs


def _extract_citations(
    answer_text: str,
    docs: list[Document],
) -> list[Citation]:
    """Extract ``[n]`` citation markers from answer text and map to documents."""
    _normalized, citations, _cited_docs = _normalize_citations(answer_text, docs)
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
                document=sanitize_untrusted_text(doc.page_content),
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
        bm25_index: BM25Index | None = None,
        reranker: BaseReranker | None = None,
        tabular_engine: TabularEngine | None = None,
        registry: DocumentRegistry | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._injected_chroma = chroma_store is not None
        self.chroma_store = chroma_store
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.tabular_engine = tabular_engine
        self.registry = registry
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

    def _get_bm25(self) -> BM25Index | None:
        if self.bm25_index is not None:
            return self.bm25_index
        if self._injected_chroma:
            return None
        self.bm25_index = BM25Index(settings=self.settings)
        return self.bm25_index

    def _get_reranker(self) -> BaseReranker:
        if self.reranker is None:
            self.reranker = get_reranker(self.settings)
        return self.reranker

    def _get_tabular_session(
        self,
        doc_ids: list[str] | None = None,
    ) -> TabularEngine | TabularSnapshot:
        """Return an immutable snapshot when backed by stores, else direct engine."""
        if self.tabular_engine is None:
            self.tabular_engine = TabularEngine(settings=self.settings)
        if self.chroma_store is not None or self.bm25_index is not None:
            return self.tabular_engine.get_session_snapshot(
                chroma_store=self.chroma_store,
                bm25_index=self.bm25_index,
                registry=self.registry,
                doc_ids=doc_ids,
            )
        if not self.tabular_engine.has_tables() and self.settings.bm25_index_path.exists():
            bm25 = BM25Index(persist_path=self.settings.bm25_index_path, settings=self.settings)
            return self.tabular_engine.get_session_snapshot(
                bm25_index=bm25,
                registry=self.registry,
                doc_ids=doc_ids,
            )
        return self.tabular_engine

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

        history_str = "\n".join(f"Human: {h}\nAssistant: {a}" for h, a in chat_history)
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
        logger.info("route_question: %s -> %r", query_fingerprint(query), route)
        return {"route": route, "trace": trace}

    # ── retrieve ──────────────────────────────────────────────────

    def retrieve(self, state: GraphState) -> dict[str, Any]:
        """Retrieve candidate docs via hybrid/vector search, reranker, MMR, and parent-child."""
        query = state.get("standalone_query") or state.get("question", "")
        doc_filter = state.get("doc_filter") or None
        store = self._get_store()
        bm25 = self._get_bm25() if self.settings.use_hybrid else None
        k_candidates = self.settings.top_k_candidates
        k_final = self.settings.top_k_final

        retriever = HybridRetriever(
            chroma_store=store,
            bm25_index=bm25,
            settings=self.settings,
        )
        candidates = retriever.search(
            query,
            k=k_candidates,
            use_hybrid=self.settings.use_hybrid,
            doc_ids=doc_filter,
        )

        # When parent-child expansion is enabled, score/dedup over the full candidate
        # pool BEFORE truncating to k_final so same-parent matches backfill properly.
        pre_expand_k = len(candidates) if self.settings.use_parent_child else k_final
        rerank_top_score: float | None = None
        if self.settings.use_reranker and candidates:
            reranker = self._get_reranker()
            rerank_result = reranker.rerank(
                query,
                [doc for doc, _score in candidates],
                top_k=pre_expand_k,
                apply_mmr=True,
                mmr_lambda=self.settings.mmr_lambda,
                mmr_similarity_threshold=self.settings.mmr_similarity_threshold,
            )
            selected = rerank_result.docs_and_scores
            rerank_top_score = rerank_result.top_score
        else:
            selected = mmr_filter(
                candidates,
                k=pre_expand_k,
                lambda_mult=self.settings.mmr_lambda,
                similarity_threshold=self.settings.mmr_similarity_threshold,
            )

        if self.settings.use_parent_child and selected:
            selected = expand_parent_chunks(
                selected,
                chroma_store=store,
                bm25_index=bm25,
            )[:k_final]

        documents = [doc for doc, _score in selected]
        trace = [*state.get("trace", []), "retrieve"]
        score_str = f"{rerank_top_score:.4f}" if rerank_top_score is not None else "n/a"
        logger.info(
            "Retrieved %d docs from %d candidates (hybrid=%s, rerank=%s, parent=%s, top=%s)",
            len(documents),
            len(candidates),
            self.settings.use_hybrid,
            self.settings.use_reranker,
            self.settings.use_parent_child,
            score_str,
        )
        return {
            "documents": documents,
            "retrieved_count": len(candidates),
            "rerank_top_score": rerank_top_score,
            "trace": trace,
        }

    # ── grade_documents ───────────────────────────────────────────

    def grade_documents(self, state: GraphState) -> dict[str, Any]:
        """Grade retrieved documents in parallel, keeping relevant ones."""
        query = state.get("standalone_query") or state.get("question", "")
        documents = state.get("documents", [])
        rerank_top_score = state.get("rerank_top_score")

        if not documents:
            trace = [*state.get("trace", []), "grade_documents"]
            return {"relevant_docs": [], "passed_count": 0, "trace": trace}

        min_score = self.settings.effective_rerank_min_score
        if (
            self.settings.use_reranker
            and min_score is not None
            and rerank_top_score is not None
            and rerank_top_score < min_score
        ):
            trace = [*state.get("trace", []), "grade_documents"]
            logger.info(
                "Top rerank score %.4f < RERANK_MIN_SCORE %.4f; skipping LLM grading",
                rerank_top_score,
                min_score,
            )
            return {"relevant_docs": [], "passed_count": 0, "trace": trace}

        llm = self._get_fast_llm()

        max_workers = min(10, len(documents))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_grade_single_doc, doc, query, llm) for doc in documents]
            graded = [f.result() for f in futures]

        relevant_docs = [doc for doc, is_rel, _reason in graded if is_rel]
        trace = [*state.get("trace", []), "grade_documents"]
        logger.info(
            "Graded %d documents -> %d relevant",
            len(documents),
            len(relevant_docs),
        )
        return {
            "relevant_docs": relevant_docs,
            "passed_count": len(relevant_docs),
            "trace": trace,
        }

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

        logger.info(
            "rewrite_query: %s -> %s (retry %d)",
            query_fingerprint(query),
            query_fingerprint(rewritten),
            retries,
        )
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
        logger.info(
            "web_search: %d results for query (%s)",
            len(web_docs),
            query_fingerprint(query),
        )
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
                "cited_docs": [],
                "confidence": 0.0,
                "used_web": False,
                "generation_retries": generation_retries,
                "strict_generation": False,
                "trace": trace,
            }

        context = _format_context(context_docs)
        llm = self._get_llm()

        is_tabular_retry = (
            state.get("route") == "tabular"
            and bool(context_docs)
            and context_docs[0].metadata.get("source_type") == "tabular"
        )
        if is_tabular_retry:
            tab_doc = context_docs[0]
            sys_prompt = TABULAR_EXPLAIN_STRICT_SYSTEM if strict else TABULAR_EXPLAIN_SYSTEM
            messages: list[BaseMessage] = [
                SystemMessage(content=sys_prompt),
                HumanMessage(
                    content=TABULAR_EXPLAIN_USER.format(
                        question=query,
                        tables=str(tab_doc.metadata.get("table_name", "")),
                        columns_used=str(tab_doc.metadata.get("columns_used", "")),
                        sql=str(tab_doc.metadata.get("sql", "")),
                        result_context=context,
                    )
                ),
            ]
        else:
            if strict:
                system_prompt = GENERATE_STRICT_SYSTEM
                user_template = GENERATE_STRICT_USER
            else:
                system_prompt = GENERATE_SYSTEM
                user_template = GENERATE_USER

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=user_template.format(
                        context=context,
                        question=query,
                    )
                ),
            ]
        response = llm.invoke(messages)
        raw_answer = _response_text(response)

        answer_text, citations, ordered_cited_docs = _normalize_citations(raw_answer, context_docs)
        if _system_refused(raw_answer) or not citations:
            answer_text = NOT_FOUND_ANSWER
            citations = []
            ordered_cited_docs = []
            confidence = 0.0
            final_used_web = False
        elif used_web:
            confidence = min(0.65, round(0.45 + 0.1 * len(citations), 4))
            final_used_web = True
        elif is_tabular_retry:
            confidence = round(0.85 if strict else 0.95, 4)
            final_used_web = False
        else:
            cite_coverage = min(1.0, len(citations) / max(1, min(len(context_docs), 2)))
            confidence = 0.55 + 0.35 * cite_coverage
            if strict:
                confidence *= 0.85
            confidence = round(min(1.0, confidence), 4)
            final_used_web = False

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
            "cited_docs": ordered_cited_docs,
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
        context_docs = state.get("web_results", []) if used_web else state.get("relevant_docs", [])
        verify_docs = state.get("cited_docs") or context_docs
        context = _format_context(verify_docs, wrap_untrusted=True)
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
            fallback_value=False,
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
            "cited_docs": [],
            "confidence": 1.0,
            "used_web": False,
            "trace": trace,
        }

    # ── tabular_query ─────────────────────────────────────────────

    def tabular_query(self, state: GraphState) -> dict[str, Any]:
        """Answer a question over CSV/XLSX tables using read-only DuckDB SQL."""
        query = state.get("standalone_query") or state.get("question", "")
        doc_filter = state.get("doc_filter") or None
        trace = [*state.get("trace", []), "tabular_query"]

        engine = self._get_tabular_session(doc_ids=doc_filter)
        if not engine.has_tables():
            logger.info("tabular_query: no tabular sheets registered")
            return {
                "relevant_docs": [],
                "retrieved_count": 0,
                "passed_count": 0,
                "answer": NOT_FOUND_ANSWER,
                "citations": [],
                "confidence": 0.0,
                "used_web": False,
                "trace": trace,
            }

        schemas_text = engine.format_schemas_for_prompt(wrap_untrusted=True)
        llm = self._get_llm()
        max_rows = self.settings.tabular_max_rows
        max_retries = self.settings.tabular_max_retries

        exec_result: TabularExecutionResult | None = None
        sql_plan = TabularSQLQuery()
        error_section = ""
        sql_retries = 0

        for attempt in range(max_retries + 1):
            sql_retries = attempt
            sql_messages: list[BaseMessage] = [
                SystemMessage(content=TABULAR_SQL_SYSTEM.format(max_rows=max_rows)),
                HumanMessage(
                    content=TABULAR_SQL_USER.format(
                        schemas=schemas_text,
                        question=query,
                        error_section=error_section,
                    )
                ),
            ]
            sql_plan = _invoke_structured(llm, TabularSQLQuery, sql_messages)
            if not sql_plan.answerable or not sql_plan.sql.strip():
                logger.info(
                    "tabular_query: marked unanswerable (%s)",
                    sql_plan.reason or "no SQL",
                )
                return {
                    "relevant_docs": [],
                    "answer": NOT_FOUND_ANSWER,
                    "citations": [],
                    "cited_docs": [],
                    "confidence": 0.0,
                    "retries": state.get("retries", 0) + sql_retries,
                    "used_web": False,
                    "trace": trace,
                }

            try:
                exec_result = engine.execute_query(sql_plan.sql)
                break
            except TabularError as exc:
                logger.warning(
                    "tabular_query SQL attempt %d failed (%s): %s",
                    attempt + 1,
                    type(exc).__name__,
                    exc,
                )
                if attempt >= max_retries:
                    return {
                        "relevant_docs": [],
                        "answer": NOT_FOUND_ANSWER,
                        "citations": [],
                        "cited_docs": [],
                        "confidence": 0.0,
                        "retries": state.get("retries", 0) + sql_retries,
                        "used_web": False,
                        "trace": trace,
                    }
                error_section = TABULAR_SQL_ERROR_SECTION.format(
                    previous_sql=sql_plan.sql,
                    error=str(exc),
                    max_rows=max_rows,
                )

        if exec_result is None or exec_result.row_count == 0:
            return {
                "relevant_docs": [],
                "answer": NOT_FOUND_ANSWER,
                "citations": [],
                "cited_docs": [],
                "confidence": 0.0,
                "retries": state.get("retries", 0) + sql_retries,
                "used_web": False,
                "trace": trace,
            }

        # Null-only aggregate (e.g., SUM/AVG on zero matching rows) means not found
        if exec_result.row_count == 1 and all(v is None for v in exec_result.rows[0].values()):
            return {
                "relevant_docs": [],
                "answer": NOT_FOUND_ANSWER,
                "citations": [],
                "cited_docs": [],
                "confidence": 0.0,
                "retries": state.get("retries", 0) + sql_retries,
                "used_web": False,
                "trace": trace,
            }

        tables_used = exec_result.tables_used or sql_plan.tables_used
        columns_used = sql_plan.columns_used or exec_result.columns
        table_label = ", ".join(tables_used)
        cols_label = ", ".join(columns_used)
        source_file = (
            ", ".join(exec_result.source_files) if exec_result.source_files else table_label
        )
        sheet_label = ", ".join(exec_result.sheet_names) if exec_result.sheet_names else table_label
        result_table_text = exec_result.format_as_table()
        doc_content = (
            f"Table: {table_label} | Columns: {cols_label} | SQL: {exec_result.sql}\n"
            f"Results:\n{result_table_text}"
        )

        result_doc = Document(
            page_content=doc_content,
            metadata={
                "source_type": "tabular",
                "file_name": source_file,
                "sheet": sheet_label,
                "table_name": table_label,
                "columns_used": cols_label,
                "sql": exec_result.sql,
            },
        )
        wrapped_context = _format_context([result_doc], wrap_untrusted=True)

        explain_messages: list[BaseMessage] = [
            SystemMessage(content=TABULAR_EXPLAIN_SYSTEM),
            HumanMessage(
                content=TABULAR_EXPLAIN_USER.format(
                    question=query,
                    tables=table_label,
                    columns_used=cols_label,
                    sql=exec_result.sql,
                    result_context=wrapped_context,
                )
            ),
        ]
        response = llm.invoke(explain_messages)
        raw_answer = _response_text(response).strip()
        answer_text, citations, ordered_cited_docs = _normalize_citations(raw_answer, [result_doc])

        if _system_refused(raw_answer) or not answer_text or not citations:
            return {
                "relevant_docs": [],
                "answer": NOT_FOUND_ANSWER,
                "citations": [],
                "cited_docs": [],
                "confidence": 0.0,
                "retries": state.get("retries", 0) + sql_retries,
                "used_web": False,
                "trace": trace,
            }

        if exec_result.row_count >= max_rows:
            confidence = 0.75
        elif sql_retries > 0:
            confidence = 0.85
        else:
            confidence = 0.95

        return {
            "relevant_docs": [result_doc],
            "retrieved_count": exec_result.row_count,
            "passed_count": exec_result.row_count,
            "answer": answer_text,
            "citations": citations,
            "cited_docs": ordered_cited_docs,
            "confidence": confidence,
            "retries": state.get("retries", 0) + sql_retries,
            "used_web": False,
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
            "cited_docs": [],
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
