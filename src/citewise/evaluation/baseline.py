"""Simple baseline answerer: vector retrieval + stuff prompt.

No LangGraph — just a function that retrieves the top-k chunks from
ChromaDB, stuffs them into a grounded prompt, calls the LLM, and
returns an ``AnswerResult`` with inline ``[n]`` citations.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from citewise.config import Settings, get_settings
from citewise.graph.nodes import _response_text
from citewise.graph.prompts import (
    BASELINE_QA_SYSTEM,
    BASELINE_QA_USER,
    UNTRUSTED_DOC_PREFIX,
    UNTRUSTED_DOC_SUFFIX,
    sanitize_untrusted_text,
)
from citewise.llm import get_embeddings, get_llm
from citewise.retrieval.vector_store import ChromaStore
from citewise.schemas import AnswerResult, Citation

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

# Regex to find [n] citation markers in the LLM answer
_CITE_RE = re.compile(r"\[(\d+)\]")


def _format_context(chunks: list[tuple[Document, float]]) -> str:
    """Build a numbered context string from retrieved (Document, score) pairs."""
    parts: list[str] = []
    for idx, (doc, _score) in enumerate(chunks, 1):
        file_name = sanitize_untrusted_text(str(doc.metadata.get("file_name", "unknown"))).replace(
            "\n", " "
        )
        page = sanitize_untrusted_text(str(doc.metadata.get("page", ""))).replace("\n", " ")
        sheet = sanitize_untrusted_text(str(doc.metadata.get("sheet", ""))).replace("\n", " ")
        loc = f", page {page}" if page else f", sheet {sheet}" if sheet else ""
        parts.append(
            f"[{idx}] (source: {file_name}{loc})\n{sanitize_untrusted_text(doc.page_content)}"
        )
    return UNTRUSTED_DOC_PREFIX + "\n\n".join(parts) + UNTRUSTED_DOC_SUFFIX


def _extract_citations(
    answer_text: str,
    chunks: list[tuple[Document, float]],
) -> list[Citation]:
    """Parse ``[n]`` markers from the answer and build Citation objects."""
    cited_indices: list[int] = []
    for match in _CITE_RE.finditer(answer_text):
        idx = int(match.group(1))
        if 1 <= idx <= len(chunks) and idx not in cited_indices:
            cited_indices.append(idx)

    citations: list[Citation] = []
    for idx in cited_indices:
        doc, _score = chunks[idx - 1]
        page_raw = doc.metadata.get("page", "")
        page = int(page_raw) if page_raw else None
        citations.append(
            Citation(
                source_file=doc.metadata.get("file_name", "unknown"),
                page=page,
                snippet=doc.page_content[:200],
            )
        )
    return citations


def baseline_answer(
    question: str,
    chroma_store: ChromaStore | None = None,
    llm: BaseChatModel | None = None,
    settings: Settings | None = None,
) -> AnswerResult:
    """Answer a question using simple vector retrieval + LLM generation.

    Parameters
    ----------
    question:
        The user's question.
    chroma_store:
        Pre-built ``ChromaStore``.  If ``None`` a default one is created.
    settings:
        Optional ``Settings`` override.

    Returns
    -------
    AnswerResult
        Answer with ``[n]`` citations, confidence, and trace.
    """
    s = settings or get_settings()

    # ── Retrieval ──
    if chroma_store is None:
        embedding_fn = get_embeddings(s)
        chroma_store = ChromaStore(embedding_fn=embedding_fn, settings=s)

    chunks = chroma_store.similarity_search(question, k=s.top_k_final)

    if not chunks:
        return AnswerResult(
            question=question,
            answer="I could not find the answer in the provided documents.",
            confidence=0.0,
            trace=["retrieve", "no_results"],
        )

    # ── Generation ──
    context = _format_context(chunks)
    model = llm or get_llm(s)
    messages = [
        SystemMessage(content=BASELINE_QA_SYSTEM),
        HumanMessage(
            content=BASELINE_QA_USER.format(
                context=context,
                question=question,
            )
        ),
    ]

    response = model.invoke(messages)
    answer_text = _response_text(response)

    # ── Post-process ──
    citations = _extract_citations(answer_text, chunks)

    return AnswerResult(
        question=question,
        answer=answer_text,
        citations=citations,
        confidence=min(1.0, len(citations) / max(1, s.top_k_final)),
        used_web=False,
        trace=["retrieve", "generate"],
    )
