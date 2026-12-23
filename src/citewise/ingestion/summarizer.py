"""Post-upload document summary and suggested question generator."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from citewise.graph.prompts import DOC_SUMMARY_SYSTEM, DOC_SUMMARY_USER, sanitize_untrusted_text

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)


class DocumentInsights(BaseModel):
    """Auto-generated summary and suggested starter questions for a file."""

    file_name: str = ""
    summary: str = Field(default="", description="Short 2-3 sentence summary of the document")
    suggested_questions: list[str] = Field(
        default_factory=list,
        description="Up to 3 suggested questions a user can ask about this document",
    )


def _fallback_tabular_insights(docs: list[Document], file_name: str) -> DocumentInsights:
    """Deterministic fallback insights for CSV/XLSX files from descriptor metadata."""
    sheets: list[str] = []
    questions: list[str] = []

    for doc in docs:
        sheet = str(doc.metadata.get("sheet") or Path(file_name).stem)
        rows = str(doc.metadata.get("row_count") or "?")
        cols_raw = str(doc.metadata.get("columns") or "")
        cols = [c.strip() for c in cols_raw.split(",") if c.strip()]
        sheets.append(f"{sheet} ({rows} rows, {len(cols)} columns)")

        if len(cols) >= 2 and len(questions) < 3:
            questions.append(f"What are the highest and lowest values for {cols[-1]} in {sheet}?")
        if cols and len(questions) < 3:
            questions.append(f"How many rows are in {sheet}, and what {cols[0]} values appear?")
        if len(cols) >= 3 and len(questions) < 3:
            questions.append(f"What is the average {cols[2]} grouped by {cols[1]} in {sheet}?")

    defaults = [
        f"What key columns and metrics are included in {file_name}?",
        f"Which entry has the maximum value in {file_name}?",
        f"Summarize the records contained in {file_name}.",
    ]
    for q in defaults:
        if len(questions) >= 3:
            break
        if q not in questions:
            questions.append(q)

    summary = f"{file_name} contains tabular data across {', '.join(sheets)}."
    return DocumentInsights(
        file_name=file_name,
        summary=summary,
        suggested_questions=questions[:3],
    )


def _fallback_prose_insights(docs: list[Document], file_name: str) -> DocumentInsights:
    """Deterministic extractive fallback insights for PDF/DOCX/TXT documents."""
    combined = " ".join(d.page_content.strip() for d in docs if d.page_content.strip())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", combined) if len(s.strip()) > 15]
    if sentences:
        summary = " ".join(sentences[:2])[:420]
    elif combined:
        summary = combined[:350]
    else:
        summary = f"Uploaded and indexed {file_name}."

    titles = list(
        dict.fromkeys(
            str(d.metadata.get("section_title", "")).strip()
            for d in docs
            if d.metadata.get("section_title")
        )
    )
    questions: list[str] = []
    for title in titles[:2]:
        questions.append(f"What does {file_name} say about {title}?")

    defaults = [
        f"What are the main facts or takeaways in {file_name}?",
        f"What key numbers, dates, or entities are mentioned in {file_name}?",
        f"Give an overview of the topics covered in {file_name}.",
    ]
    for q in defaults:
        if len(questions) >= 3:
            break
        if q not in questions:
            questions.append(q)

    return DocumentInsights(
        file_name=file_name,
        summary=summary,
        suggested_questions=questions[:3],
    )


def generate_document_insights(
    documents: list[Document],
    file_name: str,
    llm: BaseChatModel | None = None,
) -> DocumentInsights:
    """Generate a short summary and 3 suggested questions for a loaded document.

    Uses structured LLM output when *llm* is available, falling back smoothly to
    extractive / schema-based insights if the LLM is unavailable or fails.
    """
    if not documents:
        return DocumentInsights(
            file_name=file_name,
            summary=f"Indexed {file_name}.",
            suggested_questions=[
                f"What is {file_name} about?",
                f"What key information is in {file_name}?",
                f"Summarize {file_name}.",
            ],
        )

    is_tabular = any(d.metadata.get("file_type") in ("csv", "xlsx") for d in documents)

    if llm is not None:
        from citewise.graph.nodes import _invoke_structured

        excerpt = sanitize_untrusted_text(
            "\n\n".join(d.page_content.strip() for d in documents if d.page_content.strip())[:4000]
        )
        messages: list[BaseMessage] = [
            SystemMessage(content=DOC_SUMMARY_SYSTEM),
            HumanMessage(
                content=DOC_SUMMARY_USER.format(
                    file_name=sanitize_untrusted_text(file_name).replace("\n", " "),
                    excerpt=excerpt,
                )
            ),
        ]
        try:
            res = _invoke_structured(llm, DocumentInsights, messages)
            clean_qs = [q.strip() for q in res.suggested_questions if q.strip()][:3]
            if res.summary.strip() and len(clean_qs) == 3:
                return DocumentInsights(
                    file_name=file_name,
                    summary=res.summary.strip(),
                    suggested_questions=clean_qs,
                )
        except Exception as exc:
            logger.warning("LLM document insight generation failed for %s: %s", file_name, exc)

    if is_tabular:
        return _fallback_tabular_insights(documents, file_name)
    return _fallback_prose_insights(documents, file_name)
