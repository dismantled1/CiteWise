"""Draft synthetic evaluation Q&A pairs from indexed documents for human review.

Saves candidate entries to a separate JSONL file (default ``data/eval/candidates.jsonl``)
so nothing is added to ``data/eval/golden_set.jsonl`` until explicitly reviewed.

Usage::

    python -m citewise.evaluation.generate_testset --questions-per-file 2
    python -m citewise.evaluation.generate_testset --output data/eval/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from citewise.config import Settings, get_settings
from citewise.evaluation.run_eval import load_golden_set
from citewise.graph.nodes import _invoke_structured
from citewise.graph.prompts import TESTSET_GEN_SYSTEM, TESTSET_GEN_USER, sanitize_untrusted_text
from citewise.llm import check_provider_credentials, get_llm

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from citewise.retrieval.bm25 import BM25Index
    from citewise.retrieval.vector_store import ChromaStore

logger = logging.getLogger(__name__)

_MAX_EXCERPT_CHARS = 4500


class RawDraftPair(BaseModel):
    """Structured LLM draft output before metadata attachment."""

    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    rationale: str = Field(default="")


class DraftQABatch(BaseModel):
    """Batch response returned by the LLM for one indexed document."""

    pairs: list[RawDraftPair] = Field(default_factory=list)


class DraftQAPair(BaseModel):
    """Golden-set candidate entry stored for manual review."""

    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    source_file: str | None = Field(default=None)
    expected_page_or_sheet: int | str | None = Field(default=None)
    answerable: bool = Field(default=True)
    type: Literal["prose", "tabular"] = Field(default="prose")
    rationale: str = Field(default="")
    source: Literal["generated", "feedback_down"] = Field(default="generated")
    status: Literal["pending", "approved", "rejected"] = Field(default="pending")
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_golden_entry(self) -> dict[str, Any]:
        """Convert reviewed candidate into the ``golden_set.jsonl`` schema."""
        return {
            "question": self.question,
            "expected_answer": self.expected_answer,
            "source_file": self.source_file,
            "expected_page_or_sheet": self.expected_page_or_sheet,
            "answerable": self.answerable,
            "type": self.type,
        }


def _norm_question(text: str) -> str:
    return " ".join(text.strip().lower().split())


def collect_indexed_chunks(
    *,
    chroma_store: ChromaStore | None = None,
    bm25_index: BM25Index | None = None,
    max_chunks_per_file: int = 5,
    settings: Settings | None = None,
) -> list[Document]:
    """Collect indexed chunks grouped up to *max_chunks_per_file* per document."""
    from citewise.retrieval.bm25 import BM25Index as _BM25Index
    from citewise.retrieval.vector_store import ChromaStore as _ChromaStore

    s = settings or get_settings()
    raw_docs: list[Document] = []
    if chroma_store is not None:
        raw_docs = chroma_store.get_all_documents(limit=1000)
    elif bm25_index is not None:
        raw_docs = bm25_index.get_all_documents(limit=1000)
    else:
        if s.chroma_dir.exists():
            try:
                store = _ChromaStore(embedding_fn=None, settings=s)
                raw_docs = store.get_all_documents(limit=1000)
            except Exception as exc:
                logger.warning("Could not read ChromaStore chunks: %s", exc)
        if not raw_docs and s.bm25_index_path.exists():
            raw_docs = _BM25Index(persist_path=s.bm25_index_path, settings=s).get_all_documents(
                limit=1000
            )

    grouped: dict[str, list[Document]] = defaultdict(list)
    for doc in raw_docs:
        fname = str(doc.metadata.get("file_name") or "").strip()
        if not fname or not doc.page_content.strip():
            continue
        if len(grouped[fname]) < max_chunks_per_file:
            grouped[fname].append(doc)

    selected: list[Document] = []
    for fname in sorted(grouped.keys()):
        selected.extend(grouped[fname])
    return selected


def load_candidates(path: str | Path = "data/eval/candidates.jsonl") -> list[DraftQAPair]:
    """Load candidate Q&A entries from JSONL, returning ``[]`` if missing."""
    fp = Path(path)
    if not fp.exists():
        return []
    out: list[DraftQAPair] = []
    with open(fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(DraftQAPair.model_validate_json(line))
    return out


def save_candidates(
    candidates: list[DraftQAPair],
    output_path: str | Path = "data/eval/candidates.jsonl",
    *,
    deduplicate: bool = True,
) -> int:
    """Append *candidates* to JSONL (deduplicating on normalized question).

    Returns the number of newly written candidates.
    """
    fp = Path(output_path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    existing_keys: set[str] = set()
    if deduplicate and fp.exists():
        for existing in load_candidates(fp):
            existing_keys.add(_norm_question(existing.question))

    written = 0
    with open(fp, "a", encoding="utf-8") as f:
        for cand in candidates:
            key = _norm_question(cand.question)
            if not key or (deduplicate and key in existing_keys):
                continue
            f.write(cand.model_dump_json() + "\n")
            existing_keys.add(key)
            written += 1
    return written


def append_to_golden_set(
    candidate: DraftQAPair | dict[str, Any],
    golden_path: str | Path = "data/eval/golden_set.jsonl",
) -> bool:
    """Append a reviewed candidate to ``golden_set.jsonl`` if not already present."""
    entry = (
        candidate.to_golden_entry()
        if isinstance(candidate, DraftQAPair)
        else DraftQAPair.model_validate(candidate).to_golden_entry()
    )
    fp = Path(golden_path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    existing = load_golden_set(fp) if fp.exists() else []
    existing_keys = {_norm_question(str(item.get("question", ""))) for item in existing}
    key = _norm_question(str(entry["question"]))
    if not key or key in existing_keys:
        return False
    with open(fp, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return True


def _infer_doc_type_and_loc(
    docs: list[Document],
) -> tuple[Literal["prose", "tabular"], int | str | None]:
    first_meta = docs[0].metadata if docs else {}
    file_type = str(first_meta.get("file_type") or "").lower()
    if file_type in ("csv", "xlsx") or "tabular_path" in first_meta:
        sheet = str(first_meta.get("sheet") or "").strip() or None
        return "tabular", sheet
    page_raw = first_meta.get("page")
    if page_raw is not None and str(page_raw).isdigit():
        return "prose", int(str(page_raw))
    return "prose", None


def generate_draft_testset(
    documents: list[Document],
    *,
    llm: BaseChatModel | None = None,
    questions_per_file: int = 2,
    existing_golden_path: str | Path | None = None,
    settings: Settings | None = None,
) -> list[DraftQAPair]:
    """Use an LLM to draft answerable Q&A pairs grouped by indexed document."""
    if not documents or questions_per_file <= 0:
        return []

    s = settings or get_settings()
    active_llm = llm
    if active_llm is None:
        ok, msg = check_provider_credentials(s, kind="llm")
        if not ok:
            raise RuntimeError(msg or "LLM API key is required to generate draft test sets.")
        active_llm = get_llm(s)

    seen_questions: set[str] = set()
    if existing_golden_path and Path(existing_golden_path).exists():
        for item in load_golden_set(existing_golden_path):
            seen_questions.add(_norm_question(str(item.get("question", ""))))

    grouped: dict[str, list[Document]] = defaultdict(list)
    for doc in documents:
        fname = str(doc.metadata.get("file_name") or "").strip()
        if fname and doc.page_content.strip():
            grouped[fname].append(doc)

    drafts: list[DraftQAPair] = []
    for fname in sorted(grouped.keys()):
        docs = grouped[fname]
        doc_type, loc = _infer_doc_type_and_loc(docs)
        excerpt = sanitize_untrusted_text(
            "\n\n".join(doc.page_content.strip() for doc in docs)[:_MAX_EXCERPT_CHARS]
        )
        messages: list[BaseMessage] = [
            SystemMessage(content=TESTSET_GEN_SYSTEM.format(max_questions=questions_per_file)),
            HumanMessage(
                content=TESTSET_GEN_USER.format(
                    file_name=sanitize_untrusted_text(fname).replace("\n", " "),
                    doc_type=doc_type,
                    excerpt=excerpt,
                )
            ),
        ]
        batch = _invoke_structured(active_llm, DraftQABatch, messages)
        added_for_file = 0
        for raw in batch.pairs:
            q_text = raw.question.strip()
            a_text = raw.expected_answer.strip()
            q_key = _norm_question(q_text)
            if not q_text or not a_text or q_key in seen_questions:
                continue
            seen_questions.add(q_key)
            drafts.append(
                DraftQAPair(
                    question=q_text,
                    expected_answer=a_text,
                    source_file=fname,
                    expected_page_or_sheet=loc,
                    answerable=True,
                    type=doc_type,
                    rationale=raw.rationale.strip(),
                    source="generated",
                    status="pending",
                )
            )
            added_for_file += 1
            if added_for_file >= questions_per_file:
                break

    return drafts


def main() -> None:
    """CLI entry point to draft new Q&A candidates for review."""
    parser = argparse.ArgumentParser(
        description="Draft synthetic Q&A test-set candidates from indexed documents."
    )
    parser.add_argument(
        "--questions-per-file",
        type=int,
        default=2,
        help="Maximum draft questions per indexed file (default: 2)",
    )
    parser.add_argument(
        "--max-chunks-per-file",
        type=int,
        default=5,
        help="Maximum chunks sampled per file (default: 5)",
    )
    parser.add_argument(
        "--golden",
        default="data/eval/golden_set.jsonl",
        help="Existing golden set used to avoid duplicate questions",
    )
    parser.add_argument(
        "--output",
        default="data/eval/candidates.jsonl",
        help="Destination JSONL for drafted candidates awaiting review",
    )
    args = parser.parse_args()

    settings = get_settings()
    docs = collect_indexed_chunks(
        max_chunks_per_file=args.max_chunks_per_file,
        settings=settings,
    )
    if not docs:
        raise SystemExit(
            "No indexed chunks found in ChromaDB or BM25. Index documents before generating drafts."
        )

    drafts = generate_draft_testset(
        docs,
        questions_per_file=args.questions_per_file,
        existing_golden_path=args.golden,
        settings=settings,
    )
    written = save_candidates(drafts, args.output)
    print(f"Drafted {len(drafts)} Q&A pair(s); saved {written} new candidate(s) to {args.output}.")


if __name__ == "__main__":
    main()
