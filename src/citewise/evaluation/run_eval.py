"""Run evaluation suite against test datasets.

Loads a golden JSONL file, runs an answer function over each question,
computes retrieval and generation metrics, and saves results to disk.

Usage::

    python -m citewise.evaluation.run_eval --target compare  # compare baseline vs graph
    python -m citewise.evaluation.run_eval --target graph    # evaluate LangGraph
    python -m citewise.evaluation.run_eval --target baseline # evaluate baseline
    python -m citewise.evaluation.run_eval --dry-run         # skip LLM judge
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from citewise.config import Settings, get_settings
from citewise.graph.nodes import _response_text
from citewise.graph.prompts import EVAL_JUDGE_SYSTEM, EVAL_JUDGE_USER
from citewise.llm import get_llm
from citewise.schemas import AnswerResult

logger = logging.getLogger(__name__)

# ── Data model for a single golden-set row ────────────────────────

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


def _system_refused(answer: str) -> bool:
    """Return True if the system's answer indicates it couldn't find info."""
    lower = answer.lower()
    return any(phrase in lower for phrase in _NOT_FOUND_PHRASES)


# ── Metric computations ──────────────────────────────────────────


def compute_hit_rate(
    results: list[dict[str, Any]],
    k: int = 5,
) -> float:
    """Fraction of answerable questions where expected source file appears in top-k."""
    answerable = [r for r in results if r["answerable"]]
    if not answerable:
        return 0.0
    hits = sum(1 for r in answerable if r["retrieval_hit"])
    return hits / len(answerable)


def compute_mrr(results: list[dict[str, Any]]) -> float:
    """Mean Reciprocal Rank over answerable questions."""
    answerable = [r for r in results if r["answerable"]]
    if not answerable:
        return 0.0
    rr_sum = 0.0
    for r in answerable:
        rr_sum += float(r.get("reciprocal_rank", 0.0))
    return rr_sum / len(answerable)


def compute_correctness_rate(results: list[dict[str, Any]]) -> dict[str, float]:
    """Fraction of CORRECT / PARTIALLY_CORRECT / WRONG answers."""
    total = len(results) or 1
    counts: dict[str, int] = {"CORRECT": 0, "PARTIALLY_CORRECT": 0, "WRONG": 0}
    for r in results:
        verdict = r.get("judge_verdict", "WRONG")
        if verdict in counts:
            counts[verdict] += 1
    return {k: v / total for k, v in counts.items()}


def compute_unanswerable_accuracy(results: list[dict[str, Any]]) -> float:
    """Fraction of unanswerable questions where system refused."""
    unanswerable = [r for r in results if not r["answerable"]]
    if not unanswerable:
        return 0.0
    correct = sum(1 for r in unanswerable if r["correctly_refused"])
    return correct / len(unanswerable)


# ── Retrieval checking ────────────────────────────────────────────


def _check_retrieval(
    result: AnswerResult,
    expected_source: str | None,
) -> tuple[bool, float]:
    """Check if the expected source file appears in citations.

    Returns ``(hit, reciprocal_rank)``.
    """
    if not expected_source:
        return False, 0.0

    for rank, cit in enumerate(result.citations, 1):
        if cit.source_file == expected_source:
            return True, 1.0 / rank
    return False, 0.0


# ── LLM judge ────────────────────────────────────────────────────


def llm_judge(
    question: str,
    expected_answer: str,
    system_answer: str,
    settings: Settings | None = None,
) -> str:
    """Use an LLM to judge answer correctness."""
    s = settings or get_settings()
    llm = get_llm(s)
    messages = [
        SystemMessage(content=EVAL_JUDGE_SYSTEM),
        HumanMessage(
            content=EVAL_JUDGE_USER.format(
                question=question,
                expected_answer=expected_answer,
                system_answer=system_answer,
            )
        ),
    ]
    response = llm.invoke(messages)
    verdict = _response_text(response).strip().upper()

    for valid in ("CORRECT", "PARTIALLY_CORRECT", "WRONG"):
        if valid in verdict:
            return valid
    return "WRONG"


# ── Main runner ───────────────────────────────────────────────────


def load_golden_set(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL golden set file."""
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_evaluation(
    answer_fn: Callable[[str], AnswerResult],
    golden_path: str | Path = "data/eval/golden_set.jsonl",
    output_dir: str | Path = "data/eval/results",
    target_name: str = "evaluation",
    use_judge: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run *answer_fn* over the golden set and report metrics."""
    s = settings or get_settings()
    golden = load_golden_set(golden_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_question: list[dict[str, Any]] = []

    for item in golden:
        question = item["question"]
        expected = item["expected_answer"]
        answerable = item["answerable"]
        source_file = item.get("source_file")

        logger.info("Evaluating: %s", question)
        t0 = time.perf_counter()
        result = answer_fn(question)
        latency = time.perf_counter() - t0

        hit, rr = _check_retrieval(result, source_file)
        refused = _system_refused(result.answer)
        correctly_refused = (not answerable) and refused

        verdict = "SKIPPED"
        if use_judge:
            verdict = llm_judge(question, expected, result.answer, s)

        row = {
            "question": question,
            "expected_answer": expected,
            "system_answer": result.answer,
            "answerable": answerable,
            "type": item.get("type", "prose"),
            "source_file": source_file,
            "expected_page_or_sheet": item.get("expected_page_or_sheet"),
            "citations": [c.model_dump() for c in result.citations],
            "retrieval_hit": hit,
            "reciprocal_rank": rr,
            "correctly_refused": correctly_refused,
            "judge_verdict": verdict,
            "latency_s": round(latency, 3),
            "confidence": result.confidence,
        }
        per_question.append(row)

    metrics = {
        "hit_rate_at_k": round(compute_hit_rate(per_question), 4),
        "mrr": round(compute_mrr(per_question), 4),
        "unanswerable_accuracy": round(
            compute_unanswerable_accuracy(per_question), 4,
        ),
        "correctness": compute_correctness_rate(per_question),
        "mean_latency_s": round(
            sum(r["latency_s"] for r in per_question) / max(len(per_question), 1),
            3,
        ),
        "total_questions": len(per_question),
    }

    full_results = {
        "timestamp": datetime.now(UTC).isoformat(),
        "target": target_name,
        "metrics": metrics,
        "per_question": per_question,
    }

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_file = output_dir / f"{target_name}_{ts}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, default=str)
    logger.info("Results saved to %s", out_file)

    _print_summary(metrics, per_question, title=f"Evaluation Results: {target_name}")

    return full_results


def _print_summary(
    metrics: dict[str, Any],
    per_question: list[dict[str, Any]],
    title: str = "Evaluation Results",
) -> None:
    """Print a Markdown-formatted summary table."""
    print(f"\n## {title}\n")
    print("| Metric | Value |")
    print("|--------|-------|")
    print(f"| Hit Rate@k | {metrics['hit_rate_at_k']:.2%} |")
    print(f"| MRR | {metrics['mrr']:.4f} |")
    print(f"| Unanswerable Accuracy | {metrics['unanswerable_accuracy']:.2%} |")
    for k, v in metrics["correctness"].items():
        print(f"| {k} | {v:.2%} |")
    print(f"| Mean Latency | {metrics['mean_latency_s']:.3f}s |")
    print(f"| Total Questions | {metrics['total_questions']} |")

    print("\n## Per-Question Detail\n")
    print("| # | Question | Verdict | Hit | Latency |")
    print("|---|----------|---------|-----|---------|")
    for i, r in enumerate(per_question, 1):
        q = r["question"][:50]
        v = r["judge_verdict"]
        h = "Y" if r["retrieval_hit"] else "N"
        lat = f"{r['latency_s']:.2f}s"
        if not r["answerable"]:
            h = "R" if r["correctly_refused"] else "X"
        print(f"| {i} | {q} | {v} | {h} | {lat} |")


def print_comparison_table(
    baseline_metrics: dict[str, Any],
    graph_metrics: dict[str, Any],
) -> None:
    """Print side-by-side comparison between baseline and LangGraph."""
    print("\n" + "=" * 60)
    print("## Evaluation Comparison: Baseline vs LangGraph")
    print("=" * 60 + "\n")
    print("| Metric | Baseline | LangGraph |")
    print("|---|---|---|")
    print(
        f"| Hit Rate@k | {baseline_metrics['hit_rate_at_k']:.2%} "
        f"| {graph_metrics['hit_rate_at_k']:.2%} |"
    )
    print(
        f"| MRR | {baseline_metrics['mrr']:.4f} "
        f"| {graph_metrics['mrr']:.4f} |"
    )
    print(
        f"| Unanswerable Accuracy | {baseline_metrics['unanswerable_accuracy']:.2%} "
        f"| {graph_metrics['unanswerable_accuracy']:.2%} |"
    )
    b_corr = baseline_metrics["correctness"].get("CORRECT", 0.0)
    g_corr = graph_metrics["correctness"].get("CORRECT", 0.0)
    print(f"| Correct | {b_corr:.2%} | {g_corr:.2%} |")
    print(
        f"| Mean Latency | {baseline_metrics['mean_latency_s']:.3f}s "
        f"| {graph_metrics['mean_latency_s']:.3f}s |"
    )
    print(
        f"| Total Questions | {baseline_metrics['total_questions']} "
        f"| {graph_metrics['total_questions']} |"
    )


# ── CLI entry point ───────────────────────────────────────────────


def main() -> None:
    """Run evaluation from the command line."""
    import argparse

    from citewise.evaluation.baseline import baseline_answer
    from citewise.graph.builder import graph_answer
    from citewise.ingestion.indexer import Indexer
    from citewise.ingestion.registry import DocumentRegistry
    from citewise.llm import get_embeddings
    from citewise.retrieval.bm25 import BM25Index
    from citewise.retrieval.vector_store import ChromaStore

    parser = argparse.ArgumentParser(description="CiteWise evaluation")
    parser.add_argument(
        "--target",
        choices=["baseline", "graph", "compare"],
        default="compare",
        help="System to evaluate (default: compare)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip LLM-as-judge",
    )
    parser.add_argument(
        "--golden",
        default="data/eval/golden_set.jsonl",
        help="Path to golden set JSONL",
    )
    args = parser.parse_args()

    settings = get_settings()

    has_credentials = bool(
        settings.google_api_key or settings.openai_api_key or settings.anthropic_api_key
    )

    if has_credentials:
        embedding_fn = get_embeddings(settings)
        active_llm = get_llm(settings)
    elif args.dry_run:
        from tests.conftest import FakeEmbeddings
        from tests.test_graph import FakeLLM

        print("No API key in .env; running dry-run with offline deterministic doubles.")
        embedding_fn = FakeEmbeddings()
        active_llm = FakeLLM(
            relevant_flags=[True, True, False],
            answer_text="Based on the context, here is the factual answer [1].",
        )
    else:
        raise ValueError(
            "No API key found in .env. Please configure your API key in .env or run with --dry-run."
        )

    # ── Index samples ──
    print("Indexing sample files ...")
    chroma = ChromaStore(embedding_fn=embedding_fn, settings=settings)
    bm25 = BM25Index(settings=settings)
    registry = DocumentRegistry()
    indexer = Indexer(chroma, bm25, registry)

    samples_dir = Path("data/samples")
    for f in sorted(samples_dir.iterdir()):
        if f.suffix.lower() in {".pdf", ".docx", ".txt", ".csv", ".xlsx"}:
            n = indexer.index_file(f)
            print(f"  {f.name} -> {n} chunks")

    def run_baseline_fn(q: str) -> AnswerResult:
        return baseline_answer(
            q,
            chroma_store=chroma,
            llm=active_llm if not has_credentials else None,
            settings=settings,
        )

    def run_graph_fn(q: str) -> AnswerResult:
        return graph_answer(
            q,
            chroma_store=chroma,
            llm=active_llm if not has_credentials else None,
            fast_llm=active_llm if not has_credentials else None,
            settings=settings,
        )

    if args.target == "baseline":
        run_evaluation(
            answer_fn=run_baseline_fn,
            golden_path=args.golden,
            target_name="baseline",
            use_judge=not args.dry_run,
            settings=settings,
        )
    elif args.target == "graph":
        run_evaluation(
            answer_fn=run_graph_fn,
            golden_path=args.golden,
            target_name="langgraph",
            use_judge=not args.dry_run,
            settings=settings,
        )
    else:  # compare
        print("\n=== Evaluating Baseline ===")
        b_res = run_evaluation(
            answer_fn=run_baseline_fn,
            golden_path=args.golden,
            target_name="baseline",
            use_judge=not args.dry_run,
            settings=settings,
        )
        print("\n=== Evaluating LangGraph Workflow ===")
        g_res = run_evaluation(
            answer_fn=run_graph_fn,
            golden_path=args.golden,
            target_name="langgraph",
            use_judge=not args.dry_run,
            settings=settings,
        )
        print_comparison_table(b_res["metrics"], g_res["metrics"])

    registry.close()


if __name__ == "__main__":
    main()
