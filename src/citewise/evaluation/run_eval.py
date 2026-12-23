"""Run evaluation suite against test datasets.

Loads a golden JSONL file, runs an answer function over each question,
computes retrieval and generation metrics, and saves results to disk.

Usage::

    python -m citewise.evaluation.run_eval --target compare   # baseline vs graph
    python -m citewise.evaluation.run_eval --target ablation  # 5-stage ablation
    python -m citewise.evaluation.run_eval --target graph     # evaluate LangGraph
    python -m citewise.evaluation.run_eval --target baseline  # evaluate baseline
    python -m citewise.evaluation.run_eval --dry-run          # skip LLM judge
"""

from __future__ import annotations

import json
import logging
import math
import re
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from citewise.config import Settings, get_settings
from citewise.graph.nodes import _response_text, system_refused
from citewise.graph.prompts import EVAL_JUDGE_SYSTEM, EVAL_JUDGE_USER
from citewise.llm import LocalSentenceTransformerEmbeddings, get_embeddings, get_llm
from citewise.logging_setup import query_fingerprint
from citewise.schemas import AnswerResult

if TYPE_CHECKING:
    from citewise.retrieval.bm25 import BM25Index
    from citewise.retrieval.reranker import BaseReranker
    from citewise.retrieval.vector_store import ChromaStore

logger = logging.getLogger(__name__)

RAGAS_METRIC_KEYS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def _system_refused(answer: str) -> bool:
    """Return True if the system's answer indicates it couldn't find info."""
    return system_refused(answer)


# ── Metric computations ──────────────────────────────────────────


def compute_hit_at_1(results: list[dict[str, Any]]) -> float:
    """Fraction of answerable questions where expected source ranks #1."""
    answerable = [r for r in results if r["answerable"]]
    if not answerable:
        return 0.0
    hits = sum(1 for r in answerable if float(r.get("reciprocal_rank", 0.0)) == 1.0)
    return hits / len(answerable)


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


# ── RAGAS metrics ─────────────────────────────────────────────────


def _extract_contexts_for_row(row: dict[str, Any]) -> list[str]:
    """Extract non-empty document/tabular context strings from a result row's citations."""
    contexts: list[str] = []
    for cit in row.get("citations") or []:
        if not isinstance(cit, dict) or cit.get("is_web"):
            continue
        text = str(cit.get("chunk_text") or cit.get("snippet") or "").strip()
        if text:
            contexts.append(text)
    return contexts


def _safe_mean(values: list[Any]) -> float | None:
    """Compute arithmetic mean ignoring ``None`` and ``NaN`` entries."""
    clean: list[float] = []
    for val in values:
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isnan(fval) and not math.isinf(fval):
            clean.append(fval)
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def _normalize_ragas_scores(raw_result: Any, count: int) -> list[dict[str, float | None]]:
    """Extract per-sample RAGAS score dicts from an ``EvaluationResult`` or mapping."""
    rows: list[dict[str, float | None]] = [dict.fromkeys(RAGAS_METRIC_KEYS) for _ in range(count)]
    if hasattr(raw_result, "scores") and isinstance(raw_result.scores, list):
        for idx, item in enumerate(raw_result.scores[:count]):
            if not isinstance(item, dict):
                continue
            for key in RAGAS_METRIC_KEYS:
                val = item.get(key)
                if val is not None:
                    try:
                        fval = float(val)
                        if not math.isnan(fval) and not math.isinf(fval):
                            rows[idx][key] = round(fval, 4)
                    except (TypeError, ValueError):
                        pass
        return rows

    if isinstance(raw_result, dict):
        for key in RAGAS_METRIC_KEYS:
            col = raw_result.get(key)
            if not isinstance(col, list):
                continue
            for idx, val in enumerate(col[:count]):
                if val is not None:
                    try:
                        fval = float(val)
                        if not math.isnan(fval) and not math.isinf(fval):
                            rows[idx][key] = round(fval, 4)
                    except (TypeError, ValueError):
                        pass
    return rows


def compute_ragas_metrics(
    per_question: list[dict[str, Any]],
    *,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    settings: Settings | None = None,
    evaluator: Callable[..., Any] | None = None,
) -> dict[str, float | None]:
    """Compute RAGAS metrics over answerable rows and attach per-question scores.

    Returns a mapping with ``faithfulness``, ``answer_relevancy``,
    ``context_precision``, and ``context_recall`` (each ``float | None``).
    Failures are logged and yield ``None`` rather than aborting the eval run.
    """
    empty: dict[str, float | None] = dict.fromkeys(RAGAS_METRIC_KEYS)
    eligible: list[tuple[dict[str, Any], list[str]]] = []
    for row in per_question:
        if not row.get("answerable"):
            continue
        contexts = _extract_contexts_for_row(row)
        if not contexts:
            continue
        eligible.append((row, contexts))

    if not eligible:
        logger.info("No answerable rows with contexts available for RAGAS evaluation.")
        return empty

    s = settings or get_settings()
    try:
        from ragas import EvaluationDataset, MultiTurnSample, SingleTurnSample
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics._answer_relevance import AnswerRelevancy
        from ragas.metrics._context_precision import ContextPrecision
        from ragas.metrics._context_recall import ContextRecall
        from ragas.metrics._faithfulness import Faithfulness

        samples: list[SingleTurnSample | MultiTurnSample] = [
            SingleTurnSample(
                user_input=str(row["question"]),
                response=str(row["system_answer"]),
                retrieved_contexts=contexts,
                reference=str(row["expected_answer"]),
            )
            for row, contexts in eligible
        ]
        dataset = EvaluationDataset(samples=samples)
        metrics = [
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
            ContextRecall(),
        ]
        if evaluator is not None:
            raw_result = evaluator(dataset=dataset, metrics=metrics)
        else:
            active_llm = llm or get_llm(s)
            active_embeddings = embeddings or get_embeddings(s)
            raw_result = ragas_evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=active_llm,
                embeddings=active_embeddings,
                show_progress=False,
                raise_exceptions=False,
            )
    except Exception as exc:
        logger.warning("RAGAS evaluation failed; recording None metrics: %s", exc)
        return empty

    sample_scores = _normalize_ragas_scores(raw_result, len(eligible))
    for (row, _contexts), scores in zip(eligible, sample_scores, strict=True):
        row["ragas"] = scores

    return {key: _safe_mean([sample[key] for sample in sample_scores]) for key in RAGAS_METRIC_KEYS}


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
    use_ragas: bool | None = None,
    ragas_llm: BaseChatModel | None = None,
    ragas_embeddings: Embeddings | None = None,
    ragas_evaluator: Callable[..., Any] | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run *answer_fn* over the golden set and report metrics."""
    s = settings or get_settings()
    golden = load_golden_set(golden_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_ragas = (use_judge or ragas_evaluator is not None) if use_ragas is None else use_ragas

    per_question: list[dict[str, Any]] = []

    for item in golden:
        question = item["question"]
        expected = item["expected_answer"]
        answerable = item["answerable"]
        source_file = item.get("source_file")

        logger.info("Evaluating question (%s)", query_fingerprint(question))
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

    prose_answerable = [
        r for r in per_question if r["answerable"] and r.get("type", "prose") == "prose"
    ]
    prose_hit_at_1 = (
        sum(1 for r in prose_answerable if float(r.get("reciprocal_rank", 0.0)) == 1.0)
        / len(prose_answerable)
        if prose_answerable
        else 0.0
    )

    metrics: dict[str, Any] = {
        "hit_at_1": round(compute_hit_at_1(per_question), 4),
        "hit_rate_at_k": round(compute_hit_rate(per_question), 4),
        "mrr": round(compute_mrr(per_question), 4),
        "prose_hit_at_1": round(prose_hit_at_1, 4),
        "unanswerable_accuracy": round(
            compute_unanswerable_accuracy(per_question),
            4,
        ),
        "correctness": compute_correctness_rate(per_question),
        "mean_latency_s": round(
            sum(r["latency_s"] for r in per_question) / max(len(per_question), 1),
            3,
        ),
        "total_questions": len(per_question),
    }

    if run_ragas:
        metrics["ragas"] = compute_ragas_metrics(
            per_question,
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            settings=s,
            evaluator=ragas_evaluator,
        )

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
    print(f"| Hit@1 | {metrics.get('hit_at_1', 0.0):.2%} |")
    print(f"| Hit Rate@k | {metrics['hit_rate_at_k']:.2%} |")
    print(f"| MRR | {metrics['mrr']:.4f} |")
    print(f"| Unanswerable Accuracy | {metrics['unanswerable_accuracy']:.2%} |")
    for k, v in metrics["correctness"].items():
        print(f"| {k} | {v:.2%} |")
    ragas_scores = metrics.get("ragas")
    if isinstance(ragas_scores, dict):
        for rkey in RAGAS_METRIC_KEYS:
            rval = ragas_scores.get(rkey)
            label = rkey.replace("_", " ").title()
            print(
                f"| RAGAS {label} | {rval:.4f} |"
                if isinstance(rval, (int, float))
                else f"| RAGAS {label} | n/a |"
            )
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
    print(f"| MRR | {baseline_metrics['mrr']:.4f} | {graph_metrics['mrr']:.4f} |")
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


class _LocalSentenceTransformerEmbeddings(LocalSentenceTransformerEmbeddings):
    """Backward-compatible alias reusing shared cached local embeddings."""


class _AblationDryRunLLM(BaseChatModel):
    """Deterministic offline LLM double that cites every provided chunk [1]..[n].

    This allows dry-run retrieval evaluations to measure true Hit@k and MRR across
    all top-k ranked chunks rather than only rank 1.
    """

    answer_prefix: str = Field(default="Based on the retrieved context")

    @property
    def _llm_type(self) -> str:
        return "ablation_dry_run_llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(_response_text(m) for m in messages)
        indices = re.findall(r"(?m)^\[(\d+)\]\s+\(source:", prompt_text)
        unique_indices: list[str] = []
        for idx in indices:
            if idx not in unique_indices:
                unique_indices.append(idx)
        cites = " ".join(f"[{idx}]" for idx in unique_indices) if unique_indices else "[1]"
        text = f"{self.answer_prefix} {cites}."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        from citewise.graph.nodes import DocumentGrade, RouteDecision, VerifyResult

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                if schema is RouteDecision:
                    return RouteDecision(route="documents")
                if schema is VerifyResult:
                    return VerifyResult(
                        grounded=True,
                        addresses_question=True,
                        reason="dry-run verification",
                    )
                if schema is DocumentGrade:
                    return DocumentGrade(relevant=True, reason="dry-run grading")
                return schema()

        return _Runner()


def format_ablation_markdown(ablation_rows: list[dict[str, Any]]) -> str:
    """Format multi-stage ablation metrics as a Markdown comparison table."""
    lines = [
        "## Retrieval Ablation Study",
        "",
        "| Stage | Hit@1 | Hit@k | MRR | Prose Hit@1 | Unans. Acc | Correct | Mean Latency (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in ablation_rows:
        m = row["metrics"]
        corr = m["correctness"].get("CORRECT", 0.0)
        lines.append(
            f"| {row['label']} "
            f"| {m.get('hit_at_1', 0.0):.2%} "
            f"| {m['hit_rate_at_k']:.2%} "
            f"| {m['mrr']:.4f} "
            f"| {m.get('prose_hit_at_1', 0.0):.2%} "
            f"| {m['unanswerable_accuracy']:.2%} "
            f"| {corr:.2%} "
            f"| {m['mean_latency_s']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _compute_rerank_score_stats(
    golden: list[dict[str, Any]],
    chroma: ChromaStore,
    bm25: BM25Index,
    reranker: BaseReranker,
    settings: Settings,
) -> dict[str, Any]:
    """Measure top cross-encoder score separation on answerable vs unanswerable queries."""
    from citewise.retrieval.hybrid import HybridRetriever

    retriever = HybridRetriever(chroma_store=chroma, bm25_index=bm25, settings=settings)
    ans_scores: list[float] = []
    prose_ans_scores: list[float] = []
    unans_scores: list[float] = []

    for item in golden:
        q = item["question"]
        candidates = retriever.search(q, k=settings.top_k_candidates, use_hybrid=True)
        res = reranker.rerank(
            q,
            [doc for doc, _ in candidates],
            top_k=settings.top_k_final,
            apply_mmr=True,
            mmr_lambda=settings.mmr_lambda,
            mmr_similarity_threshold=settings.mmr_similarity_threshold,
        )
        if res.top_score is None:
            continue
        score = round(res.top_score, 4)
        if item["answerable"]:
            ans_scores.append(score)
            if item.get("type", "prose") == "prose":
                prose_ans_scores.append(score)
        else:
            unans_scores.append(score)

    recommended: float | None = None
    ref_ans = prose_ans_scores or ans_scores
    if ref_ans and unans_scores:
        recommended = round((min(ref_ans) + max(unans_scores)) / 2.0, 2)

    return {
        "answerable_min": min(ans_scores) if ans_scores else None,
        "answerable_mean": round(sum(ans_scores) / len(ans_scores), 4) if ans_scores else None,
        "answerable_max": max(ans_scores) if ans_scores else None,
        "prose_answerable_min": min(prose_ans_scores) if prose_ans_scores else None,
        "prose_answerable_mean": (
            round(sum(prose_ans_scores) / len(prose_ans_scores), 4) if prose_ans_scores else None
        ),
        "unanswerable_min": min(unans_scores) if unans_scores else None,
        "unanswerable_mean": (
            round(sum(unans_scores) / len(unans_scores), 4) if unans_scores else None
        ),
        "unanswerable_max": max(unans_scores) if unans_scores else None,
        "recommended_rerank_min_score": recommended,
    }


def run_ablation(
    chroma: ChromaStore,
    bm25: BM25Index,
    llm: BaseChatModel | None,
    fast_llm: BaseChatModel | None,
    reranker: BaseReranker | None,
    settings: Settings,
    golden_path: str | Path = "data/eval/golden_set.jsonl",
    output_dir: str | Path = "data/eval/results",
    use_judge: bool = True,
    use_ragas: bool | None = None,
    ragas_llm: BaseChatModel | None = None,
    ragas_embeddings: Embeddings | None = None,
    ragas_evaluator: Callable[..., Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the 5-stage retrieval ablation and save comparison outputs."""
    from citewise.evaluation.baseline import baseline_answer
    from citewise.graph.builder import build_graph, graph_answer
    from citewise.retrieval.reranker import get_reranker

    active_reranker = reranker or get_reranker(settings)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    golden = load_golden_set(golden_path)

    score_stats = _compute_rerank_score_stats(
        golden=golden,
        chroma=chroma,
        bm25=bm25,
        reranker=active_reranker,
        settings=settings,
    )

    # Use explicit threshold if configured; otherwise fall back to measured separation midpoint
    effective_min_score = (
        settings.effective_rerank_min_score
        if settings.rerank_min_score is not None
        else score_stats.get("recommended_rerank_min_score")
    )

    def _make_stage_settings(
        *,
        use_hybrid: bool,
        use_reranker: bool,
        use_parent_child: bool,
    ) -> Settings:
        return settings.model_copy(
            update={
                "use_hybrid": use_hybrid,
                "use_reranker": use_reranker,
                "use_parent_child": use_parent_child,
                "rerank_min_score": effective_min_score if use_reranker else None,
                "web_fallback_enabled": False,
                "max_retrieval_retries": 0 if dry_run else settings.max_retrieval_retries,
            }
        )

    stages: list[tuple[str, str, Callable[[str], AnswerResult]]] = [
        (
            "baseline",
            "1. Baseline (Vector top-k stuff)",
            lambda q: baseline_answer(
                q,
                chroma_store=chroma,
                llm=llm,
                settings=settings,
            ),
        ),
    ]

    graph_configs = [
        ("vector_only", "2. Vector only (LangGraph)", False, False, False),
        ("plus_hybrid", "3. + Hybrid (Vector + BM25 RRF)", True, False, False),
        ("plus_reranker", "4. + Reranker (CrossEncoder + MMR)", True, True, False),
        ("plus_parent_child", "5. + Parent-Child expansion", True, True, True),
    ]

    for stage_key, label, hybrid_on, rerank_on, pc_on in graph_configs:
        stage_settings = _make_stage_settings(
            use_hybrid=hybrid_on,
            use_reranker=rerank_on,
            use_parent_child=pc_on,
        )
        stage_app = build_graph(
            chroma_store=chroma,
            llm=llm,
            fast_llm=fast_llm,
            settings=stage_settings,
            bm25_index=bm25 if hybrid_on else None,
            reranker=active_reranker if rerank_on else None,
        )

        def _make_fn(app_ref: Any, st_ref: Settings) -> Callable[[str], AnswerResult]:
            return lambda q: graph_answer(
                q,
                app=app_ref,
                chroma_store=chroma,
                llm=llm,
                fast_llm=fast_llm,
                settings=st_ref,
                bm25_index=bm25 if st_ref.use_hybrid else None,
                reranker=active_reranker if st_ref.use_reranker else None,
            )

        stages.append((stage_key, label, _make_fn(stage_app, stage_settings)))

    ablation_rows: list[dict[str, Any]] = []
    for stage_key, label, fn in stages:
        print(f"\n=== Ablation Stage: {label} ===")
        res = run_evaluation(
            answer_fn=fn,
            golden_path=golden_path,
            output_dir=out_dir,
            target_name=f"ablation_{stage_key}",
            use_judge=use_judge,
            use_ragas=use_ragas,
            ragas_llm=ragas_llm,
            ragas_embeddings=ragas_embeddings,
            ragas_evaluator=ragas_evaluator,
            settings=settings,
        )
        ablation_rows.append(
            {
                "stage": stage_key,
                "label": label,
                "metrics": res["metrics"],
            }
        )

    table_md = format_ablation_markdown(ablation_rows)
    print("\n" + "=" * 72)
    print(table_md)
    print("Rerank top-score stats:", json.dumps(score_stats, indent=2))
    print("=" * 72)

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    summary_payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dry_run": dry_run,
        "rerank_min_score_used": effective_min_score,
        "rerank_score_stats": score_stats,
        "stages": ablation_rows,
    }
    json_path = out_dir / f"ablation_{ts}.json"
    md_path = out_dir / f"ablation_{ts}.md"
    latest_md_path = out_dir / "ablation_latest.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, default=str)

    ans_min = score_stats["answerable_min"]
    ans_mean = score_stats["answerable_mean"]
    ans_max = score_stats["answerable_max"]
    prose_min = score_stats["prose_answerable_min"]
    prose_mean = score_stats["prose_answerable_mean"]
    unans_min = score_stats["unanswerable_min"]
    unans_mean = score_stats["unanswerable_mean"]
    unans_max = score_stats["unanswerable_max"]
    rec_score = score_stats["recommended_rerank_min_score"]
    full_md = (
        table_md
        + "\n### Reranker Score Separation\n\n"
        + f"- `rerank_min_score` tested: `{effective_min_score}`\n"
        + f"- All answerable top score min/mean/max: `{ans_min}` / `{ans_mean}` / `{ans_max}`\n"
        + f"- Prose answerable top score min/mean: `{prose_min}` / `{prose_mean}`\n"
        + "- Unanswerable top score min/mean/max: "
        + f"`{unans_min}` / `{unans_mean}` / `{unans_max}`\n"
        + f"- Empirical prose/unanswerable midpoint: `{rec_score}`\n"
    )
    md_path.write_text(full_md, encoding="utf-8")
    latest_md_path.write_text(full_md, encoding="utf-8")
    logger.info("Saved ablation table to %s and %s", md_path, latest_md_path)
    return summary_payload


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
    from citewise.retrieval.reranker import get_reranker
    from citewise.retrieval.vector_store import ChromaStore

    parser = argparse.ArgumentParser(description="CiteWise evaluation")
    parser.add_argument(
        "--target",
        choices=["baseline", "graph", "compare", "ablation"],
        default="compare",
        help="System or study to evaluate (default: compare)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip LLM-as-judge (and allow offline deterministic doubles when no API key)",
    )
    parser.add_argument(
        "--golden",
        default="data/eval/golden_set.jsonl",
        help="Path to golden set JSONL",
    )
    parser.add_argument(
        "--output-dir",
        default="data/eval/results",
        help="Directory to write evaluation result JSON/Markdown files",
    )
    parser.add_argument(
        "--ragas",
        dest="use_ragas",
        action="store_true",
        default=None,
        help="Force-enable RAGAS metrics",
    )
    parser.add_argument(
        "--no-ragas",
        dest="use_ragas",
        action="store_false",
        help="Disable RAGAS metrics even when API keys are set",
    )
    parser.add_argument(
        "--embeddings",
        choices=["auto", "local", "fake"],
        default="auto",
        help="Embedding mode when running offline without API keys",
    )
    parser.add_argument(
        "--rerank-min-score",
        type=float,
        default=None,
        help="Optional override for RERANK_MIN_SCORE during evaluation",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.rerank_min_score is not None:
        settings = settings.model_copy(update={"rerank_min_score": args.rerank_min_score})

    has_credentials = bool(
        settings.google_api_key or settings.openai_api_key or settings.anthropic_api_key
    )

    embedding_fn: Embeddings
    active_llm: BaseChatModel | None = None
    if has_credentials:
        embedding_fn = get_embeddings(settings)
        active_llm = get_llm(settings)
    elif args.dry_run:
        if args.embeddings in ("auto", "local"):
            try:
                embedding_fn = _LocalSentenceTransformerEmbeddings(
                    model_name=settings.offline_eval_embedding_model
                )
                print(
                    f"No API key in .env; using local {settings.offline_eval_embedding_model} "
                    "embeddings + dry-run LLM."
                )
            except Exception as exc:
                from tests.conftest import FakeEmbeddings

                print(f"Local embeddings unavailable ({exc}); falling back to FakeEmbeddings.")
                embedding_fn = FakeEmbeddings()
        else:
            from tests.conftest import FakeEmbeddings

            print("No API key in .env; using FakeEmbeddings + dry-run LLM.")
            embedding_fn = FakeEmbeddings()

        active_llm = _AblationDryRunLLM()
    else:
        raise ValueError(
            "No API key found in .env. Please configure your API key in .env or run with --dry-run."
        )

    # Isolate ephemeral stores per evaluation run when running offline so stale
    # dimensions (e.g., 32-d FakeEmbeddings vs 384-d MiniLM) do not collide.
    with tempfile.TemporaryDirectory(
        prefix="citewise_eval_", ignore_cleanup_errors=True
    ) as tmp_eval_dir:
        tmp_path = Path(tmp_eval_dir)
        eval_settings = settings.model_copy(
            update={
                "chroma_dir": tmp_path / "chroma",
                "bm25_index_path": tmp_path / "bm25.pkl",
                "sqlite_db_path": tmp_path / "checkpoints.db",
            }
        )

        # ── Index samples ──
        print("Indexing sample files ...")
        chroma = ChromaStore(embedding_fn=embedding_fn, settings=eval_settings)
        bm25 = BM25Index(persist_path=eval_settings.bm25_index_path, settings=eval_settings)
        registry = DocumentRegistry(db_path=tmp_path / "registry.db")
        indexer = Indexer(chroma, bm25, registry, settings=eval_settings)

        samples_dir = Path("data/samples")
        for f in sorted(samples_dir.iterdir()):
            if f.suffix.lower() in {".pdf", ".docx", ".txt", ".csv", ".xlsx"}:
                n = indexer.index_file(f)
                print(f"  {f.name} -> {n} chunks")

        reranker = get_reranker(eval_settings) if eval_settings.use_reranker else None

        def run_baseline_fn(q: str) -> AnswerResult:
            return baseline_answer(
                q,
                chroma_store=chroma,
                llm=active_llm if not has_credentials else None,
                settings=eval_settings,
            )

        def run_graph_fn(q: str) -> AnswerResult:
            return graph_answer(
                q,
                chroma_store=chroma,
                llm=active_llm if not has_credentials else None,
                fast_llm=active_llm if not has_credentials else None,
                settings=eval_settings,
                bm25_index=bm25,
                reranker=reranker,
                registry=registry,
            )

        run_ragas = (not args.dry_run) if args.use_ragas is None else args.use_ragas

        if args.target == "baseline":
            run_evaluation(
                answer_fn=run_baseline_fn,
                golden_path=args.golden,
                output_dir=args.output_dir,
                target_name="baseline",
                use_judge=not args.dry_run,
                use_ragas=run_ragas,
                ragas_llm=active_llm if has_credentials else None,
                ragas_embeddings=embedding_fn if has_credentials else None,
                settings=eval_settings,
            )
        elif args.target == "graph":
            run_evaluation(
                answer_fn=run_graph_fn,
                golden_path=args.golden,
                output_dir=args.output_dir,
                target_name="langgraph",
                use_judge=not args.dry_run,
                use_ragas=run_ragas,
                ragas_llm=active_llm if has_credentials else None,
                ragas_embeddings=embedding_fn if has_credentials else None,
                settings=eval_settings,
            )
        elif args.target == "ablation":
            run_ablation(
                chroma=chroma,
                bm25=bm25,
                llm=active_llm if not has_credentials else None,
                fast_llm=active_llm if not has_credentials else None,
                reranker=reranker,
                settings=eval_settings,
                golden_path=args.golden,
                output_dir=args.output_dir,
                use_judge=not args.dry_run,
                use_ragas=run_ragas,
                ragas_llm=active_llm if has_credentials else None,
                ragas_embeddings=embedding_fn if has_credentials else None,
                dry_run=args.dry_run,
            )
        else:  # compare
            print("\n=== Evaluating Baseline ===")
            b_res = run_evaluation(
                answer_fn=run_baseline_fn,
                golden_path=args.golden,
                output_dir=args.output_dir,
                target_name="baseline",
                use_judge=not args.dry_run,
                use_ragas=run_ragas,
                ragas_llm=active_llm if has_credentials else None,
                ragas_embeddings=embedding_fn if has_credentials else None,
                settings=eval_settings,
            )
            print("\n=== Evaluating LangGraph Workflow ===")
            g_res = run_evaluation(
                answer_fn=run_graph_fn,
                golden_path=args.golden,
                output_dir=args.output_dir,
                target_name="langgraph",
                use_judge=not args.dry_run,
                use_ragas=run_ragas,
                ragas_llm=active_llm if has_credentials else None,
                ragas_embeddings=embedding_fn if has_credentials else None,
                settings=eval_settings,
            )
            print_comparison_table(b_res["metrics"], g_res["metrics"])

        registry.close()


if __name__ == "__main__":
    main()
