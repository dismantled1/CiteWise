"""Evaluation dashboard loaders and Streamlit rendering components."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import altair as alt
import pandas as pd
import streamlit as st

from citewise.evaluation.generate_testset import (
    DraftQAPair,
    append_to_golden_set,
    load_candidates,
    save_candidates,
)
from citewise.evaluation.run_eval import RAGAS_METRIC_KEYS
from citewise.feedback import FeedbackRecord, FeedbackStore

logger = logging.getLogger(__name__)


def load_eval_artifacts(
    results_dir: str | Path = "data/eval/results",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load individual run JSONs and ablation summary JSONs from *results_dir*.

    Returns ``(runs, ablations)``, both sorted chronologically ascending.
    Corrupt JSON files are logged and skipped cleanly.
    """
    directory = Path(results_dir)
    if not directory.exists():
        return [], []

    runs: list[dict[str, Any]] = []
    ablations: list[dict[str, Any]] = []

    for fp in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping unreadable eval result %s: %s", fp.name, exc)
            continue
        if not isinstance(payload, dict):
            continue
        entry = dict(payload)
        entry["_file_name"] = fp.name
        if "stages" in entry and isinstance(entry["stages"], list):
            ablations.append(entry)
        elif "metrics" in entry and isinstance(entry["metrics"], dict):
            runs.append(entry)

    runs.sort(key=lambda r: (str(r.get("timestamp", "")), str(r.get("_file_name", ""))))
    ablations.sort(key=lambda r: (str(r.get("timestamp", "")), str(r.get("_file_name", ""))))
    return runs, ablations


def build_trend_dataframe(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten run JSON dicts into a tidy long-form DataFrame for Altair trend charts."""
    records: list[dict[str, Any]] = []
    for run in runs:
        ts = str(run.get("timestamp", ""))
        target = str(run.get("target", "unknown"))
        fname = str(run.get("_file_name", ""))
        metrics = run.get("metrics", {})
        if not isinstance(metrics, dict):
            continue

        correctness = metrics.get("correctness", {})
        correct_rate = (
            float(correctness.get("CORRECT", 0.0)) if isinstance(correctness, dict) else 0.0
        )
        metric_values: dict[str, float | None] = {
            "Hit@1": _opt_float(metrics.get("hit_at_1")),
            "Hit Rate@k": _opt_float(metrics.get("hit_rate_at_k")),
            "MRR": _opt_float(metrics.get("mrr")),
            "Unanswerable Acc": _opt_float(metrics.get("unanswerable_accuracy")),
            "Correct": correct_rate,
        }
        ragas_block = metrics.get("ragas")
        if isinstance(ragas_block, dict):
            for rkey in RAGAS_METRIC_KEYS:
                metric_values[f"RAGAS: {rkey.replace('_', ' ').title()}"] = _opt_float(
                    ragas_block.get(rkey)
                )

        run_label = f"{target} ({ts[:19].replace('T', ' ')})" if ts else fname
        for metric_name, val in metric_values.items():
            if val is None:
                continue
            records.append(
                {
                    "timestamp": ts or fname,
                    "run_label": run_label,
                    "target": target,
                    "metric": metric_name,
                    "value": round(val, 4),
                    "file_name": fname,
                }
            )
    return pd.DataFrame(records)


def build_ablation_dataframe(ablation: dict[str, Any]) -> pd.DataFrame:
    """Convert an ablation summary JSON dict into a display DataFrame."""
    rows: list[dict[str, Any]] = []
    for stage in ablation.get("stages", []):
        if not isinstance(stage, dict):
            continue
        m = stage.get("metrics", {})
        if not isinstance(m, dict):
            continue
        corr = m.get("correctness", {})
        row: dict[str, Any] = {
            "Stage": str(stage.get("label") or stage.get("stage") or "unknown"),
            "Hit@1": _opt_float(m.get("hit_at_1")),
            "Hit@k": _opt_float(m.get("hit_rate_at_k")),
            "MRR": _opt_float(m.get("mrr")),
            "Prose Hit@1": _opt_float(m.get("prose_hit_at_1")),
            "Unans. Acc": _opt_float(m.get("unanswerable_accuracy")),
            "Correct": float(corr.get("CORRECT", 0.0)) if isinstance(corr, dict) else 0.0,
            "Mean Latency (s)": _opt_float(m.get("mean_latency_s")),
        }
        ragas_block = m.get("ragas")
        if isinstance(ragas_block, dict):
            for rkey in RAGAS_METRIC_KEYS:
                val = _opt_float(ragas_block.get(rkey))
                if val is not None:
                    row[f"RAGAS {rkey.replace('_', ' ').title()}"] = val
        rows.append(row)
    return pd.DataFrame(rows)


def extract_failed_questions(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Return failing rows from a single eval run dict."""
    failures: list[dict[str, Any]] = []
    for row in run.get("per_question", []):
        if not isinstance(row, dict):
            continue
        answerable = bool(row.get("answerable", True))
        verdict = str(row.get("judge_verdict", "SKIPPED")).upper()
        hit = bool(row.get("retrieval_hit", False))
        refused_ok = bool(row.get("correctly_refused", False))

        reasons: list[str] = []
        if answerable:
            if not hit:
                reasons.append("retrieval_miss")
            if verdict in ("WRONG", "PARTIALLY_CORRECT"):
                reasons.append(f"verdict:{verdict.lower()}")
        elif not refused_ok:
            reasons.append("should_have_refused")

        if reasons:
            enriched = dict(row)
            enriched["_failure_reasons"] = reasons
            failures.append(enriched)
    return failures


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _render_metric_trends(runs: list[dict[str, Any]]) -> None:
    st.subheader("Metric Trends Across Runs")
    if not runs:
        st.info("No evaluation run JSON files found in `data/eval/results/`.")
        return

    latest = runs[-1]
    lm = latest.get("metrics", {})
    corr = lm.get("correctness", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Latest Hit@1", f"{float(lm.get('hit_at_1') or 0.0):.1%}")
    c2.metric("Latest Hit@k", f"{float(lm.get('hit_rate_at_k') or 0.0):.1%}")
    c3.metric("Latest MRR", f"{float(lm.get('mrr') or 0.0):.3f}")
    c4.metric("Unans. Acc", f"{float(lm.get('unanswerable_accuracy') or 0.0):.1%}")
    c5.metric(
        "Correct",
        f"{float(corr.get('CORRECT', 0.0)) if isinstance(corr, dict) else 0.0:.1%}",
    )

    ragas_latest = lm.get("ragas")
    if isinstance(ragas_latest, dict):
        rc = st.columns(4)
        for col, rkey in zip(rc, RAGAS_METRIC_KEYS, strict=True):
            val = _opt_float(ragas_latest.get(rkey))
            col.metric(
                f"RAGAS {rkey.replace('_', ' ').title()}",
                f"{val:.3f}" if val is not None else "n/a",
            )

    all_targets = sorted({str(r.get("target", "unknown")) for r in runs})
    selected_targets = st.multiselect(
        "Filter runs by target",
        options=all_targets,
        default=all_targets,
        key="eval_trend_targets",
    )
    filtered_runs = [r for r in runs if str(r.get("target", "unknown")) in selected_targets]
    df = build_trend_dataframe(filtered_runs)
    if df.empty:
        st.info("No metrics match the selected target filter.")
        return

    available_metrics = sorted(df["metric"].unique().tolist())
    default_metrics = [
        m for m in ("Hit@1", "Hit Rate@k", "MRR", "Unanswerable Acc") if m in available_metrics
    ] or available_metrics[:4]
    selected_metrics = st.multiselect(
        "Metrics to plot",
        options=available_metrics,
        default=default_metrics,
        key="eval_trend_metrics",
    )
    plot_df = df[df["metric"].isin(selected_metrics)]
    if plot_df.empty:
        return

    chart = (
        alt.Chart(plot_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("run_label:N", sort=None, title="Run"),
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
            color=alt.Color("metric:N", title="Metric"),
            tooltip=["file_name", "target", "metric", "value", "timestamp"],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, width="stretch")


def _render_ablation_section(ablations: list[dict[str, Any]]) -> None:
    st.subheader("Retrieval Ablation Table")
    if not ablations:
        st.info("No ablation summary JSON files found in `data/eval/results/`.")
        return

    labels = [
        f"{a.get('_file_name', 'ablation')} ({str(a.get('timestamp', ''))[:19].replace('T', ' ')})"
        for a in reversed(ablations)
    ]
    choice_idx = st.selectbox(
        "Select ablation run",
        options=list(range(len(labels))),
        format_func=lambda i: labels[i],
        key="eval_ablation_select",
    )
    selected = list(reversed(ablations))[choice_idx]
    df = build_ablation_dataframe(selected)
    if df.empty:
        st.info("Selected ablation file has no stage metrics.")
        return

    st.dataframe(df, width="stretch", hide_index=True)

    stats = selected.get("rerank_score_stats")
    if isinstance(stats, dict):
        st.caption(
            f"Rerank threshold tested: `{selected.get('rerank_min_score_used')}` · "
            f"Empirical midpoint: `{stats.get('recommended_rerank_min_score')}` · "
            f"Prose min/mean: `{stats.get('prose_answerable_min')}` / "
            f"`{stats.get('prose_answerable_mean')}` · "
            f"Unanswerable min/max: `{stats.get('unanswerable_min')}` / "
            f"`{stats.get('unanswerable_max')}`"
        )

    chart_cols = [c for c in ("Hit@1", "Hit@k", "MRR", "Unans. Acc") if c in df.columns]
    if chart_cols:
        melted = df.melt(
            id_vars=["Stage"],
            value_vars=chart_cols,
            var_name="Metric",
            value_name="Score",
        )
        bar = (
            alt.Chart(melted)
            .mark_bar()
            .encode(
                x=alt.X("Stage:N", sort=None, title="Ablation Stage"),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                color="Metric:N",
                xOffset="Metric:N",
                tooltip=["Stage", "Metric", "Score"],
            )
            .properties(height=280)
        )
        st.altair_chart(bar, width="stretch")


def _render_failures_section(runs: list[dict[str, Any]]) -> None:
    st.subheader("Per-Question Failures")
    if not runs:
        st.info("No runs available to inspect failures.")
        return

    reversed_runs = list(reversed(runs))
    labels = [f"{r.get('target', 'run')} · {r.get('_file_name', '')}" for r in reversed_runs]
    idx = st.selectbox(
        "Inspect run",
        options=list(range(len(labels))),
        format_func=lambda i: labels[i],
        key="eval_failure_run_select",
    )
    selected_run = reversed_runs[idx]
    failures = extract_failed_questions(selected_run)
    total = int(selected_run.get("metrics", {}).get("total_questions", 0))
    if not failures:
        st.success(f"No failures in `{selected_run.get('_file_name', '')}` ({total} questions).")
        return

    st.caption(
        f"Showing {len(failures)} failing question(s) out of {total} in "
        f"`{selected_run.get('_file_name', '')}`."
    )
    for f_idx, row in enumerate(failures, start=1):
        reasons = ", ".join(row.get("_failure_reasons", []))
        title = f"{f_idx}. {row.get('question', '')} [{reasons}]"
        with st.expander(title, expanded=False):
            st.caption("Expected answer")
            st.text(str(row.get("expected_answer", "")))
            st.caption("System answer")
            st.text(str(row.get("system_answer", "")))
            st.caption(
                f"Type: `{row.get('type', 'prose')}` · "
                f"Source: `{row.get('source_file') or 'none'}` · "
                f"Hit: `{row.get('retrieval_hit')}` · "
                f"RR: `{row.get('reciprocal_rank')}` · "
                f"Verdict: `{row.get('judge_verdict')}` · "
                f"Confidence: `{row.get('confidence')}`"
            )
            ragas_row = row.get("ragas")
            if isinstance(ragas_row, dict):
                st.caption(f"RAGAS: `{json.dumps(ragas_row)}`")


def _render_feedback_candidates_section(
    *,
    feedback_store: FeedbackStore,
    candidates_path: Path,
    golden_path: Path,
) -> None:
    st.subheader("Thumbs-Down Feedback → Golden-Set Candidates")
    try:
        all_feedback = feedback_store.list_feedback(limit=200)
    except Exception as exc:
        st.error(f"Could not read user feedback: {exc}")
        return

    negative: list[FeedbackRecord] = [r for r in all_feedback if r.rating == "down"]
    if not negative:
        st.info("No thumbs-down answers recorded yet. Use the 👎 button in chat to flag issues.")
    else:
        for item in negative:
            label = f"👎 {item.question[:80]} ({item.created_at[:19].replace('T', ' ')})"
            with st.expander(label, expanded=False):
                st.markdown("**Question:**")
                st.text(item.question)
                st.markdown("**Assistant answer:**")
                st.text(item.answer)
                trace_str = " -> ".join(item.trace) if item.trace else "(none)"
                st.caption(f"Thread: `{item.thread_id}` · Trace: `{trace_str}`")

                with st.form(key=f"cand_form_{item.message_id}"):
                    expected_ans = st.text_area(
                        "Expected answer (edit before saving)",
                        value=item.answer,
                        key=f"cand_ans_{item.message_id}",
                    )
                    c1, c2, c3 = st.columns(3)
                    src_file = c1.text_input(
                        "Source file (optional)",
                        value="",
                        key=f"cand_src_{item.message_id}",
                    )
                    q_type: Literal["prose", "tabular"] = c2.selectbox(
                        "Type",
                        options=["prose", "tabular"],
                        key=f"cand_type_{item.message_id}",
                    )
                    answerable = c3.checkbox(
                        "Answerable",
                        value=True,
                        key=f"cand_ansable_{item.message_id}",
                    )
                    submitted = st.form_submit_button("Turn into golden-set candidate")
                    if submitted:
                        cand = DraftQAPair(
                            question=item.question,
                            expected_answer=expected_ans.strip() or item.answer,
                            source_file=src_file.strip() or None,
                            answerable=answerable,
                            type=q_type,
                            rationale=f"Promoted from thumbs-down feedback {item.message_id}",
                            source="feedback_down",
                            status="pending",
                        )
                        added = save_candidates([cand], candidates_path)
                        if added:
                            st.success(f"Saved candidate to `{candidates_path}`.")
                        else:
                            st.warning("This question is already in the candidates queue.")

    st.divider()
    st.subheader("Pending Golden-Set Candidates")
    candidates = load_candidates(candidates_path)
    if not candidates:
        st.caption(
            f"No candidates in `{candidates_path}` yet. Run "
            "`python -m citewise.evaluation.generate_testset` or flag a thumbs-down answer above."
        )
        return

    st.caption(f"{len(candidates)} candidate(s) in `{candidates_path}` awaiting review.")
    for c_idx, cand in enumerate(candidates):
        with st.expander(
            f"[{cand.source}] {cand.question[:80]} ({cand.type})",
            expanded=False,
        ):
            st.caption("Expected answer")
            st.text(cand.expected_answer)
            st.caption(
                f"Source: `{cand.source_file or 'none'}` · "
                f"Answerable: `{cand.answerable}` · "
                f"Rationale: {cand.rationale or 'n/a'}"
            )
            if st.button(
                "Approve & add to golden set",
                key=f"approve_cand_{c_idx}",
            ):
                if append_to_golden_set(cand, golden_path):
                    st.success(f"Added to `{golden_path}`.")
                else:
                    st.warning("Question already exists in the golden set.")


def render_evaluation_dashboard(
    *,
    results_dir: str | Path = "data/eval/results",
    feedback_store: FeedbackStore,
    candidates_path: str | Path = "data/eval/candidates.jsonl",
    golden_path: str | Path = "data/eval/golden_set.jsonl",
) -> None:
    """Render the full CiteWise Evaluation dashboard page."""
    st.title("CiteWise Evaluation Dashboard")
    st.caption("Tracks retrieval/generation quality, ablations, failures, and feedback triage.")

    runs, ablations = load_eval_artifacts(results_dir)
    _render_metric_trends(runs)
    st.divider()
    _render_ablation_section(ablations)
    st.divider()
    _render_failures_section(runs)
    st.divider()
    _render_feedback_candidates_section(
        feedback_store=feedback_store,
        candidates_path=Path(candidates_path),
        golden_path=Path(golden_path),
    )
