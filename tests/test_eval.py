"""Tests for citewise.evaluation.run_eval metric calculations."""

from __future__ import annotations

import json

from citewise.evaluation.run_eval import (
    _check_retrieval,
    _system_refused,
    compute_correctness_rate,
    compute_hit_rate,
    compute_mrr,
    compute_unanswerable_accuracy,
    load_golden_set,
)
from citewise.schemas import AnswerResult, Citation

# ── Fixtures: fake per-question results ───────────────────────────


def _fake_results() -> list[dict]:
    """Return a fixed set of per-question result dicts."""
    return [
        {
            "question": "Q1",
            "answerable": True,
            "retrieval_hit": True,
            "reciprocal_rank": 1.0,
            "correctly_refused": False,
            "judge_verdict": "CORRECT",
            "latency_s": 0.5,
        },
        {
            "question": "Q2",
            "answerable": True,
            "retrieval_hit": True,
            "reciprocal_rank": 0.5,
            "correctly_refused": False,
            "judge_verdict": "PARTIALLY_CORRECT",
            "latency_s": 0.8,
        },
        {
            "question": "Q3",
            "answerable": True,
            "retrieval_hit": False,
            "reciprocal_rank": 0.0,
            "correctly_refused": False,
            "judge_verdict": "WRONG",
            "latency_s": 1.2,
        },
        {
            "question": "Q4 (unanswerable)",
            "answerable": False,
            "retrieval_hit": False,
            "reciprocal_rank": 0.0,
            "correctly_refused": True,
            "judge_verdict": "CORRECT",
            "latency_s": 0.3,
        },
        {
            "question": "Q5 (unanswerable, wrong)",
            "answerable": False,
            "retrieval_hit": False,
            "reciprocal_rank": 0.0,
            "correctly_refused": False,
            "judge_verdict": "WRONG",
            "latency_s": 0.4,
        },
    ]


# ── Tests for hit rate ────────────────────────────────────────────


class TestHitRate:
    def test_basic(self):
        results = _fake_results()
        # 3 answerable, 2 hits → 2/3
        rate = compute_hit_rate(results)
        assert abs(rate - 2 / 3) < 1e-6

    def test_all_hits(self):
        results = [
            {"answerable": True, "retrieval_hit": True},
            {"answerable": True, "retrieval_hit": True},
        ]
        assert compute_hit_rate(results) == 1.0

    def test_no_answerable(self):
        results = [{"answerable": False, "retrieval_hit": False}]
        assert compute_hit_rate(results) == 0.0

    def test_empty(self):
        assert compute_hit_rate([]) == 0.0


# ── Tests for MRR ─────────────────────────────────────────────────


class TestMRR:
    def test_basic(self):
        results = _fake_results()
        # 3 answerable: RR = 1.0, 0.5, 0.0 → mean = 0.5
        mrr = compute_mrr(results)
        assert abs(mrr - 0.5) < 1e-6

    def test_perfect(self):
        results = [
            {"answerable": True, "reciprocal_rank": 1.0},
            {"answerable": True, "reciprocal_rank": 1.0},
        ]
        assert compute_mrr(results) == 1.0

    def test_empty(self):
        assert compute_mrr([]) == 0.0


# ── Tests for correctness rate ────────────────────────────────────


class TestCorrectnessRate:
    def test_basic(self):
        results = _fake_results()
        rates = compute_correctness_rate(results)
        # 2 CORRECT, 1 PARTIALLY_CORRECT, 2 WRONG out of 5
        assert abs(rates["CORRECT"] - 2 / 5) < 1e-6
        assert abs(rates["PARTIALLY_CORRECT"] - 1 / 5) < 1e-6
        assert abs(rates["WRONG"] - 2 / 5) < 1e-6

    def test_all_correct(self):
        results = [{"judge_verdict": "CORRECT"}, {"judge_verdict": "CORRECT"}]
        rates = compute_correctness_rate(results)
        assert rates["CORRECT"] == 1.0
        assert rates["WRONG"] == 0.0


# ── Tests for unanswerable accuracy ──────────────────────────────


class TestUnanswerableAccuracy:
    def test_basic(self):
        results = _fake_results()
        # 2 unanswerable: 1 correctly refused → 0.5
        acc = compute_unanswerable_accuracy(results)
        assert abs(acc - 0.5) < 1e-6

    def test_no_unanswerable(self):
        results = [{"answerable": True, "correctly_refused": False}]
        assert compute_unanswerable_accuracy(results) == 0.0

    def test_all_refused(self):
        results = [
            {"answerable": False, "correctly_refused": True},
            {"answerable": False, "correctly_refused": True},
        ]
        assert compute_unanswerable_accuracy(results) == 1.0


# ── Tests for _system_refused ─────────────────────────────────────


class TestSystemRefused:
    def test_refusal_phrases(self):
        assert _system_refused("I could not find the answer in the docs.")
        assert _system_refused("The information is not available.")
        assert _system_refused("I'm unable to find that information.")

    def test_actual_answer(self):
        assert not _system_refused("The Solar System is 4.6 billion years old.")
        assert not _system_refused("Jupiter is the largest planet.")


# ── Tests for _check_retrieval ────────────────────────────────────


class TestCheckRetrieval:
    def test_hit_at_rank_1(self):
        result = AnswerResult(
            question="Q",
            answer="A",
            citations=[
                Citation(source_file="sample.pdf", snippet="text"),
            ],
        )
        hit, rr = _check_retrieval(result, "sample.pdf")
        assert hit is True
        assert rr == 1.0

    def test_hit_at_rank_2(self):
        result = AnswerResult(
            question="Q",
            answer="A",
            citations=[
                Citation(source_file="other.txt", snippet="text"),
                Citation(source_file="sample.pdf", snippet="text"),
            ],
        )
        hit, rr = _check_retrieval(result, "sample.pdf")
        assert hit is True
        assert abs(rr - 0.5) < 1e-6

    def test_miss(self):
        result = AnswerResult(
            question="Q",
            answer="A",
            citations=[
                Citation(source_file="other.txt", snippet="text"),
            ],
        )
        hit, rr = _check_retrieval(result, "sample.pdf")
        assert hit is False
        assert rr == 0.0

    def test_no_expected_source(self):
        result = AnswerResult(question="Q", answer="A")
        hit, rr = _check_retrieval(result, None)
        assert hit is False
        assert rr == 0.0


# ── Tests for load_golden_set ─────────────────────────────────────


class TestLoadGoldenSet:
    def test_loads_jsonl(self, tmp_path):
        fp = tmp_path / "test.jsonl"
        lines = [
            json.dumps({"question": "Q1", "answerable": True}),
            json.dumps({"question": "Q2", "answerable": False}),
        ]
        fp.write_text("\n".join(lines), encoding="utf-8")

        items = load_golden_set(fp)
        assert len(items) == 2
        assert items[0]["question"] == "Q1"
        assert items[1]["answerable"] is False

    def test_skips_blank_lines(self, tmp_path):
        fp = tmp_path / "test.jsonl"
        content = json.dumps({"question": "Q1"}) + "\n\n" + json.dumps({"question": "Q2"})
        fp.write_text(content, encoding="utf-8")
        assert len(load_golden_set(fp)) == 2


# ── Tests for RAGAS metrics integration ───────────────────────────


class _FakeEvalResult:
    def __init__(self, scores: list[dict[str, float | None]]) -> None:
        self.scores = scores


class TestRagasMetrics:
    def test_compute_ragas_metrics_attaches_scores_and_ignores_nan(self):
        from citewise.evaluation.run_eval import compute_ragas_metrics

        rows = [
            {
                "question": "What is Jupiter?",
                "expected_answer": "Largest planet.",
                "system_answer": "Jupiter is the largest planet.",
                "answerable": True,
                "citations": [{"source_file": "sample.pdf", "chunk_text": "Jupiter is largest."}],
            },
            {
                "question": "What is Mars?",
                "expected_answer": "Red planet.",
                "system_answer": "Mars is red.",
                "answerable": True,
                "citations": [{"source_file": "sample.pdf", "snippet": "Mars is red."}],
            },
            {
                "question": "Speed of light?",
                "expected_answer": "unanswerable",
                "system_answer": "Not found.",
                "answerable": False,
                "citations": [],
            },
        ]

        captured: dict[str, object] = {}

        def _fake_eval(*, dataset, metrics):
            captured["count"] = len(dataset.samples)
            captured["metric_names"] = [m.name for m in metrics]
            return _FakeEvalResult(
                [
                    {
                        "faithfulness": 1.0,
                        "answer_relevancy": 0.8,
                        "context_precision": 0.9,
                        "context_recall": 1.0,
                    },
                    {
                        "faithfulness": 0.5,
                        "answer_relevancy": float("nan"),
                        "context_precision": 0.7,
                        "context_recall": 0.8,
                    },
                ]
            )

        agg = compute_ragas_metrics(rows, evaluator=_fake_eval)
        assert captured["count"] == 2
        assert captured["metric_names"] == [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        ]
        assert agg == {
            "faithfulness": 0.75,
            "answer_relevancy": 0.8,
            "context_precision": 0.8,
            "context_recall": 0.9,
        }
        assert rows[0]["ragas"]["faithfulness"] == 1.0
        assert rows[1]["ragas"]["answer_relevancy"] is None
        assert "ragas" not in rows[2]

    def test_compute_ragas_metrics_handles_failure_gracefully(self):
        from citewise.evaluation.run_eval import compute_ragas_metrics

        rows = [
            {
                "question": "Q",
                "expected_answer": "A",
                "system_answer": "A",
                "answerable": True,
                "citations": [{"source_file": "doc.txt", "snippet": "context"}],
            }
        ]

        def _boom(*, dataset, metrics):
            raise RuntimeError("ragas backend down")

        agg = compute_ragas_metrics(rows, evaluator=_boom)
        assert agg == {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        }

    def test_run_evaluation_includes_ragas_when_enabled(self, tmp_path):
        from citewise.evaluation.run_eval import run_evaluation

        golden_fp = tmp_path / "golden.jsonl"
        golden_fp.write_text(
            json.dumps(
                {
                    "question": "What is Mars?",
                    "expected_answer": "Mars is the Red Planet.",
                    "source_file": "mars.txt",
                    "answerable": True,
                    "type": "prose",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        def _answer(_q: str) -> AnswerResult:
            return AnswerResult(
                question=_q,
                answer="Mars is the Red Planet [1].",
                citations=[
                    Citation(
                        source_file="mars.txt",
                        snippet="Mars is the Red Planet.",
                        chunk_text="Mars is the Red Planet due to iron oxide.",
                    )
                ],
                confidence=0.95,
            )

        res = run_evaluation(
            answer_fn=_answer,
            golden_path=golden_fp,
            output_dir=tmp_path / "out",
            target_name="ragas_smoke",
            use_judge=False,
            use_ragas=True,
            ragas_evaluator=lambda *, dataset, metrics: _FakeEvalResult(
                [
                    {
                        "faithfulness": 0.9,
                        "answer_relevancy": 0.85,
                        "context_precision": 1.0,
                        "context_recall": 0.95,
                    }
                ]
            ),
        )
        assert res["metrics"]["ragas"]["faithfulness"] == 0.9
        assert res["per_question"][0]["ragas"]["context_recall"] == 0.95
        saved_files = list((tmp_path / "out").glob("ragas_smoke_*.json"))
        assert len(saved_files) == 1


# ── Tests for generate_testset.py ─────────────────────────────────


class TestGenerateTestset:
    def test_collect_generate_dedup_save_and_promote(self, tmp_path, fake_embeddings):
        from langchain_core.documents import Document

        from citewise.evaluation.generate_testset import (
            DraftQABatch,
            RawDraftPair,
            append_to_golden_set,
            collect_indexed_chunks,
            generate_draft_testset,
            load_candidates,
            save_candidates,
        )
        from citewise.retrieval.bm25 import BM25Index
        from citewise.retrieval.vector_store import ChromaStore
        from tests.test_graph_routing import FakeLLMExtended

        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="testset_gen",
        )
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        docs = [
            Document(
                page_content="Mars is called the Red Planet due to iron oxide.",
                metadata={"doc_id": "d1", "chunk_index": "0", "file_name": "mars.pdf", "page": "2"},
            ),
            Document(
                page_content="Sheet: planets\nname,moons\nSaturn,146",
                metadata={
                    "doc_id": "d2",
                    "chunk_index": "0",
                    "file_name": "planets.csv",
                    "file_type": "csv",
                    "sheet": "planets",
                },
            ),
        ]
        chroma.add_documents(docs)
        bm25.add_documents(docs)

        from_chroma = collect_indexed_chunks(chroma_store=chroma, max_chunks_per_file=2)
        assert len(from_chroma) == 2
        from_bm25 = collect_indexed_chunks(bm25_index=bm25, max_chunks_per_file=2)
        assert len(from_bm25) == 2

        golden_fp = tmp_path / "golden.jsonl"
        golden_fp.write_text(
            json.dumps(
                {
                    "question": "Why is Mars called the Red Planet?",
                    "expected_answer": "Iron oxide.",
                    "source_file": "mars.pdf",
                    "answerable": True,
                    "type": "prose",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        fake_llm = FakeLLMExtended(
            structured_outputs=[
                DraftQABatch(
                    pairs=[
                        RawDraftPair(
                            question="Why is Mars called the Red Planet?",
                            expected_answer="Duplicate should be skipped.",
                        ),
                        RawDraftPair(
                            question="What chemical gives Mars its red color?",
                            expected_answer="Iron oxide.",
                            rationale="Directly stated on page 2.",
                        ),
                    ]
                ),
                DraftQABatch(
                    pairs=[
                        RawDraftPair(
                            question="How many moons does Saturn have in planets.csv?",
                            expected_answer="146 moons.",
                        )
                    ]
                ),
            ]
        )
        drafts = generate_draft_testset(
            from_chroma,
            llm=fake_llm,
            questions_per_file=2,
            existing_golden_path=golden_fp,
        )
        assert len(drafts) == 2
        assert "<DOCUMENT_CONTEXT>" in str(fake_llm.recorded_structured_prompts[0])
        by_file = {d.source_file: d for d in drafts}
        assert by_file["mars.pdf"].expected_page_or_sheet == 2
        assert by_file["mars.pdf"].type == "prose"
        assert by_file["planets.csv"].expected_page_or_sheet == "planets"
        assert by_file["planets.csv"].type == "tabular"

        cand_fp = tmp_path / "candidates.jsonl"
        assert save_candidates(drafts, cand_fp) == 2
        assert save_candidates(drafts, cand_fp) == 0  # dedup
        assert len(load_candidates(cand_fp)) == 2

        # Promote one candidate into golden set (and prevent duplicate promotion)
        assert append_to_golden_set(drafts[0], golden_fp) is True
        assert append_to_golden_set(drafts[0], golden_fp) is False
        assert len(load_golden_set(golden_fp)) == 2


# ── Tests for Evaluation Dashboard & CI workflow ──────────────────


class TestEvalDashboardAndCI:
    def test_dashboard_loaders_and_apptest_with_real_results(self, tmp_path, monkeypatch):
        from pathlib import Path

        import streamlit as st
        from app.components.eval_dashboard import (
            build_ablation_dataframe,
            build_trend_dataframe,
            extract_failed_questions,
            load_eval_artifacts,
        )
        from streamlit.testing.v1 import AppTest

        from citewise.evaluation.generate_testset import load_candidates
        from citewise.feedback import FeedbackStore

        results_dir = Path("data/eval/results")
        runs, ablations = load_eval_artifacts(results_dir)
        assert len(runs) >= 1
        assert len(ablations) >= 1

        trend_df = build_trend_dataframe(runs)
        assert not trend_df.empty
        assert {"Hit@1", "Hit Rate@k", "MRR"}.issubset(set(trend_df["metric"]))

        abl_df = build_ablation_dataframe(ablations[-1])
        assert len(abl_df) == 5

        failures = extract_failed_questions(runs[-1])
        assert isinstance(failures, list)

        # Render full multipage Evaluation script against real data/eval/results/
        db_path = tmp_path / "feedback.db"
        fb_store = FeedbackStore(db_path=db_path)
        fb_store.save_feedback(
            message_id="fb-down-1",
            thread_id="t-99",
            question="Which country has the highest population?",
            answer="I could not find it.",
            trace=["condense_question", "route_question", "not_found"],
            rating="down",
        )
        fb_store.close()

        st.cache_resource.clear()
        monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
        monkeypatch.setenv("BM25_INDEX_PATH", str(tmp_path / "bm25.pkl"))
        page_path = Path("app/pages/1_Evaluation.py").resolve()
        at = AppTest.from_file(str(page_path), default_timeout=20)
        at.run()
        assert not at.exception
        assert any("CiteWise Evaluation Dashboard" in t.value for t in at.title)
        assert len(at.dataframe) >= 1

        # Verify turning a thumbs-down answer into a candidate writes to temp candidates.jsonl
        cand_fp = tmp_path / "candidates.jsonl"
        golden_fp = tmp_path / "golden.jsonl"

        def _app(res_dir: str, db_file: str, cand_file: str, gold_file: str) -> None:
            from app.components.eval_dashboard import render_evaluation_dashboard

            from citewise.feedback import FeedbackStore

            store = FeedbackStore(db_path=db_file)
            try:
                render_evaluation_dashboard(
                    results_dir=res_dir,
                    feedback_store=store,
                    candidates_path=cand_file,
                    golden_path=gold_file,
                )
            finally:
                store.close()

        at_cand = AppTest.from_function(
            _app,
            args=(str(results_dir), str(db_path), str(cand_fp), str(golden_fp)),
            default_timeout=20,
        )
        at_cand.run()
        assert not at_cand.exception
        submit_btn = next(b for b in at_cand.button if "Turn into golden-set candidate" in b.label)
        submit_btn.click().run()
        assert not at_cand.exception
        cands = load_candidates(cand_fp)
        assert len(cands) == 1
        assert cands[0].source == "feedback_down"
        assert cands[0].question == "Which country has the highest population?"

        # Approve candidate into golden_set.jsonl
        at_cand.run()
        approve_btn = next(b for b in at_cand.button if "Approve & add to golden set" in b.label)
        approve_btn.click().run()
        assert not at_cand.exception
        assert len(load_golden_set(golden_fp)) == 1
        st.cache_resource.clear()

    def test_github_actions_workflow_structure(self):
        from pathlib import Path

        import yaml

        wf_path = Path(".github/workflows/ci.yml")
        assert wf_path.exists()
        data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        # PyYAML parses bare "on:" key as boolean True under YAML 1.1 rules
        triggers = data.get("on") or data.get(True)
        assert "push" in triggers
        steps = data["jobs"]["quality-and-tests"]["steps"]
        joined_runs = "\n".join(str(s.get("run", "")) for s in steps)
        for required in (
            "ruff check",
            "ruff format --check",
            "mypy src/citewise/",
            "mypy app/",
            "pytest tests/",
            "citewise.evaluation.run_eval",
            "--dry-run",
            "--embeddings fake",
        ):
            assert required in joined_runs, f"Missing CI step command: {required}"
