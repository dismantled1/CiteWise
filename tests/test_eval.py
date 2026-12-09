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
