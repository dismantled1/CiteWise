"""Tests for Phase 8: hybrid retrieval, MMR, parent-child expansion, reranker, and wiring."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.sqlite import SqliteSaver

from citewise.config import Settings
from citewise.evaluation.run_eval import (
    _AblationDryRunLLM,
    compute_hit_at_1,
    format_ablation_markdown,
    run_ablation,
)
from citewise.graph.builder import build_graph, graph_answer
from citewise.graph.edges import route_after_grading
from citewise.graph.nodes import GraphNodes
from citewise.graph.prompts import NOT_FOUND_ANSWER
from citewise.graph.state import GraphState
from citewise.ingestion.chunkers import chunk_documents
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.hybrid import (
    HybridRetriever,
    chunk_key,
    expand_parent_chunks,
    mmr_filter,
    reciprocal_rank_fusion,
)
from citewise.retrieval.reranker import (
    BaseReranker,
    HostedAPIReranker,
    LocalCrossEncoderReranker,
    RerankResult,
    get_reranker,
)
from citewise.retrieval.vector_store import ChromaStore
from tests.test_graph_routing import FakeLLMExtended

# ── Test doubles ──────────────────────────────────────────────────


class FakeReranker(BaseReranker):
    """Deterministic score lookup reranker for offline tests."""

    def __init__(self, scores_by_substring: dict[str, float] | None = None, default: float = 0.0):
        self._map = scores_by_substring or {}
        self._default = default
        self.calls: list[tuple[str, int]] = []

    def score_pairs(self, query: str, documents: list[Document]) -> list[float]:
        self.calls.append((query, len(documents)))
        out: list[float] = []
        for doc in documents:
            matched = self._default
            for substr, score in self._map.items():
                if substr.lower() in doc.page_content.lower():
                    matched = score
                    break
            out.append(matched)
        return out


# ── RRF & HybridRetriever tests ───────────────────────────────────


class TestReciprocalRankFusion:
    def test_boosts_documents_appearing_in_both_lists(self) -> None:
        d1 = Document(page_content="Alpha text", metadata={"doc_id": "1", "chunk_index": "0"})
        d2 = Document(page_content="Beta text", metadata={"doc_id": "2", "chunk_index": "0"})
        d3 = Document(page_content="Gamma text", metadata={"doc_id": "3", "chunk_index": "0"})

        vec = [(d1, 0.9), (d2, 0.8)]
        bm25 = [(d3, 5.0), (d2, 3.0)]
        merged = reciprocal_rank_fusion([vec, bm25], k=60)

        # d2 is rank 2 in both lists -> 2 / 62 > 1 / 61 (d1 or d3)
        assert merged[0][0].metadata["doc_id"] == "2"
        assert len(merged) == 3
        assert abs(merged[0][1] - (1 / 62 + 1 / 62)) < 1e-9

    def test_empty_and_mismatched_weights(self) -> None:
        assert reciprocal_rank_fusion([]) == []
        d1 = Document(page_content="One")
        with pytest.raises(ValueError, match="weights length"):
            reciprocal_rank_fusion([[(d1, 1.0)]], weights=[1.0, 2.0])

    def test_chunk_key_fallbacks(self) -> None:
        d_full = Document(page_content="x", metadata={"doc_id": "a", "chunk_index": "2"})
        d_hash = Document(page_content="x", metadata={"file_name": "f.txt", "content_hash": "abc"})
        d_plain = Document(page_content="hello world", metadata={"file_name": "f.txt"})
        assert chunk_key(d_full) == "a_2"
        assert chunk_key(d_hash) == "f.txt:abc"
        assert chunk_key(d_plain).startswith("f.txt::")


class TestHybridRetriever:
    def test_parallel_execution_and_rrf_merge(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        docs = [
            Document(
                page_content="LangGraph manages stateful agent workflows.",
                metadata={"doc_id": "d1", "chunk_index": "0", "file_name": "arch.txt"},
            ),
            Document(
                page_content="ChromaDB persists dense vector embeddings.",
                metadata={"doc_id": "d2", "chunk_index": "0", "file_name": "vec.txt"},
            ),
            Document(
                page_content="BM25 computes exact lexical keyword overlap.",
                metadata={"doc_id": "d3", "chunk_index": "0", "file_name": "lex.txt"},
            ),
        ]
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="hybrid_test",
        )
        chroma.add_documents(docs)
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        bm25.add_documents(docs)

        threads_used: set[int] = set()
        orig_vec = chroma.similarity_search
        orig_bm25 = bm25.search

        def tracked_vec(q: str, k: int = 5) -> list[tuple[Document, float]]:
            threads_used.add(threading.get_ident())
            time.sleep(0.02)
            return orig_vec(q, k=k)

        def tracked_bm25(q: str, k: int = 5) -> list[tuple[Document, float]]:
            threads_used.add(threading.get_ident())
            time.sleep(0.02)
            return orig_bm25(q, k=k)

        chroma.similarity_search = tracked_vec  # type: ignore[method-assign]
        bm25.search = tracked_bm25  # type: ignore[method-assign]

        retriever = HybridRetriever(
            chroma_store=chroma,
            bm25_index=bm25,
            settings=Settings(use_hybrid=True, rrf_k=60),
        )
        results = retriever.search("BM25 lexical keyword", k=3)
        assert len(results) == 3
        assert len(threads_used) == 2
        assert results[0][0].metadata["doc_id"] == "d3"

    def test_vector_only_when_hybrid_disabled(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        docs = [
            Document(
                page_content="UniqueKeywordXYZ matches BM25.",
                metadata={"doc_id": "d1", "chunk_index": "0"},
            )
        ]
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="vec_only_test",
        )
        chroma.add_documents(docs)
        bm25 = MagicMock(spec=BM25Index)
        bm25.count.return_value = 1

        retriever = HybridRetriever(
            chroma_store=chroma,
            bm25_index=bm25,
            settings=Settings(use_hybrid=False),
        )
        res = retriever.search("UniqueKeywordXYZ", k=2)
        assert len(res) == 1
        bm25.search.assert_not_called()
        assert retriever.search("   ", k=2) == []


# ── MMR diversity filtering tests ─────────────────────────────────


class TestMMRFilter:
    def test_drops_near_duplicate_chunks(self) -> None:
        d1 = Document(
            page_content="Mars is the fourth planet from the Sun with iron oxide dust.",
            metadata={"id": "1"},
        )
        d1_dup = Document(
            page_content="Mars is the fourth planet from the Sun with iron oxide dust!",
            metadata={"id": "2"},
        )
        d2 = Document(
            page_content="Jupiter is the largest gas giant in the outer solar system.",
            metadata={"id": "3"},
        )
        filtered = mmr_filter(
            [(d1, 0.95), (d1_dup, 0.94), (d2, 0.80)],
            k=3,
            lambda_mult=0.7,
            similarity_threshold=0.85,
        )
        ids = [d.metadata["id"] for d, _ in filtered]
        assert ids == ["1", "3"]

    def test_handles_empty_or_zero_k(self) -> None:
        d1 = Document(page_content="text")
        assert mmr_filter([], k=5) == []
        assert mmr_filter([(d1, 1.0)], k=0) == []


# ── Parent-child expansion tests ──────────────────────────────────


class TestParentChildExpansion:
    def test_expands_child_chunks_and_deduplicates_parent(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        text = (
            "# Solar System Architecture\n\n"
            "First subtopic covers rocky inner planets Mercury Venus Earth and Mars. "
            "Second subtopic covers gas giants Jupiter and Saturn with rings. "
            "Third subtopic covers distant ice giants Uranus and Neptune far from the Sun."
        )
        raw_doc = Document(
            page_content=text,
            metadata={"doc_id": "doc_solar", "file_name": "solar.txt", "file_type": "txt"},
        )
        chunks = chunk_documents([raw_doc], settings=Settings(chunk_size=110, chunk_overlap=15))
        children = [c for c in chunks if c.metadata.get("is_parent") == "false"]
        parents = [c for c in chunks if c.metadata.get("is_parent") == "true"]
        assert len(children) >= 2
        assert len(parents) == 1

        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="pc_test",
        )
        chroma.add_documents(chunks)
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        bm25.add_documents(chunks)

        # Pass two child chunks from the same parent
        expanded = expand_parent_chunks(
            [(children[0], 0.9), (children[1], 0.7)],
            chroma_store=chroma,
            bm25_index=bm25,
        )
        assert len(expanded) == 1
        expanded_doc, score = expanded[0]
        assert expanded_doc.metadata["is_parent"] == "true"
        assert "rocky inner planets" in expanded_doc.page_content
        assert "ice giants Uranus and Neptune" in expanded_doc.page_content
        assert score == 0.9

        # Also verify ChromaStore.get_parents_by_ids directly without BM25
        chroma_only = expand_parent_chunks(
            [(children[1], 0.8)],
            chroma_store=chroma,
            bm25_index=None,
        )
        assert len(chroma_only) == 1
        assert chroma_only[0][0].metadata["is_parent"] == "true"


# ── Cross-encoder reranker tests ──────────────────────────────────


class TestReranker:
    def test_local_reranker_sorts_truncates_and_exposes_top_score(self) -> None:
        mock_model = MagicMock()
        mock_model.predict.return_value = [-4.2, 8.7, 2.1, 8.6]
        reranker = LocalCrossEncoderReranker(model=mock_model)

        docs = [
            Document(page_content="Cooking pasta requires boiling water.", metadata={"id": "0"}),
            Document(page_content="Jupiter is the largest planet.", metadata={"id": "1"}),
            Document(page_content="Saturn has prominent icy rings.", metadata={"id": "2"}),
            Document(page_content="Jupiter is the largest planet!", metadata={"id": "3"}),
        ]
        result = reranker.rerank(
            "What is the largest planet?",
            docs,
            top_k=2,
            apply_mmr=True,
            mmr_similarity_threshold=0.85,
        )
        assert isinstance(result, RerankResult)
        assert result.top_score == pytest.approx(8.7)
        # id=3 is near-duplicate of id=1, so id=2 is kept as 2nd diverse chunk
        assert [d.metadata["id"] for d in result.documents] == ["1", "2"]

    def test_rerank_empty_returns_none_top_score(self) -> None:
        reranker = FakeReranker()
        res = reranker.rerank("query", [], top_k=5)
        assert res.documents == []
        assert res.top_score is None

    def test_hosted_api_reranker_parses_response(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import citewise.retrieval.reranker as reranker_mod

        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "results": [
                {"index": 1, "relevance_score": 0.92},
                {"index": 0, "relevance_score": 0.14},
            ]
        }
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.post.return_value = fake_resp
        monkeypatch.setattr(reranker_mod.httpx, "Client", lambda **kwargs: fake_client)

        reranker = HostedAPIReranker(
            provider="cohere",
            api_key="test-key",
            timeout=10,
        )
        docs = [Document(page_content="low"), Document(page_content="high")]
        res = reranker.rerank("query", docs, top_k=2, apply_mmr=False)
        assert res.top_score == pytest.approx(0.92)
        assert res.documents[0].page_content == "high"
        fake_client.post.assert_called_once()

    def test_hosted_api_missing_key_falls_back_gracefully(self) -> None:
        reranker = HostedAPIReranker(provider="cohere", api_key="")
        docs = [Document(page_content="a"), Document(page_content="b")]
        scores = reranker.score_pairs("q", docs)
        assert scores == [0.0, 0.0]

    def test_get_reranker_factory(self) -> None:
        assert isinstance(
            get_reranker(Settings(reranker_provider="local")),
            LocalCrossEncoderReranker,
        )
        assert isinstance(
            get_reranker(Settings(reranker_provider="cohere", reranker_api_key="k")),
            HostedAPIReranker,
        )
        with pytest.raises(ValueError, match="Unknown reranker_provider"):
            get_reranker(Settings(reranker_provider="invalid"))

    def test_hosted_reranker_rejects_unsafe_urls_and_threshold_defaults(self) -> None:
        for bad_url in (
            "http://api.example.com/rerank",
            "https://localhost/rerank",
            "https://127.0.0.1/rerank",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.1/rerank",
            "https://user:pass@api.example.com/rerank",
            "file:///etc/passwd",
        ):
            with pytest.raises(ValueError, match="Hosted reranker URL"):
                HostedAPIReranker(provider="api", api_url=bad_url, api_key="k")

        # Local uses calibrated logit threshold; hosted returns None unless overridden
        assert Settings(reranker_provider="local").effective_rerank_min_score == -6.33
        assert Settings(reranker_provider="cohere").effective_rerank_min_score is None
        assert (
            Settings(reranker_provider="cohere", rerank_min_score=0.25).effective_rerank_min_score
            == 0.25
        )

    def test_hosted_reranker_blocks_dns_rebinding_and_disables_redirects(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import socket

        import citewise.retrieval.reranker as reranker_mod

        def _fake_getaddrinfo_private(host: str, *_args: object, **_kwargs: object) -> list[object]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]

        monkeypatch.setattr(reranker_mod.socket, "getaddrinfo", _fake_getaddrinfo_private)
        with pytest.raises(ValueError, match="Hosted reranker URL"):
            HostedAPIReranker(
                provider="api",
                api_url="https://rebind.example.com/rerank",
                api_key="k",
            )
        # NAT64-wrapped loopback (127.0.0.1) must still be blocked
        with pytest.raises(ValueError, match="Hosted reranker URL"):
            HostedAPIReranker(
                provider="api",
                api_url="https://[64:ff9b::7f00:1]/rerank",
                api_key="k",
            )

        def _fake_getaddrinfo_public(host: str, *_args: object, **_kwargs: object) -> list[object]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

        monkeypatch.setattr(reranker_mod.socket, "getaddrinfo", _fake_getaddrinfo_public)
        captured_kwargs: dict[str, object] = {}
        fake_resp = MagicMock()
        fake_resp.json.return_value = {"results": [{"index": 0, "relevance_score": 0.5}]}
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.post.return_value = fake_resp

        def _capture_client(**kwargs: object) -> MagicMock:
            captured_kwargs.update(kwargs)
            return fake_client

        monkeypatch.setattr(reranker_mod.httpx, "Client", _capture_client)
        reranker = HostedAPIReranker(
            provider="api",
            api_url="https://api.example.com/rerank",
            api_key="k",
        )
        reranker.score_pairs("q", [Document(page_content="doc")])
        assert captured_kwargs.get("follow_redirects") is False

    def test_get_cached_graph_raises_when_reranker_init_fails(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import app.components.resources as res_mod
        import streamlit as st

        st.cache_resource.clear()
        monkeypatch.setattr(
            res_mod,
            "get_cached_reranker",
            lambda *_args, **_kwargs: (None, "reranker boom"),
        )
        monkeypatch.setattr(
            res_mod,
            "get_core_stores",
            lambda *_args, **_kwargs: {
                "registry": MagicMock(),
                "feedback": MagicMock(),
                "bm25": MagicMock(),
                "tabular": MagicMock(),
                "checkpointer": MagicMock(),
            },
        )
        monkeypatch.setattr(res_mod, "get_cached_chroma_store", lambda *_a, **_k: MagicMock())
        monkeypatch.setattr(
            res_mod, "get_cached_llms", lambda *_a, **_k: (MagicMock(), MagicMock())
        )
        with pytest.raises(res_mod.ConfigurationError, match="reranker boom"):
            res_mod.get_cached_graph(
                "google",
                "gemini-2.0-flash",
                "gemini-2.0-flash-lite",
                "google",
                "models/text-embedding-004",
                str(tmp_path / "chroma"),
                str(tmp_path / "bm25.pkl"),
                str(tmp_path / "citewise.db"),
                "http://localhost:11434",
                5,
                False,
                True,
                True,
                True,
                "fp",
                "k",
                "",
                "",
                "",
            )
        st.cache_resource.clear()


# ── Graph wiring tests ────────────────────────────────────────────


class TestGraphRetrievalWiring:
    def test_retrieve_uses_hybrid_reranker_and_parent_child_flags(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        long_text = (
            "# Quantum Biology\n\n"
            "Alpha section discusses avian magnetoreception and cryptochrome radicals. "
            "Beta section mentions enzyme tunneling and photosynthetic coherence."
        )
        other_text = "Cooking recipes include tomato sauce and basil."
        chunks = chunk_documents(
            [
                Document(
                    page_content=long_text,
                    metadata={"doc_id": "d_qb", "file_name": "bio.txt", "file_type": "txt"},
                ),
                Document(
                    page_content=other_text,
                    metadata={"doc_id": "d_cook", "file_name": "cook.txt", "file_type": "txt"},
                ),
            ],
            settings=Settings(chunk_size=100, chunk_overlap=10),
        )
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="wiring_test",
        )
        chroma.add_documents(chunks)
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        bm25.add_documents(chunks)

        reranker = FakeReranker({"cryptochrome": 6.5, "enzyme": 1.2}, default=-8.0)
        settings = Settings(
            use_hybrid=True,
            use_reranker=True,
            use_parent_child=True,
            top_k_candidates=10,
            top_k_final=2,
            rerank_min_score=0.0,
        )
        nodes = GraphNodes(
            chroma_store=chroma,
            bm25_index=bm25,
            reranker=reranker,
            settings=settings,
        )
        update = nodes.retrieve({"standalone_query": "cryptochrome radicals", "trace": []})
        assert update["rerank_top_score"] == pytest.approx(6.5)
        assert len(update["documents"]) >= 1
        # Matched child chunk was expanded to full parent section containing both concepts
        top_doc = update["documents"][0]
        assert top_doc.metadata["is_parent"] == "true"
        assert "enzyme tunneling" in top_doc.page_content
        # Backfill check: 2nd distinct document (cook.txt) fills top_k_final=2
        assert len(update["documents"]) == 2
        assert update["documents"][1].metadata["file_name"] == "cook.txt"

    def test_rerank_min_score_gates_grading_and_routes_to_not_found(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        docs = [
            Document(
                page_content="Mars is a rocky planet.",
                metadata={"doc_id": "d1", "chunk_index": "0", "file_name": "mars.txt"},
            )
        ]
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="gate_test",
        )
        chroma.add_documents(docs)
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        bm25.add_documents(docs)

        reranker = FakeReranker(default=-9.5)
        llm = FakeLLMExtended(
            structured_outputs=[],  # RouteDecision defaults to "documents"; grader must NOT run
            answer_text="Should never generate",
        )
        settings = Settings(
            use_hybrid=True,
            use_reranker=True,
            use_parent_child=False,
            rerank_min_score=-5.0,
            max_retrieval_retries=0,
            web_fallback_enabled=False,
        )
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()

        app = build_graph(
            chroma_store=chroma,
            llm=llm,
            fast_llm=llm,
            checkpointer=saver,
            settings=settings,
            bm25_index=bm25,
            reranker=reranker,
        )
        res = graph_answer("What is the speed of light?", app=app, settings=settings)
        assert res.answer == NOT_FOUND_ANSWER
        assert "not_found" in res.trace
        # Only RouteDecision consumed structured_prompts; grade_documents skipped LLM calls!
        assert len(llm.recorded_structured_prompts) == 1
        conn.close()

    def test_route_after_grading_enforces_rerank_min_score(self) -> None:
        state: GraphState = {
            "relevant_docs": [Document(page_content="x"), Document(page_content="y")],
            "retries": 0,
            "rerank_top_score": -8.0,
        }
        s = Settings(
            min_relevant_docs=1,
            max_retrieval_retries=2,
            rerank_min_score=-5.0,
        )
        assert route_after_grading(state, settings=s) == "rewrite_query"


# ── Evaluation ablation helper tests ──────────────────────────────


class TestAblationEval:
    def test_hit_at_1_and_ablation_runner(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        rows = [
            {"answerable": True, "reciprocal_rank": 1.0},
            {"answerable": True, "reciprocal_rank": 0.5},
            {"answerable": False, "reciprocal_rank": 0.0},
        ]
        assert compute_hit_at_1(rows) == pytest.approx(0.5)

        md = format_ablation_markdown(
            [
                {
                    "stage": "baseline",
                    "label": "1. Baseline",
                    "metrics": {
                        "hit_at_1": 0.5,
                        "hit_rate_at_k": 1.0,
                        "mrr": 0.75,
                        "prose_hit_at_1": 0.5,
                        "unanswerable_accuracy": 0.0,
                        "correctness": {"CORRECT": 0.0},
                        "mean_latency_s": 0.01,
                    },
                }
            ]
        )
        assert "| 1. Baseline |" in md

        # Smoke test run_ablation on temp golden set & stores
        docs = [
            Document(
                page_content="Jupiter is the largest planet in the Solar System.",
                metadata={"doc_id": "d1", "chunk_index": "0", "file_name": "planets.txt"},
            )
        ]
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="eval_test",
        )
        chroma.add_documents(docs)
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        bm25.add_documents(docs)

        golden_file = tmp_path / "golden.jsonl"
        golden_file.write_text(
            '{"question": "What is the largest planet?", "expected_answer": "Jupiter", '
            '"source_file": "planets.txt", "answerable": true, "type": "prose"}\n'
            '{"question": "What is the speed of light?", "expected_answer": "unanswerable", '
            '"source_file": null, "answerable": false, "type": "prose"}\n',
            encoding="utf-8",
        )
        reranker = FakeReranker({"Jupiter": 5.0}, default=-10.0)
        dry_llm = _AblationDryRunLLM()
        out_dir = tmp_path / "results"
        summary = run_ablation(
            chroma=chroma,
            bm25=bm25,
            llm=dry_llm,
            fast_llm=dry_llm,
            reranker=reranker,
            settings=Settings(top_k_candidates=5, top_k_final=5, min_relevant_docs=1),
            golden_path=golden_file,
            output_dir=out_dir,
            use_judge=False,
            dry_run=True,
        )
        assert len(summary["stages"]) == 5
        assert (out_dir / "ablation_latest.md").exists()
