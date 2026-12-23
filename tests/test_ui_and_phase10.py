"""Tests for Phase 10: Streamlit UI, feedback store, doc filter, and upload insights."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.sqlite import SqliteSaver
from streamlit.testing.v1 import AppTest

from citewise.config import Settings
from citewise.feedback import FeedbackStore
from citewise.graph.builder import build_graph, graph_answer
from citewise.graph.nodes import DocumentGrade, RouteDecision, TabularSQLQuery, VerifyResult
from citewise.ingestion.indexer import Indexer
from citewise.ingestion.loaders import _make_doc_id, load_file
from citewise.ingestion.registry import DocumentRegistry
from citewise.ingestion.summarizer import DocumentInsights, generate_document_insights
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.tabular import TabularEngine
from citewise.retrieval.vector_store import ChromaStore
from citewise.schemas import AnswerResult, Citation, confidence_label
from tests.test_graph_routing import FakeLLMExtended, FakeWebClient
from tests.test_tabular import SequencedTabularLLM

SAMPLES_DIR = Path("data/samples")
APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


# ── FeedbackStore (SQLite) tests ──────────────────────────────────


class TestFeedbackStore:
    def test_save_upsert_and_list_feedback(self, tmp_path: Path) -> None:
        db_path = tmp_path / "feedback.db"
        store = FeedbackStore(db_path=db_path)
        try:
            saved = store.save_feedback(
                message_id="msg-1",
                thread_id="thread-42",
                question="What is Jupiter?",
                answer="Jupiter is the largest planet [1].",
                trace=["condense_question", "route_question", "retrieve", "generate"],
                rating="up",
            )
            assert saved.rating == "up"
            fetched = store.get_feedback("msg-1")
            assert fetched is not None
            assert fetched.question == "What is Jupiter?"
            assert fetched.trace == ["condense_question", "route_question", "retrieve", "generate"]

            # Toggling thumbs-down updates the same message record
            store.save_feedback(
                message_id="msg-1",
                thread_id="thread-42",
                question="What is Jupiter?",
                answer="Jupiter is the largest planet [1].",
                trace=["condense_question", "route_question", "retrieve", "generate"],
                rating="down",
            )
            updated = store.get_feedback("msg-1")
            assert updated is not None
            assert updated.rating == "down"
            assert len(store.list_feedback()) == 1
        finally:
            store.close()


# ── Confidence label, telemetry & Citation tests ──────────────────


class TestTelemetryAndConfidence:
    def test_confidence_label_thresholds(self) -> None:
        assert confidence_label(0.9) == "High"
        assert confidence_label(0.7) == "High"
        assert confidence_label(0.55) == "Medium"
        assert confidence_label(0.4) == "Medium"
        assert confidence_label(0.2) == "Low"
        assert confidence_label(0.0) == "Low"

    def test_graph_answer_returns_full_telemetry_and_exact_chunk(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        long_chunk = "Mars is the fourth planet from the Sun. " * 10
        docs = [
            Document(
                page_content=long_chunk.strip(),
                metadata={
                    "doc_id": "doc_mars",
                    "chunk_index": "0",
                    "file_name": "planets.pdf",
                    "page": "2",
                },
            )
        ]
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="telemetry_test",
        )
        chroma.add_documents(docs)
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        bm25.add_documents(docs)

        llm = FakeLLMExtended(
            structured_outputs=[
                RouteDecision(route="documents"),
                DocumentGrade(relevant=True, reason="contains answer"),
                VerifyResult(grounded=True, addresses_question=True, reason="ok"),
            ],
            answer_text="Mars is the fourth planet from the Sun [1].",
        )
        settings = Settings(
            min_relevant_docs=1,
            top_k_candidates=5,
            top_k_final=5,
            use_reranker=False,
            max_retrieval_retries=0,
        )
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        app = build_graph(
            chroma_store=chroma,
            bm25_index=bm25,
            llm=llm,
            fast_llm=llm,
            checkpointer=saver,
            settings=settings,
        )
        res = graph_answer("What is Mars?", app=app, settings=settings)
        assert res.route == "documents"
        assert res.retrieved_count == 1
        assert res.passed_count == 1
        assert res.retries == 0
        assert res.generation_retries == 0
        assert confidence_label(res.confidence) == "High"
        assert res.citations[0].chunk_text == long_chunk.strip()
        assert len(res.citations[0].snippet) <= 300
        conn.close()


# ── Document Filter & Re-index tests ──────────────────────────────


class TestDocumentFilterAndReindex:
    def test_doc_filter_restricts_vector_bm25_and_tabular_results(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        file_a = tmp_path / "alpha.txt"
        file_a.write_text("Alpha planet is Mercury with zero moons.", encoding="utf-8")
        file_b = tmp_path / "beta.txt"
        file_b.write_text("Beta planet is Saturn with 146 moons.", encoding="utf-8")

        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="filter_test",
        )
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        reg = DocumentRegistry(db_path=tmp_path / "reg.db")
        indexer = Indexer(chroma, bm25, reg)

        indexer.index_file(file_a)
        indexer.index_file(file_b)

        records = reg.list_all()
        rec_a = next(r for r in records if r.file_name == "alpha.txt")
        assert rec_a.source_path == str(file_a.resolve())

        # Forced re-index replaces cleanly even when hash is unchanged
        assert indexer.index_file(file_a, force=True) >= 1

        llm = FakeLLMExtended(
            structured_outputs=[
                RouteDecision(route="documents"),
                DocumentGrade(relevant=True, reason="ok"),
                VerifyResult(grounded=True, addresses_question=True, reason="ok"),
            ],
            answer_text="Mercury has zero moons [1].",
        )
        settings = Settings(
            min_relevant_docs=1,
            top_k_candidates=5,
            top_k_final=5,
            use_reranker=False,
            max_retrieval_retries=0,
        )
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        app = build_graph(
            chroma_store=chroma,
            bm25_index=bm25,
            llm=llm,
            fast_llm=llm,
            checkpointer=saver,
            settings=settings,
            registry=reg,
        )
        res = graph_answer(
            "Tell me about moons",
            app=app,
            settings=settings,
            doc_filter=[rec_a.doc_id],
        )
        assert len(res.citations) == 1
        assert res.citations[0].source_file == "alpha.txt"

        # Verify tabular filter restricts DuckDB tables cleanly too
        csv_p = tmp_path / "planets.csv"
        csv_p.write_bytes((SAMPLES_DIR / "planets.csv").read_bytes())
        xlsx_p = tmp_path / "world_data.xlsx"
        xlsx_p.write_bytes((SAMPLES_DIR / "world_data.xlsx").read_bytes())
        indexer.index_file(csv_p)
        indexer.index_file(xlsx_p)
        rec_csv = next(r for r in reg.list_all() if r.file_name == "planets.csv")

        engine = TabularEngine()
        engine.sync_from_stores(
            chroma_store=chroma, bm25_index=bm25, registry=reg, doc_ids=[rec_csv.doc_id]
        )
        assert engine.table_names == ["planets"]

        engine.close()
        conn.close()
        reg.close()


# ── Post-upload summary & 3 suggested questions tests ─────────────


class TestDocumentInsights:
    def test_llm_structured_summary_and_3_questions(self) -> None:
        docs = load_file(SAMPLES_DIR / "sample.txt")
        fake_llm = FakeLLMExtended(
            structured_outputs=[
                DocumentInsights(
                    file_name="sample.txt",
                    summary="Covers Python's creator Guido van Rossum and core paradigms.",
                    suggested_questions=[
                        "Who created Python?",
                        "When was Python released?",
                        "Who wrote the Zen of Python?",
                    ],
                )
            ]
        )
        insights = generate_document_insights(docs, "sample.txt", llm=fake_llm)
        assert "Guido" in insights.summary
        assert len(insights.suggested_questions) == 3
        prompt_str = str(fake_llm.recorded_structured_prompts[0])
        assert "<DOCUMENT_CONTEXT>" in prompt_str

    def test_offline_fallbacks_for_prose_and_tabular(self) -> None:
        txt_docs = load_file(SAMPLES_DIR / "sample.txt")
        prose = generate_document_insights(txt_docs, "sample.txt", llm=None)
        assert prose.summary
        assert len(prose.suggested_questions) == 3

        csv_docs = load_file(SAMPLES_DIR / "planets.csv")
        tab = generate_document_insights(csv_docs, "planets.csv", llm=None)
        assert "planets" in tab.summary
        assert len(tab.suggested_questions) == 3


# ── Streamlit AppTest end-to-end UI tests ─────────────────────────


class TestStreamlitUI:
    def _configure_temp_env(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
        db_path = tmp_path / "citewise.db"
        monkeypatch.setenv("GOOGLE_API_KEY", "")
        monkeypatch.setenv("OPENAI_API_KEY", "")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "")
        monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
        monkeypatch.setenv("BM25_INDEX_PATH", str(tmp_path / "bm25.pkl"))
        monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
        monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
        monkeypatch.setenv("USE_RERANKER", "false")
        return db_path

    def test_app_boots_cleanly_without_api_keys_and_has_ui_defaults(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import streamlit as st

        st.cache_resource.clear()
        self._configure_temp_env(monkeypatch, tmp_path)

        at = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at.run()

        assert not at.exception
        # Web search fallback toggle MUST default to False
        toggles = [t for t in at.sidebar.toggle if "Web search fallback" in t.label]
        assert len(toggles) == 1
        assert toggles[0].value is False

        # Friendly missing credential banner appears cleanly without crashing
        assert any("API key" in w.value for w in at.sidebar.warning)

        # Submitting a chat question without keys shows a friendly error, no exception
        at.chat_input[0].set_value("Hello").run()
        assert not at.exception
        assert any("API key" in err.value for err in at.error)

        # Regression: assistant error replies persist across subsequent questions and reruns
        at.chat_input[0].set_value("Second question").run()
        assert not at.exception
        api_errors = [err.value for err in at.error if "API key" in err.value]
        assert len(api_errors) == 2

        web_toggle = next(t for t in at.sidebar.toggle if "Web search fallback" in t.label)
        web_toggle.set_value(True).run()
        assert not at.exception
        assert len([err.value for err in at.error if "API key" in err.value]) == 2

        # Persisted error replies are excluded from chat_history pairs passed to condense_question
        from app.components.chat import _chat_history_pairs

        assert _chat_history_pairs(at.session_state["messages"]) == []

    def test_delete_without_api_key_pluralization_and_local_upload_validation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fake_embeddings: Embeddings,
    ) -> None:
        import streamlit as st
        from app.components.sidebar import _format_chunk_count, _validate_upload_locally

        # Regression: singular vs plural chunk counts
        assert _format_chunk_count(0) == "0 chunks"
        assert _format_chunk_count(1) == "1 chunk"
        assert _format_chunk_count(3) == "3 chunks"

        # Regression: local upload validation runs without any API key
        docs_bad_ext, err_bad_ext = _validate_upload_locally("invalid.mp3", b"ID3dummy")
        assert docs_bad_ext is None
        assert err_bad_ext is not None
        assert "Unsupported file type '.mp3'" in err_bad_ext
        assert "PDF" in err_bad_ext and "XLSX" in err_bad_ext

        docs_empty, err_empty = _validate_upload_locally("empty.txt", b"")
        assert docs_empty is None
        assert err_empty is not None
        assert "empty (0 bytes)" in err_empty

        docs_blank, err_blank = _validate_upload_locally("blank.txt", b"   \n\t  ")
        assert docs_blank is None
        assert err_blank is not None
        assert "empty" in err_blank.lower()

        docs_ok, err_ok = _validate_upload_locally("ok.txt", b"Mercury is a planet.")
        assert err_ok is None
        assert docs_ok is not None and len(docs_ok) == 1

        # Regression: deleting an indexed doc works WITHOUT GOOGLE_API_KEY
        st.cache_resource.clear()
        db_path = self._configure_temp_env(monkeypatch, tmp_path)
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="citewise",
        )
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        reg = DocumentRegistry(db_path=db_path)
        indexer = Indexer(chroma, bm25, reg)
        indexer.index_file(SAMPLES_DIR / "planets.csv")
        indexer.index_file(SAMPLES_DIR / "sample.txt")

        txt_record = next(r for r in reg.list_all() if r.file_name == "sample.txt")

        at = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at.run()
        assert not at.exception

        sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
        assert "1 chunk" in sidebar_md
        assert "1 chunks" not in sidebar_md
        assert "3 chunks" in sidebar_md

        del_btn = next(b for b in at.sidebar.button if b.key == f"delete_{txt_record.doc_id}")
        del_btn.click().run()
        assert not at.exception
        assert not at.sidebar.error
        assert any("Deleted sample.txt" in s.value for s in at.sidebar.success)

        updated_sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
        assert "sample.txt" not in updated_sidebar_md
        assert "planets.csv" in updated_sidebar_md

        # Delete removes uploaded copies inside upload_dir without touching external files
        upload_dir = tmp_path / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        uploaded_copy = upload_dir / "temp_doc.txt"
        uploaded_copy.write_text("Temporary uploaded file.", encoding="utf-8")
        indexer.index_file(uploaded_copy)
        up_record = next(r for r in reg.list_all() if r.file_name == "temp_doc.txt")
        at.run()
        del_up_btn = next(b for b in at.sidebar.button if b.key == f"delete_{up_record.doc_id}")
        del_up_btn.click().run()
        assert not uploaded_copy.exists()
        assert (SAMPLES_DIR / "sample.txt").exists()

        st.cache_resource.clear()
        reg.close()

    def test_full_chat_flow_citations_web_tabular_trace_and_feedback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fake_embeddings: Embeddings,
    ) -> None:
        import app.components.resources as res_mod
        import streamlit as st

        from citewise.graph import nodes as nodes_mod

        st.cache_resource.clear()
        db_path = self._configure_temp_env(monkeypatch, tmp_path)

        # Pre-populate Chroma, BM25, Registry with sample files using FakeEmbeddings
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="ui_test",
        )
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        reg = DocumentRegistry(db_path=db_path)
        indexer = Indexer(chroma, bm25, reg)
        indexer.index_file(SAMPLES_DIR / "sample.pdf")
        indexer.index_file(SAMPLES_DIR / "planets.csv")

        engine = TabularEngine()
        engine.load_file(SAMPLES_DIR / "planets.csv")

        # Patch resource getters to use offline test doubles inside the live Streamlit app
        monkeypatch.setattr(res_mod, "resolve_optional_chroma", lambda s: (chroma, None))
        monkeypatch.setattr(
            nodes_mod,
            "get_web_client",
            lambda s=None: FakeWebClient(),
        )

        # Prepare queued scenario responses across 3 turns:
        # Turn 1: in-document question
        # Turn 2: out-of-document question -> web fallback ON
        # Turn 3: tabular question -> DuckDB planets.csv
        doc_llm = FakeLLMExtended(
            structured_outputs=[
                RouteDecision(route="documents"),
                DocumentGrade(relevant=True, reason="ok"),
                DocumentGrade(relevant=True, reason="ok"),
                DocumentGrade(relevant=True, reason="ok"),
                VerifyResult(grounded=True, addresses_question=True, reason="ok"),
            ],
            answer_text="Jupiter is the largest planet in the Solar System [1].",
        )
        web_llm = FakeLLMExtended(
            structured_outputs=[
                RouteDecision(route="documents"),
                DocumentGrade(relevant=False, reason="off topic"),
                DocumentGrade(relevant=False, reason="off topic"),
                DocumentGrade(relevant=False, reason="off topic"),
                VerifyResult(grounded=True, addresses_question=True, reason="ok"),
            ],
            answer_text="Quantum computing uses qubits [1].",
        )
        tab_llm = SequencedTabularLLM(
            sql_plans=[
                TabularSQLQuery(
                    answerable=True,
                    sql="SELECT name, moons FROM planets WHERE LOWER(name) = 'saturn' LIMIT 5",
                    tables_used=["planets"],
                    columns_used=["name", "moons"],
                )
            ],
            explanations=["Saturn has 146 moons [1]."],
        )
        queued_llms: list[Any] = [doc_llm, web_llm, tab_llm]

        def _fake_resolve_graph(settings: Settings) -> Any:
            active_llm = queued_llms.pop(0)
            s = settings.model_copy(
                update={
                    "min_relevant_docs": 1,
                    "max_retrieval_retries": 0,
                    "use_reranker": False,
                }
            )
            stores = res_mod.get_core_stores(str(s.bm25_index_path), str(s.sqlite_db_path))
            return build_graph(
                chroma_store=chroma,
                bm25_index=bm25,
                llm=active_llm,
                fast_llm=active_llm,
                checkpointer=stores["checkpointer"],
                settings=s,
                tabular_engine=engine,
                registry=reg,
            )

        monkeypatch.setattr(res_mod, "resolve_compiled_graph", _fake_resolve_graph)
        import app.components.chat as chat_mod

        monkeypatch.setattr(chat_mod, "resolve_compiled_graph", _fake_resolve_graph)

        at = AppTest.from_file(str(APP_PATH), default_timeout=20)
        # Seed upload insights to test summary & clickable suggested question rendering
        at.session_state["upload_insights"] = [
            {
                "file_name": "sample.pdf",
                "chunk_count": 3,
                "summary": "Overview of planets in our Solar System.",
                "suggested_questions": [
                    "What is the largest planet in the Solar System?",
                    "Which planet is closest to the Sun?",
                    "Why is Mars called the Red Planet?",
                ],
            }
        ]
        at.run()
        assert not at.exception

        # 1. Verify sidebar lists both indexed documents with Re-index and Delete buttons
        sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
        assert "sample.pdf" in sidebar_md
        assert "planets.csv" in sidebar_md

        # 2. Click suggested question button -> triggers Turn 1 (in-document QA)
        suggest_btn = next(b for b in at.button if "What is the largest planet" in b.label)
        suggest_btn.click().run()
        assert not at.exception
        # Expanders rendered: summary, citation chip, "How CiteWise answered"
        expander_labels = [e.label for e in at.expander]
        assert any("sample.pdf" in lbl for lbl in expander_labels)
        assert "How CiteWise answered" in expander_labels

        # Click Thumbs Up on Turn 1 and verify SQLite feedback table persisted it
        fb_up_btn = next(b for b in at.button if b.key and b.key.startswith("fb_up_"))
        fb_up_btn.click().run()
        assert not at.exception
        fb_store = FeedbackStore(db_path=db_path)
        saved_records = fb_store.list_feedback()
        assert len(saved_records) == 1
        assert saved_records[0].rating == "up"
        assert "Jupiter" in saved_records[0].answer
        assert "retrieve" in saved_records[0].trace
        fb_store.close()

        # 3. Enable Web search fallback toggle & ask out-of-document question -> Turn 2
        web_toggle = next(t for t in at.sidebar.toggle if "Web search fallback" in t.label)
        web_toggle.set_value(True).run()
        at.chat_input[0].set_value("Explain quantum computing qubits").run()
        assert not at.exception
        assert any(
            "Not found in your documents; this answer uses web results" in w.value
            for w in at.warning
        )
        assert any("[1] Web ·" in e.label for e in at.expander)

        # 4. Ask tabular question -> Turn 3 (DuckDB citation + trace)
        at.chat_input[0].set_value("How many moons does Saturn have?").run()
        assert not at.exception
        assert any("table planets" in e.label for e in at.expander)
        code_blocks = [c.value for c in at.code]
        assert any("SELECT name, moons FROM planets" in c for c in code_blocks)

        st.cache_resource.clear()
        engine.close()
        reg.close()
        # Note: thread_id persists across reruns cleanly
        assert at.session_state["thread_id"]
        # Validate AnswerResult telemetry model compatibility explicitly
        sample_res = AnswerResult(
            question="q",
            answer="a",
            citations=[Citation(source_file="f.txt", snippet="s", chunk_text="full chunk")],
            confidence=0.85,
            route="documents",
            retrieved_count=3,
            passed_count=2,
            retries=1,
            generation_retries=0,
            trace=["condense_question", "route_question", "retrieve"],
        )
        assert sample_res.retrieved_count == 3

    def test_citation_remapping_url_sanitization_upload_collisions_and_atomic_reindex(
        self,
        tmp_path: Path,
        fake_embeddings: Embeddings,
    ) -> None:
        from app.components.chat import _escape_md_label, _safe_http_url
        from app.components.resources import format_chunk_count
        from app.components.sidebar import _safe_upload_path

        from citewise.graph.nodes import _normalize_citations

        # Out-of-order + hallucinated [99] citation remapping keeps answer & chips aligned
        # while preserving [0] and year-sized markers like [2024].
        d1 = Document(page_content="First chunk", metadata={"file_name": "a.txt"})
        d2 = Document(page_content="Second chunk", metadata={"file_name": "b.txt"})
        norm_text, cits, cited_docs = _normalize_citations(
            "Fact from B [2] and A [1], array[0], year [2024], and bogus [99].", [d1, d2]
        )
        assert norm_text == "Fact from B [1] and A [2], array[0], year [2024], and bogus."
        assert [c.source_file for c in cits] == ["b.txt", "a.txt"]
        assert [d.metadata["file_name"] for d in cited_docs] == ["b.txt", "a.txt"]

        # URL sanitization blocks unsafe schemes and escapes markdown delimiters
        assert _safe_http_url("javascript:alert(1)") is None
        assert _safe_http_url("data:text/html,<script>") is None
        evil_url = "https://example.com/[click](javascript:alert(1))"
        safe = _safe_http_url(evil_url)
        assert safe is not None and safe.startswith("https://example.com/")
        assert " " not in safe and "[" not in safe and "]" not in safe
        assert "(" not in safe and ")" not in safe
        escaped_lbl = _escape_md_label(evil_url)
        assert r"\[click\]\(javascript:alert\(1\)\)" in escaped_lbl

        # Upload path collision safety preserves distinct files with same name
        up_dir = tmp_path / "uploads"
        p1 = _safe_upload_path(up_dir, "report.txt", b"version one")
        p1.write_bytes(b"version one")
        p_same = _safe_upload_path(up_dir, "report.txt", b"version one")
        p_diff = _safe_upload_path(up_dir, "report.txt", b"version two")
        assert p_same == p1
        assert p_diff != p1

        # Shared singular/plural helper
        assert format_chunk_count(1) == "1 chunk"
        assert format_chunk_count(2) == "2 chunks"

        # Atomic re-index preserves old chunks if embedding raises mid-reindex
        f_path = tmp_path / "atomic.txt"
        f_path.write_text("Original important content.", encoding="utf-8")
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="atomic_test",
        )
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        reg = DocumentRegistry(db_path=tmp_path / "reg.db")
        indexer = Indexer(chroma, bm25, reg)
        count1 = indexer.index_file(f_path)
        assert count1 == 1
        assert chroma.count() == 1
        assert bm25.count() == 1

        orig_embed = fake_embeddings.embed_documents

        def _boom(_texts: list[str]) -> list[list[float]]:
            raise RuntimeError("embedding quota exceeded")

        fake_embeddings.embed_documents = _boom  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="embedding quota exceeded"):
                indexer.index_file(f_path, force=True)
            assert chroma.count() == 1
            assert bm25.count() == 1
            rec = reg.get(_make_doc_id(f_path.resolve()))
            assert rec is not None and rec.status.value == "indexed"
        finally:
            fake_embeddings.embed_documents = orig_embed  # type: ignore[method-assign]
            reg.close()

    def test_verify_aligns_remapped_citations_and_metrics_are_accurate(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        from citewise.graph.nodes import GraphNodes

        d1 = Document(
            page_content="Alpha unique fact.",
            metadata={"doc_id": "d1", "chunk_index": "0", "file_name": "a.txt"},
        )
        d2 = Document(
            page_content="Beta unique fact.",
            metadata={"doc_id": "d2", "chunk_index": "0", "file_name": "b.txt"},
        )
        d3 = Document(
            page_content="Gamma unique fact.",
            metadata={"doc_id": "d3", "chunk_index": "0", "file_name": "c.txt"},
        )
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="verify_align_test",
        )
        chroma.add_documents([d1, d2, d3])
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        bm25.add_documents([d1, d2, d3])

        # Verify retrieve() reports pre-truncation candidate count
        settings = Settings(
            top_k_candidates=3,
            top_k_final=1,
            use_reranker=False,
            use_parent_child=False,
            tabular_max_rows=2,
            tabular_max_retries=1,
        )
        llm = FakeLLMExtended(
            structured_outputs=[VerifyResult(grounded=True, addresses_question=True, reason="ok")],
            answer_text="Beta is first [2] and Alpha is second [1].",
        )
        nodes = GraphNodes(chroma_store=chroma, bm25_index=bm25, llm=llm, settings=settings)
        ret = nodes.retrieve({"standalone_query": "unique fact", "trace": []})
        assert ret["retrieved_count"] == 3
        assert len(ret["documents"]) == 1

        # Verify generate() stores cited_docs ordered to match remapped [1]/[2] for verify_answer
        gen = nodes.generate(
            {
                "question": "facts?",
                "standalone_query": "facts?",
                "relevant_docs": [d1, d2],
                "trace": [],
            }
        )
        assert gen["answer"] == "Beta is first [1] and Alpha is second [2]."
        assert [d.metadata["file_name"] for d in gen["cited_docs"]] == ["b.txt", "a.txt"]

        nodes.verify_answer(
            {
                "question": "facts?",
                "standalone_query": "facts?",
                "relevant_docs": [d1, d2],
                "cited_docs": gen["cited_docs"],
                "answer": gen["answer"],
                "trace": [],
            }
        )
        verify_prompt = str(llm.recorded_structured_prompts[0])
        assert "[1] (source: b.txt)" in verify_prompt
        assert "[2] (source: a.txt)" in verify_prompt

        # Tabular SQL retry increments retries and scales confidence (0.85 retry, 0.75 LIMIT cap)
        engine = TabularEngine(settings=settings)
        engine.load_file(SAMPLES_DIR / "planets.csv")
        try:
            retry_llm = SequencedTabularLLM(
                sql_plans=[
                    TabularSQLQuery(
                        answerable=True,
                        sql="SELECT missing_col FROM planets LIMIT 1",
                        tables_used=["planets"],
                        columns_used=["missing_col"],
                    ),
                    TabularSQLQuery(
                        answerable=True,
                        sql="SELECT name FROM planets LIMIT 1",
                        tables_used=["planets"],
                        columns_used=["name"],
                    ),
                ],
                explanations=["Mercury [1]."],
            )
            tab_nodes = GraphNodes(llm=retry_llm, tabular_engine=engine, settings=settings)
            out_retry = tab_nodes.tabular_query({"question": "one planet", "trace": []})
            assert out_retry["retries"] == 1
            assert out_retry["confidence"] == 0.85

            cap_llm = SequencedTabularLLM(
                sql_plans=[
                    TabularSQLQuery(
                        answerable=True,
                        sql="SELECT name FROM planets LIMIT 2",
                        tables_used=["planets"],
                        columns_used=["name"],
                    )
                ],
                explanations=["Mercury and Venus [1]."],
            )
            cap_nodes = GraphNodes(llm=cap_llm, tabular_engine=engine, settings=settings)
            out_cap = cap_nodes.tabular_query({"question": "two planets", "trace": []})
            assert out_cap["retries"] == 0
            assert out_cap["confidence"] == 0.75
        finally:
            engine.close()

    def test_upload_collision_display_name_and_reindex_button(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fake_embeddings: Embeddings,
    ) -> None:
        import app.components.resources as res_mod
        import app.components.sidebar as sidebar_mod
        import streamlit as st

        class _FakeUploadedFile:
            def __init__(self, name: str, data: bytes) -> None:
                self.name = name
                self._data = data

            def getvalue(self) -> bytes:
                return self._data

        st.cache_resource.clear()
        db_path = self._configure_temp_env(monkeypatch, tmp_path)
        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="collision_ui_test",
        )
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        reg = DocumentRegistry(db_path=db_path)
        engine = TabularEngine()
        settings = Settings(
            chroma_dir=tmp_path / "chroma",
            bm25_index_path=tmp_path / "bm25.pkl",
            sqlite_db_path=db_path,
            upload_dir=tmp_path / "uploads",
            use_reranker=False,
        )
        monkeypatch.setattr(sidebar_mod, "resolve_optional_chroma", lambda _s: (chroma, None))
        monkeypatch.setattr(res_mod, "resolve_optional_chroma", lambda _s: (chroma, None))
        monkeypatch.setattr(sidebar_mod, "resolve_optional_llm", lambda _s: (None, "offline"))

        class _NoopProgress:
            def progress(self, *_args: object, **_kwargs: object) -> None:
                pass

            def empty(self) -> None:
                pass

        class _NoopSidebar:
            def progress(self, *_args: object, **_kwargs: object) -> _NoopProgress:
                return _NoopProgress()

            def success(self, *_args: object, **_kwargs: object) -> None:
                pass

            def error(self, *_args: object, **_kwargs: object) -> None:
                pass

        # Upload two distinct files sharing the name 'report.txt'
        fake_state: dict[str, Any] = {}
        with monkeypatch.context() as mp:
            mp.setattr(sidebar_mod.st, "session_state", fake_state)
            mp.setattr(sidebar_mod.st, "sidebar", _NoopSidebar())

            sidebar_mod._process_uploads(
                [_FakeUploadedFile("report.txt", b"Version one of the report.")],
                settings=settings,
                registry=reg,
                bm25=bm25,
                tabular=engine,
            )
            sidebar_mod._process_uploads(
                [
                    _FakeUploadedFile("report.txt", b"Version one of the report."),
                    _FakeUploadedFile("report.txt", b"Version two with different bytes."),
                ],
                settings=settings,
                registry=reg,
                bm25=bm25,
                tabular=engine,
            )
        insights = fake_state["upload_insights"]
        assert len(insights) == 2
        assert len({i["doc_id"] for i in insights}) == 2
        assert all(i["display_name"] == "report.txt" for i in insights)

        recs = reg.list_all()
        assert len(recs) == 2
        assert all(r.display_name == "report.txt" for r in recs)
        # At least one stored file_name got a collision hash suffix while display_name stays clean
        assert any(r.file_name != "report.txt" for r in recs)

        # Render in AppTest and click Re-index on one document
        st.cache_resource.clear()
        at = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at.run()
        assert not at.exception
        sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
        assert "report.txt" in sidebar_md
        collided_name = next(r.file_name for r in recs if r.file_name != "report.txt")
        assert collided_name not in sidebar_md

        reindex_btn = next(b for b in at.sidebar.button if b.key == f"reindex_{recs[0].doc_id}")
        reindex_btn.click().run()
        assert not at.exception
        assert any("Re-indexed report.txt" in s.value for s in at.sidebar.success)

        st.cache_resource.clear()
        engine.close()
        reg.close()
