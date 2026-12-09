"""Tests for the CiteWise LangGraph workflow."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import Field

from citewise.config import Settings
from citewise.graph.builder import build_graph, graph_answer
from citewise.graph.edges import route_after_grading
from citewise.graph.nodes import DocumentGrade, GraphNodes
from citewise.graph.prompts import NOT_FOUND_ANSWER
from citewise.graph.state import GraphState
from citewise.retrieval.vector_store import ChromaStore

# ── Test doubles ──────────────────────────────────────────────────


class FakeLLM(BaseChatModel):
    """Configurable fake LLM for unit tests without network calls."""

    relevant_flags: list[bool] = Field(default_factory=list)
    answer_text: str = Field(default="This is a grounded answer with [1] citation.")

    def __init__(
        self,
        relevant_flags: list[bool] | None = None,
        answer_text: str = "This is a grounded answer with [1] citation.",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.relevant_flags = relevant_flags if relevant_flags is not None else [True]
        self.answer_text = answer_text
        self._grade_idx = 0

    @property
    def _llm_type(self) -> str:
        return "fake_chat_model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.answer_text))]
        )

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        flags = self.relevant_flags
        parent = self

        class _StructuredRunner:
            def invoke(self, messages: Any) -> Any:
                from citewise.graph.nodes import RouteDecision, VerifyResult

                if schema is RouteDecision:
                    return RouteDecision(route="documents")
                if schema is VerifyResult:
                    return VerifyResult(
                        grounded=True, addresses_question=True, reason="ok"
                    )
                idx = parent._grade_idx
                flag = flags[idx % len(flags)] if flags else True
                parent._grade_idx += 1
                return DocumentGrade(relevant=flag, reason="test evaluation")

        return _StructuredRunner()


# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture()
def sample_docs() -> list[Document]:
    return [
        Document(
            page_content="Mercury is the closest planet to the Sun.",
            metadata={"doc_id": "d1", "chunk_index": "0", "file_name": "sample.pdf", "page": "1"},
        ),
        Document(
            page_content="Venus has the hottest surface temperature.",
            metadata={"doc_id": "d1", "chunk_index": "1", "file_name": "sample.pdf", "page": "2"},
        ),
        Document(
            page_content="Unrelated text about cooking pasta.",
            metadata={"doc_id": "d2", "chunk_index": "0", "file_name": "other.txt"},
        ),
    ]


@pytest.fixture()
def populated_store(
    tmp_path: Path,
    fake_embeddings: Embeddings,
    sample_docs: list[Document],
) -> ChromaStore:
    store = ChromaStore(
        embedding_fn=fake_embeddings,
        chroma_dir=tmp_path / "chroma",
        collection_name="test_graph",
    )
    store.add_documents(sample_docs)
    return store


# ── Tests for routing logic ───────────────────────────────────────


class TestRoutingLogic:
    """Test conditional edge route_after_grading."""

    def test_routes_to_generate_when_enough_relevant(self) -> None:
        state: GraphState = {
            "relevant_docs": [
                Document(page_content="doc1"),
                Document(page_content="doc2"),
            ],
            "retries": 0,
        }
        settings = Settings(
            min_relevant_docs=2, max_retrieval_retries=2, web_fallback_enabled=True
        )
        target = route_after_grading(state, settings=settings)
        assert target == "generate"

    def test_routes_to_rewrite_when_insufficient_and_retries_remain(self) -> None:
        state: GraphState = {"relevant_docs": [Document(page_content="doc1")], "retries": 0}
        settings = Settings(
            min_relevant_docs=2, max_retrieval_retries=2, web_fallback_enabled=True
        )
        target = route_after_grading(state, settings=settings)
        assert target == "rewrite_query"

    def test_routes_to_not_found_when_insufficient(self) -> None:
        state: GraphState = {"relevant_docs": [Document(page_content="doc1")], "retries": 2}
        settings = Settings(
            min_relevant_docs=2, max_retrieval_retries=2, web_fallback_enabled=False
        )
        target = route_after_grading(state, settings=settings)
        assert target == "not_found"

    def test_routes_to_not_found_when_empty(self) -> None:
        state: GraphState = {"relevant_docs": [], "retries": 2}
        settings = Settings(
            min_relevant_docs=1, max_retrieval_retries=2, web_fallback_enabled=False
        )
        target = route_after_grading(state, settings=settings)
        assert target == "not_found"

    def test_routes_to_web_search_when_retries_exhausted_and_web_on(self) -> None:
        state: GraphState = {"relevant_docs": [], "retries": 2}
        settings = Settings(
            min_relevant_docs=1, max_retrieval_retries=2, web_fallback_enabled=True
        )
        target = route_after_grading(state, settings=settings)
        assert target == "web_search"


# ── Tests for node functions ──────────────────────────────────────


class TestNodeFunctions:
    """Test individual node functions in GraphNodes."""

    def test_retrieve_node(self, populated_store: ChromaStore) -> None:
        settings = Settings(top_k_candidates=2)
        nodes = GraphNodes(chroma_store=populated_store, settings=settings)
        state: GraphState = {"question": "planet Sun", "trace": []}

        update = nodes.retrieve(state)
        assert "documents" in update
        assert len(update["documents"]) == 2
        assert update["trace"] == ["retrieve"]

    def test_grade_documents_filters(self, sample_docs: list[Document]) -> None:
        fake_llm = FakeLLM(relevant_flags=[True, False, False])
        nodes = GraphNodes(llm=fake_llm, fast_llm=fake_llm)
        state: GraphState = {
            "question": "Which planet is closest?",
            "documents": sample_docs,
            "trace": ["retrieve"],
        }

        update = nodes.grade_documents(state)
        assert len(update["relevant_docs"]) == 1
        assert update["relevant_docs"][0].metadata["file_name"] == "sample.pdf"
        assert update["trace"] == ["retrieve", "grade_documents"]

    def test_grade_documents_empty(self) -> None:
        fake_llm = FakeLLM()
        nodes = GraphNodes(llm=fake_llm, fast_llm=fake_llm)
        state: GraphState = {"question": "Q", "documents": [], "trace": []}
        update = nodes.grade_documents(state)
        assert update["relevant_docs"] == []
        assert update["trace"] == ["grade_documents"]

    def test_generate_node_with_citations(self, sample_docs: list[Document]) -> None:
        fake_llm = FakeLLM(
            answer_text="Mercury is closest to the Sun [1] and Venus is hot [2].",
        )
        nodes = GraphNodes(llm=fake_llm, fast_llm=fake_llm)
        state: GraphState = {
            "question": "Tell me about Mercury and Venus",
            "relevant_docs": sample_docs[:2],
            "trace": ["retrieve", "grade_documents"],
        }

        update = nodes.generate(state)
        assert "Mercury" in update["answer"]
        assert len(update["citations"]) == 2
        assert update["citations"][0].source_file == "sample.pdf"
        assert update["citations"][0].page == 1
        assert update["citations"][1].page == 2
        assert update["confidence"] > 0.0
        assert update["trace"] == ["retrieve", "grade_documents", "generate"]

    def test_generate_node_refusal_returns_not_found(
        self, sample_docs: list[Document]
    ) -> None:
        fake_llm = FakeLLM(
            answer_text="I could not find the answer in the provided documents.",
        )
        nodes = GraphNodes(llm=fake_llm, fast_llm=fake_llm)
        state: GraphState = {
            "question": "Speed of light?",
            "relevant_docs": sample_docs[:1],
            "trace": [],
        }

        update = nodes.generate(state)
        assert update["answer"] == NOT_FOUND_ANSWER
        assert update["citations"] == []
        assert update["confidence"] == 0.0

    def test_generate_node_empty_relevant_docs(self) -> None:
        nodes = GraphNodes()
        state: GraphState = {"question": "Q", "relevant_docs": [], "trace": []}
        update = nodes.generate(state)
        assert update["answer"] == NOT_FOUND_ANSWER
        assert update["confidence"] == 0.0

    def test_not_found_node(self) -> None:
        nodes = GraphNodes()
        state: GraphState = {"question": "Q", "trace": ["retrieve", "grade_documents"]}
        update = nodes.not_found(state)
        assert update["answer"] == NOT_FOUND_ANSWER
        assert update["citations"] == []
        assert update["confidence"] == 0.0
        assert update["trace"] == ["retrieve", "grade_documents", "not_found"]


# ── Tests for compiled workflow ───────────────────────────────────


class TestCompiledGraph:
    """End-to-end tests for the compiled LangGraph workflow."""

    def test_workflow_runs_and_generates(self, populated_store: ChromaStore) -> None:
        fake_llm = FakeLLM(
            relevant_flags=[True, True],
            answer_text="Mercury is closest [1].",
        )
        settings = Settings(
            min_relevant_docs=2, top_k_candidates=2, max_retrieval_retries=0
        )

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()

        app = build_graph(
            chroma_store=populated_store,
            llm=fake_llm,
            fast_llm=fake_llm,
            checkpointer=saver,
            settings=settings,
        )

        res = graph_answer("planet closest to sun", app=app, settings=settings)
        assert "Mercury" in res.answer
        assert len(res.citations) == 1
        assert "condense_question" in res.trace
        assert "route_question" in res.trace
        assert "retrieve" in res.trace
        assert "grade_documents" in res.trace
        assert "generate" in res.trace
        conn.close()

    def test_workflow_routes_to_not_found_when_unrelevant(
        self, populated_store: ChromaStore
    ) -> None:
        fake_llm = FakeLLM(relevant_flags=[False, False])
        settings = Settings(
            min_relevant_docs=1,
            top_k_candidates=2,
            max_retrieval_retries=0,
            web_fallback_enabled=False,
        )

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()

        app = build_graph(
            chroma_store=populated_store,
            llm=fake_llm,
            fast_llm=fake_llm,
            checkpointer=saver,
            settings=settings,
        )

        res = graph_answer("quantum mechanics", app=app, settings=settings)
        assert res.answer == NOT_FOUND_ANSWER
        assert res.citations == []
        assert "not_found" in res.trace
        conn.close()

    def test_thread_persistence_in_checkpointer(
        self, populated_store: ChromaStore
    ) -> None:
        fake_llm = FakeLLM(relevant_flags=[True, True])
        settings = Settings(min_relevant_docs=1, max_retrieval_retries=0)

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()

        app = build_graph(
            chroma_store=populated_store,
            llm=fake_llm,
            fast_llm=fake_llm,
            checkpointer=saver,
            settings=settings,
        )

        thread_id = "user_conv_42"
        res1 = graph_answer("first question", thread_id=thread_id, app=app, settings=settings)
        assert "retrieve" in res1.trace
        assert "generate" in res1.trace

        checkpoint = saver.get({"configurable": {"thread_id": thread_id}})
        assert checkpoint is not None
        assert "channel_values" in checkpoint

        conn.close()

    def test_integration_on_sample_files(
        self,
        tmp_path: Path,
        fake_embeddings: Embeddings,
    ) -> None:
        """Integration test indexing actual sample files and querying."""
        from citewise.ingestion.indexer import Indexer
        from citewise.ingestion.registry import DocumentRegistry
        from citewise.retrieval.bm25 import BM25Index

        chroma = ChromaStore(
            embedding_fn=fake_embeddings,
            chroma_dir=tmp_path / "chroma",
            collection_name="test_integration",
        )
        bm25 = BM25Index(persist_path=tmp_path / "bm25.pkl")
        registry = DocumentRegistry(db_path=tmp_path / "reg.db")
        indexer = Indexer(chroma, bm25, registry)

        txt_file = tmp_path / "test.txt"
        txt_file.write_text(
            "The solar system formed 4.6 billion years ago.\n\n"
            "Jupiter is the largest planet in the solar system.",
            encoding="utf-8",
        )
        indexer.index_file(txt_file)

        fake_llm = FakeLLM(
            relevant_flags=[True],
            answer_text="Jupiter is the largest planet [1].",
        )
        settings = Settings(
            min_relevant_docs=1, top_k_candidates=5, max_retrieval_retries=0
        )

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()

        app = build_graph(
            chroma_store=chroma,
            llm=fake_llm,
            fast_llm=fake_llm,
            checkpointer=saver,
            settings=settings,
        )

        res = graph_answer("What is the largest planet?", app=app, settings=settings)
        assert "Jupiter" in res.answer
        assert len(res.citations) == 1
        assert "retrieve" in res.trace
        assert "generate" in res.trace

        conn.close()
        registry.close()
