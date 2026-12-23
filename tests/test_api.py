"""Tests for CiteWise FastAPI backend (src/citewise/api/main.py) and UI API client."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.components.api_client import CiteWiseAPIClient, CiteWiseAPIError, _iter_sse_events
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.sqlite import SqliteSaver
from streamlit.testing.v1 import AppTest

from citewise.api.main import APIServices, create_app
from citewise.config import Settings
from citewise.feedback import FeedbackStore
from citewise.graph.nodes import DocumentGrade, RouteDecision, VerifyResult
from citewise.ingestion.registry import DocumentRegistry
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.tabular import TabularEngine
from citewise.retrieval.vector_store import ChromaStore
from citewise.schemas import AnswerResult
from tests.test_graph_routing import FakeLLMExtended, FakeWebClient

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def _make_test_env(
    tmp_path: Path,
    fake_embeddings: Embeddings,
    *,
    api_key: str = "",
    max_upload_size_mb: int = 1,
    cors_origins: str = "http://localhost:8501,https://ui.example.com",
    llm: Any | None = None,
) -> tuple[TestClient, APIServices, sqlite3.Connection, Settings]:
    db_path = tmp_path / "citewise.db"
    settings = Settings(
        api_key=api_key,
        cors_origins=cors_origins,
        max_upload_size_mb=max_upload_size_mb,
        upload_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        bm25_index_path=tmp_path / "bm25.pkl",
        sqlite_db_path=db_path,
        use_reranker=False,
        min_relevant_docs=1,
        max_retrieval_retries=0,
        max_generation_retries=0,
        web_fallback_enabled=True,
    )
    chroma = ChromaStore(
        embedding_fn=fake_embeddings,
        chroma_dir=settings.chroma_dir,
        collection_name=f"api_test_{tmp_path.name[:8]}",
    )
    bm25 = BM25Index(persist_path=settings.bm25_index_path, settings=settings)
    registry = DocumentRegistry(db_path=db_path)
    feedback = FeedbackStore(db_path=db_path)
    tabular = TabularEngine(settings=settings)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    default_llm = llm or FakeLLMExtended(
        structured_outputs=[
            RouteDecision(route="documents"),
            DocumentGrade(relevant=True, reason="contains answer"),
            VerifyResult(grounded=True, addresses_question=True, reason="ok"),
        ],
        answer_text="Jupiter is the largest planet in the Solar System [1].",
    )
    services = APIServices(
        settings,
        registry=registry,
        feedback=feedback,
        bm25=bm25,
        tabular=tabular,
        chroma_store=chroma,
        llm=default_llm,
        fast_llm=default_llm,
        checkpointer=saver,
    )
    app = create_app(settings=settings, services=services)
    return TestClient(app, raise_server_exceptions=False), services, conn, settings


def _close_env(services: APIServices, conn: sqlite3.Connection) -> None:
    services.tabular.close()
    services.registry.close()
    services.feedback.close()
    conn.close()


class TestHealthDocsAndCORS:
    def test_health_docs_and_openapi_schema(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        client, services, conn, _settings = _make_test_env(tmp_path, fake_embeddings, api_key="sec")
        try:
            # /health works without auth and never leaks API keys
            resp = client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["indexed_documents"] == 0
            assert "sec" not in json.dumps(body)

            docs_resp = client.get("/docs")
            assert docs_resp.status_code == 200
            assert "swagger" in docs_resp.text.lower()

            schema = client.get("/openapi.json").json()
            for path in (
                "/health",
                "/documents",
                "/documents/{doc_id}",
                "/ask",
                "/ask/stream",
                "/feedback",
            ):
                assert path in schema["paths"]
        finally:
            _close_env(services, conn)

    def test_cors_headers_for_allowed_and_disallowed_origins(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        client, services, conn, _settings = _make_test_env(
            tmp_path,
            fake_embeddings,
            cors_origins="https://ui.example.com",
        )
        try:
            ok_resp = client.options(
                "/health",
                headers={
                    "Origin": "https://ui.example.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert ok_resp.headers.get("access-control-allow-origin") == "https://ui.example.com"

            bad_resp = client.options(
                "/health",
                headers={
                    "Origin": "https://evil.example.org",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert "access-control-allow-origin" not in bad_resp.headers
        finally:
            _close_env(services, conn)


class TestAuthAndErrors:
    def test_api_key_auth_enforced_with_x_api_key_and_bearer(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        client, services, conn, _settings = _make_test_env(
            tmp_path, fake_embeddings, api_key="top-secret-key"
        )
        try:
            # Missing key -> 401 consistent error envelope
            r1 = client.get("/documents")
            assert r1.status_code == 401
            err = r1.json()["error"]
            assert err["code"] == "UNAUTHORIZED"
            assert err["status_code"] == 401

            # Wrong key -> 401
            r2 = client.get("/documents", headers={"X-API-Key": "wrong"})
            assert r2.status_code == 401

            # Valid X-API-Key -> 200
            r3 = client.get("/documents", headers={"X-API-Key": "top-secret-key"})
            assert r3.status_code == 200

            # Valid Bearer token -> 200
            r4 = client.get(
                "/documents",
                headers={"Authorization": "Bearer top-secret-key"},
            )
            assert r4.status_code == 200

            # Validation error (blank question) -> consistent 422 envelope
            r5 = client.post(
                "/ask",
                json={"question": "   "},
                headers={"X-API-Key": "top-secret-key"},
            )
            assert r5.status_code == 422
            assert r5.json()["error"]["code"] == "VALIDATION_ERROR"
            assert r5.json()["error"]["details"]

            # Unknown route -> consistent 404 envelope
            r6 = client.get("/does-not-exist")
            assert r6.status_code == 404
            assert r6.json()["error"]["code"] == "NOT_FOUND"
        finally:
            _close_env(services, conn)

    def test_missing_provider_credentials_returns_503_before_streaming(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GOOGLE_API_KEY", "")
        monkeypatch.setenv("OPENAI_API_KEY", "")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "")
        settings = Settings(
            llm_provider="google",
            embedding_provider="google",
            google_api_key="",
            chroma_dir=tmp_path / "chroma",
            bm25_index_path=tmp_path / "bm25.pkl",
            sqlite_db_path=tmp_path / "citewise.db",
            upload_dir=tmp_path / "uploads",
            use_reranker=False,
        )
        services = APIServices(settings)
        app = create_app(settings=settings, services=services)
        try:
            with TestClient(app) as client:
                resp = client.post("/ask/stream", json={"question": "What is Mars?"})
                assert resp.status_code == 503
                assert resp.json()["error"]["code"] == "SERVICE_UNAVAILABLE"

                up = client.post(
                    "/documents",
                    files={"file": ("note.txt", b"Mars is red.", "text/plain")},
                )
                assert up.status_code == 503
                assert up.json()["error"]["code"] == "SERVICE_UNAVAILABLE"
        finally:
            services.close()


class TestDocumentsEndpoints:
    def test_upload_list_collision_and_delete_lifecycle(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        client, services, conn, settings = _make_test_env(tmp_path, fake_embeddings)
        try:
            up1 = client.post(
                "/documents",
                files={"file": ("planets.txt", b"Jupiter is the largest planet.", "text/plain")},
            )
            assert up1.status_code == 201
            doc1 = up1.json()
            assert doc1["status"] == "indexed"
            assert doc1["chunk_count"] == 1
            assert doc1["display_name"] == "planets.txt"
            assert "source_path" not in doc1

            # Upload distinct content under the same filename -> collision-safe storage
            up2 = client.post(
                "/documents",
                files={"file": ("planets.txt", b"Saturn has bright icy rings.", "text/plain")},
            )
            assert up2.status_code == 201
            doc2 = up2.json()
            assert doc2["doc_id"] != doc1["doc_id"]
            assert doc2["display_name"] == "planets.txt"
            assert doc2["file_name"] != doc1["file_name"]

            listed = client.get("/documents")
            assert listed.status_code == 200
            assert listed.json()["total"] == 2
            assert all("source_path" not in d for d in listed.json()["documents"])

            # Delete doc1 -> removes from registry, stores, and upload_dir
            del1 = client.delete(f"/documents/{doc1['doc_id']}")
            assert del1.status_code == 200
            assert del1.json()["deleted"] is True
            assert not (settings.upload_dir / doc1["file_name"]).exists()
            assert (settings.upload_dir / doc2["file_name"]).exists()

            # Deleting again -> 404
            del_again = client.delete(f"/documents/{doc1['doc_id']}")
            assert del_again.status_code == 404
            assert del_again.json()["error"]["code"] == "NOT_FOUND"

            # Bad doc_id format -> 400
            bad_id = client.delete("/documents/bad$id")
            assert bad_id.status_code == 400
        finally:
            _close_env(services, conn)

    def test_upload_rejects_traversal_bad_type_empty_corrupt_and_oversized(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        client, services, conn, settings = _make_test_env(
            tmp_path, fake_embeddings, max_upload_size_mb=1
        )
        try:
            for evil_name in (
                "../../etc/passwd.txt",
                "..\\secret.txt",
                "%2e%2e%2fevil.txt",
                "%252e%252e%252fevil.txt",
                "bad\x00name.txt",
                "C:evil.txt",
            ):
                r = client.post(
                    "/documents",
                    files={"file": (evil_name, b"payload", "text/plain")},
                )
                assert r.status_code == 400, f"expected 400 for {evil_name!r}, got {r.status_code}"
                assert r.json()["error"]["code"] == "BAD_REQUEST"

            # Corrupt PDF -> 400
            r_pdf = client.post(
                "/documents",
                files={"file": ("broken.pdf", b"%PDF-not-a-real-pdf", "application/pdf")},
            )
            assert r_pdf.status_code == 400
            assert r_pdf.json()["error"]["code"] == "BAD_REQUEST"

            # Unsupported extension -> 415
            r_ext = client.post(
                "/documents",
                files={"file": ("malware.exe", b"MZ123", "application/octet-stream")},
            )
            assert r_ext.status_code == 415
            assert r_ext.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

            # Empty file -> 400
            r_empty = client.post(
                "/documents",
                files={"file": ("empty.txt", b"", "text/plain")},
            )
            assert r_empty.status_code == 400

            # Whitespace-only text -> 400
            r_blank = client.post(
                "/documents",
                files={"file": ("blank.txt", b"   \n\t ", "text/plain")},
            )
            assert r_blank.status_code == 400

            # Oversized (> 1 MB) -> 413
            oversized = b"a" * (1024 * 1024 + 10)
            r_big = client.post(
                "/documents",
                files={"file": ("huge.txt", oversized, "text/plain")},
            )
            assert r_big.status_code == 413
            assert r_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

            if settings.upload_dir.exists():
                assert not list(settings.upload_dir.glob("*"))
        finally:
            _close_env(services, conn)

    def test_upload_rollback_on_index_failure_and_concurrent_safety(
        self,
        tmp_path: Path,
        fake_embeddings: Embeddings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import concurrent.futures

        import citewise.api.main as api_mod

        client, services, conn, settings = _make_test_env(tmp_path, fake_embeddings)
        try:
            # Failure inside Indexer.index_file unlinks newly written upload file
            orig_indexer = api_mod.Indexer

            class _FailingIndexer(orig_indexer):  # type: ignore[misc]
                def index_file(self, *args: Any, **kwargs: Any) -> int:
                    raise RuntimeError("boom during indexing")

            with monkeypatch.context() as mp:
                mp.setattr(api_mod, "Indexer", _FailingIndexer)
                r_fail = client.post(
                    "/documents",
                    files={"file": ("rollback.txt", b"rollback me", "text/plain")},
                )
                assert r_fail.status_code == 500
                assert "traceback" not in r_fail.text.lower()
                assert "boom during indexing" not in r_fail.text
                if settings.upload_dir.exists():
                    assert not list(settings.upload_dir.glob("rollback*.txt"))

            # Concurrent uploads + asks do not corrupt BM25 or raise
            def _upload_idx(i: int) -> int:
                resp = client.post(
                    "/documents",
                    files={
                        "file": (
                            f"doc_{i}.txt",
                            f"Planet item {i} Jupiter orbits the Sun.".encode(),
                            "text/plain",
                        )
                    },
                )
                return resp.status_code

            def _ask_once(_i: int) -> int:
                resp = client.post("/ask", json={"question": "What orbits the Sun?"})
                return resp.status_code

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_upload_idx, i) for i in range(4)]
                futs += [pool.submit(_ask_once, i) for i in range(4)]
                statuses = [f.result() for f in futs]
            assert all(code in (200, 201) for code in statuses)
            assert services.bm25.count() == 4
        finally:
            _close_env(services, conn)


class TestAskStreamAndFeedback:
    def test_ask_stream_doc_filter_web_fallback_and_feedback(
        self,
        tmp_path: Path,
        fake_embeddings: Embeddings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from citewise.graph import nodes as nodes_mod

        monkeypatch.setattr(nodes_mod, "get_web_client", lambda s=None: FakeWebClient())

        doc_llm = FakeLLMExtended(
            structured_outputs=[
                RouteDecision(route="documents"),
                DocumentGrade(relevant=True, reason="ok"),
                VerifyResult(grounded=True, addresses_question=True, reason="ok"),
            ],
            answer_text="Jupiter is the largest planet in the Solar System [1].",
        )
        client, services, conn, _settings = _make_test_env(tmp_path, fake_embeddings, llm=doc_llm)
        try:
            up_a = client.post(
                "/documents",
                files={"file": ("alpha.txt", b"Jupiter is the largest planet.", "text/plain")},
            )
            assert up_a.status_code == 201
            doc_a_id = up_a.json()["doc_id"]

            # POST /ask returns full AnswerResult with trace and confidence
            ask_resp = client.post(
                "/ask",
                json={
                    "question": "What is the largest planet?",
                    "thread_id": "t-1",
                    "doc_ids": [doc_a_id],
                    "web_fallback": False,
                },
            )
            assert ask_resp.status_code == 200
            result = AnswerResult.model_validate(ask_resp.json())
            assert "Jupiter" in result.answer
            assert result.confidence > 0.7
            assert "retrieve" in result.trace
            assert result.citations[0].source_file == "alpha.txt"

            # POST /ask/stream emits SSE node events + final AnswerResult
            stream_llm = FakeLLMExtended(
                structured_outputs=[
                    RouteDecision(route="documents"),
                    DocumentGrade(relevant=False, reason="off topic"),
                    VerifyResult(grounded=True, addresses_question=True, reason="ok"),
                ],
                answer_text="Quantum computing uses qubits [1].",
            )
            services._llm = stream_llm
            services._fast_llm = stream_llm
            services._graph_cache.clear()

            with client.stream(
                "POST",
                "/ask/stream",
                json={
                    "question": "Explain qubits",
                    "thread_id": "t-2",
                    "web_fallback": True,
                },
            ) as stream_resp:
                assert stream_resp.status_code == 200
                assert stream_resp.headers.get("x-thread-id") == "t-2"
                assert "text/event-stream" in stream_resp.headers.get("content-type", "")
                events = list(_iter_sse_events(stream_resp.iter_lines()))

            node_names = [json.loads(d)["node"] for ev, d in events if ev == "node"]
            assert "web_search" in node_names
            result_events = [
                AnswerResult.model_validate_json(d) for ev, d in events if ev == "result"
            ]
            assert len(result_events) == 1
            assert result_events[0].used_web is True
            assert result_events[0].citations[0].is_web is True

            # POST /feedback persists and updates cleanly (up -> down) and validates bounds
            fb1 = client.post(
                "/feedback",
                json={
                    "message_id": "m-1",
                    "thread_id": "t-2",
                    "question": "Explain qubits",
                    "answer": result_events[0].answer,
                    "trace": result_events[0].trace,
                    "rating": "up",
                },
            )
            assert fb1.status_code == 200
            assert fb1.json()["rating"] == "up"
            fb2 = client.post(
                "/feedback",
                json={
                    "message_id": "m-1",
                    "thread_id": "t-2",
                    "question": "Explain qubits",
                    "answer": result_events[0].answer,
                    "trace": result_events[0].trace,
                    "rating": "down",
                },
            )
            assert fb2.status_code == 200
            saved = services.feedback.get_feedback("m-1")
            assert saved is not None and saved.rating == "down"

            # Invalid rating, trace entry length, model_name, and chat_history bounds -> 422
            assert (
                client.post(
                    "/feedback",
                    json={
                        "message_id": "m-2",
                        "thread_id": "t-2",
                        "question": "q",
                        "answer": "a",
                        "rating": "meh",
                    },
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/feedback",
                    json={
                        "message_id": "m-2",
                        "thread_id": "t-2",
                        "question": "q",
                        "answer": "a",
                        "trace": ["x" * 200],
                        "rating": "up",
                    },
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/ask",
                    json={"question": "hi", "model_name": "bad model name!"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/ask",
                    json={"question": "hi", "chat_history": [["h" * 10_001, "a"]]},
                ).status_code
                == 422
            )
        finally:
            _close_env(services, conn)

    def test_ask_thread_header_history_continuity_wildcard_cors_and_stream_errors(
        self,
        tmp_path: Path,
        fake_embeddings: Embeddings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import citewise.api.main as api_mod

        turn_llm = FakeLLMExtended(
            structured_outputs=[
                RouteDecision(route="documents"),
                DocumentGrade(relevant=True, reason="ok"),
                VerifyResult(grounded=True, addresses_question=True, reason="ok"),
                RouteDecision(route="documents"),
                DocumentGrade(relevant=True, reason="ok"),
                VerifyResult(grounded=True, addresses_question=True, reason="ok"),
            ],
            answer_text="Jupiter has 95 moons [1].",
        )
        client, services, conn, _settings = _make_test_env(
            tmp_path,
            fake_embeddings,
            cors_origins="*",
            llm=turn_llm,
        )
        try:
            cors_resp = client.options(
                "/health",
                headers={
                    "Origin": "https://anywhere.example",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert cors_resp.headers.get("access-control-allow-credentials") != "true"

            client.post(
                "/documents",
                files={"file": ("moons.txt", b"Jupiter has 95 moons.", "text/plain")},
            )
            # Omitting thread_id returns generated X-Thread-Id header
            r1 = client.post("/ask", json={"question": "How many moons does Jupiter have?"})
            assert r1.status_code == 200
            tid = r1.headers.get("x-thread-id")
            assert tid

            # Follow-up with only thread_id (no chat_history) restores Turn 1 from checkpointer
            r2 = client.post(
                "/ask",
                json={"question": "And what about its rings?", "thread_id": tid},
            )
            assert r2.status_code == 200
            assert "condense_question" in r2.json()["trace"]

            # Mid-stream failure emits event: error JSON envelope without leaking traceback
            def _boom_stream(*_args: Any, **_kwargs: Any) -> Any:
                yield ("node", "condense_question")
                raise RuntimeError("sensitive internal boom")

            with monkeypatch.context() as mp:
                mp.setattr(api_mod, "stream_graph_events", _boom_stream)
                with client.stream("POST", "/ask/stream", json={"question": "boom?"}) as sr:
                    events = list(_iter_sse_events(sr.iter_lines()))
                err_events = [json.loads(d) for ev, d in events if ev == "error"]
                assert len(err_events) == 1
                assert err_events[0]["error"]["code"] == "INTERNAL_ERROR"
                assert "sensitive internal boom" not in json.dumps(err_events[0])
        finally:
            _close_env(services, conn)

    def test_llm_cache_is_lru_bounded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import citewise.api.main as api_mod

        created: list[str] = []

        def _fake_llm(s: Settings) -> Any:
            created.append(s.llm_model_name)
            return FakeLLMExtended()

        monkeypatch.setattr(api_mod, "get_llm", _fake_llm)
        monkeypatch.setattr(api_mod, "get_fast_llm", _fake_llm)
        settings = Settings(
            llm_provider="google",
            google_api_key="k",
            sqlite_db_path=tmp_path / "citewise.db",
            bm25_index_path=tmp_path / "bm25.pkl",
            chroma_dir=tmp_path / "chroma",
            use_reranker=False,
        )
        svc = APIServices(settings)
        try:
            for idx in range(12):
                eff = settings.model_copy(update={"llm_model_name": f"model-{idx}"})
                svc._get_llms(eff)
            assert len(svc._llm_cache) == 8
            assert ("google", "model-11", settings.fast_model_name) in svc._llm_cache
            assert ("google", "model-0", settings.fast_model_name) not in svc._llm_cache
        finally:
            svc.close()


class TestStreamlitAPIClientIntegration:
    def test_api_client_roundtrip_and_stream_via_asgi_transport(
        self, tmp_path: Path, fake_embeddings: Embeddings
    ) -> None:
        _tc, services, conn, _settings = _make_test_env(
            tmp_path, fake_embeddings, api_key="ui-api-key"
        )
        try:
            # Mount TestClient's ASGI app directly through httpx.ASGITransport? Use sync handler:
            app = _tc.app

            def _dispatch(request: httpx.Request) -> httpx.Response:
                tc_resp = _tc.request(
                    request.method,
                    request.url.path
                    + (f"?{request.url.query.decode()}" if request.url.query else ""),
                    content=request.content,
                    headers=dict(request.headers),
                )
                return httpx.Response(
                    status_code=tc_resp.status_code,
                    headers=dict(tc_resp.headers),
                    content=tc_resp.content,
                )

            assert app is not None
            api_client = CiteWiseAPIClient(
                "http://testserver",
                api_key="ui-api-key",
                transport=httpx.MockTransport(_dispatch),
            )
            assert api_client.health()["status"] == "ok"

            uploaded = api_client.upload_document("planets.txt", b"Jupiter is the largest planet.")
            assert uploaded["status"] == "indexed"
            docs = api_client.list_documents()
            assert len(docs) == 1 and docs[0].display_name == "planets.txt"

            events = list(api_client.ask_stream("What is the largest planet?", thread_id="ui-t1"))
            assert any(kind == "node" and val == "retrieve" for kind, val in events)
            final = next(val for kind, val in events if kind == "result")
            assert isinstance(final, AnswerResult)
            assert "Jupiter" in final.answer

            fb = api_client.save_feedback(
                message_id="ui-m1",
                thread_id="ui-t1",
                question="What is the largest planet?",
                answer=final.answer,
                trace=final.trace,
                rating="up",
            )
            assert fb.rating == "up"

            deleted = api_client.delete_document(docs[0].doc_id)
            assert deleted["deleted"] is True

            # Wrong API key raises CiteWiseAPIError cleanly
            bad_client = CiteWiseAPIClient(
                "http://testserver",
                api_key="wrong",
                transport=httpx.MockTransport(_dispatch),
            )
            with pytest.raises(CiteWiseAPIError) as exc_info:
                bad_client.list_documents()
            assert exc_info.value.status_code == 401

            # Non-streaming ask() round-trip
            ask_res = api_client.ask("What is the largest planet?", thread_id="ui-t1")
            assert isinstance(ask_res, AnswerResult)

            # Embedded credentials rejected in base URL
            with pytest.raises(ValueError, match="embedded credentials"):
                CiteWiseAPIClient("http://user:pass@localhost:8000")

            # Malformed SSE JSON and non-JSON 500 raise CiteWiseAPIError cleanly
            def _malformed_sse(_req: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=b"event: result\ndata: {not-json\n\n",
                )

            bad_sse_client = CiteWiseAPIClient(
                "http://testserver",
                transport=httpx.MockTransport(_malformed_sse),
            )
            with pytest.raises(CiteWiseAPIError, match="Malformed SSE"):
                list(bad_sse_client.ask_stream("q"))

            def _plain_500(_req: httpx.Request) -> httpx.Response:
                return httpx.Response(500, text="Bad gateway html")

            bad_500_client = CiteWiseAPIClient(
                "http://testserver",
                transport=httpx.MockTransport(_plain_500),
            )
            with pytest.raises(CiteWiseAPIError, match="Bad gateway"):
                bad_500_client.health()

            # SSE parser strips at most one leading space after "data:"
            parsed_events = list(_iter_sse_events(iter(["event: message", "data:  two", ""])))
            assert parsed_events == [("message", " two")]
            api_client.close()
        finally:
            _close_env(services, conn)

    def test_streamlit_renders_cleanly_in_api_mode_and_recovers_from_bad_url(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import app.components.resources as res_mod
        import streamlit as st

        from citewise.ingestion.uploads import escape_markdown_text

        # Markdown link injection neutralized in display_name helper
        escaped = escape_markdown_text("[click](https://evil.example).txt")
        assert escaped == r"\[click\]\(https://evil.example\).txt"

        st.cache_resource.clear()
        monkeypatch.setenv("API_URL", "http://testserver")
        monkeypatch.setenv("API_KEY", "ui-key")
        monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
        monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "citewise.db"))

        class _StubClient:
            def __init__(self, base_url: str, *, api_key: str = "") -> None:
                self.base_url = base_url
                self.api_key = api_key

            def list_documents(self) -> list[Any]:
                return []

        monkeypatch.setattr(
            res_mod,
            "get_cached_api_client",
            lambda url, _fp, key: _StubClient(url, api_key=key),
        )
        at = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at.run()
        assert not at.exception
        assert any("FastAPI mode" in c.value for c in at.sidebar.caption)
        # Local stores should not have been initialized when API_URL is configured
        assert not (tmp_path / "citewise.db").exists()

        # Origin-change check clears env API_KEY instead of leaking it to a custom host
        with monkeypatch.context() as mp:
            fake_ss = {
                "use_api_backend": True,
                "api_base_url": "http://attacker.example:9999",
            }
            mp.setattr(res_mod.st, "session_state", fake_ss)
            base_cfg = Settings(api_url="http://localhost:8000", api_key="secret-env-key")
            eff = res_mod.build_effective_settings(base_cfg)
            assert eff.api_key == ""

        # Invalid API Base URL still renders the sidebar so the user can recover
        st.cache_resource.clear()
        monkeypatch.setattr(
            res_mod,
            "get_cached_api_client",
            lambda url, _fp, key: CiteWiseAPIClient(url, api_key=key),
        )
        monkeypatch.setenv("API_URL", "localhost:8000")
        at_bad = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at_bad.run()
        assert not at_bad.exception
        assert any("Invalid API Base URL" in e.value for e in at_bad.error)
        assert any(t.key == "use_api_backend" for t in at_bad.sidebar.toggle)
        st.cache_resource.clear()
