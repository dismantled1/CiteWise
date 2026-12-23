# CiteWise Architecture

CiteWise is organized as a modular `src/` Python package (`citewise`) with a Streamlit frontend (`app/`) and a FastAPI server (`src/citewise/api/main.py`).

## Module Breakdown

| Path | Responsibility |
|---|---|
| `src/citewise/config.py` | Single source of truth for all `Settings` (providers, thresholds, feature flags, timeouts, caching, tracing, `LOCAL_MODE`, API/upload limits). Secret fields use `repr=False`. |
| `src/citewise/llm.py` | Provider-agnostic LLM and embedding factories (Google, OpenAI, Anthropic, Ollama, local `sentence-transformers`) with timeouts, retries, `SecretStr`, and optional `CachedEmbeddings` wrapping. |
| `src/citewise/schemas.py` | Shared Pydantic boundary schemas (`Chunk`, `Citation`, `AnswerResult`, `confidence_label`). |
| `src/citewise/cache.py` | `CachedEmbeddings` (LRU + SQLite content-hash cache) and `SessionAnswerCache` (LRU + TTL per session, invalidated on index mutations). |
| `src/citewise/observability.py` | `NodeTelemetryCallback` (per-node wall-clock latency & token logging) and opt-in LangSmith/Langfuse callback wiring behind `TRACING_ENABLED`. |
| `src/citewise/logging_setup.py` | Structured formatter with `redact_secrets()` and `query_fingerprint()`. |
| `src/citewise/feedback.py` | Thread-safe SQLite `FeedbackStore` for thumbs-up/down ratings with question, answer, and trace. |
| `src/citewise/ingestion/uploads.py` | Shared filename traversal/double-encoding guard, magic-byte sniffing, OOXML zip-bomb checks, safe collision-free path resolution, and Markdown escaping. |
| `src/citewise/ingestion/loaders.py` | Format dispatch for PDF, DOCX, TXT, CSV, and XLSX with page/row/size caps and OCR flagging (`needs_ocr=true`). |
| `src/citewise/ingestion/cleaners.py` | Hyphenation repair, whitespace normalization, and repeated header/footer removal. |
| `src/citewise/ingestion/chunkers.py` | Structure-aware heading splitting producing linked parent sections and child chunks. |
| `src/citewise/ingestion/registry.py` | SQLite `DocumentRegistry` tracking `doc_id`, `file_name`, `display_name`, SHA-256 content hash, status, chunk count, and source path. |
| `src/citewise/ingestion/indexer.py` | Orchestrates load/reuse (`preloaded_docs`) → clean → chunk → upsert ChromaDB → atomic BM25 swap (with Chroma rollback on BM25 error) → registry update. |
| `src/citewise/ingestion/summarizer.py` | Generates a post-upload 2–3 sentence summary and 3 starter questions with deterministic offline fallbacks. |
| `src/citewise/retrieval/vector_store.py` | Persistent ChromaDB wrapper supporting metadata filtering, parent fetches, snapshot/restore rollback, and tabular source listing. |
| `src/citewise/retrieval/bm25.py` | Thread-safe (`RLock`) `BM25Okapi` index persisted atomically as JSON (refusing `pickle` payloads). |
| `src/citewise/retrieval/hybrid.py` | Parallel vector + BM25 search merged via Reciprocal Rank Fusion (RRF), MMR diversity filtering, and parent-child expansion. |
| `src/citewise/retrieval/reranker.py` | Local `CrossEncoder` (LRU-cached) and hosted Cohere/Jina/custom HTTPS rerankers with DNS/NAT64 SSRF checks, disabled redirects, and retries. |
| `src/citewise/retrieval/sql_validator.py` | Strict read-only DuckDB SQL lexer and validator (nested comments, dollar quotes, single `SELECT`, function/table allow-lists, join/offset/length/depth/row caps). |
| `src/citewise/retrieval/tabular.py` | LRU-bounded read-only DuckDB snapshot engine keyed by `(doc_id, path, hash, size, mtime)` with `enable_external_access=False`, locked config, and interrupt timeout. |
| `src/citewise/web/search.py` | Tavily and DuckDuckGo clients using a bounded shared thread pool, timeouts, retries, and URL scheme filtering. Never sends document text. |
| `src/citewise/graph/{state,prompts,edges,nodes,builder}.py` | Full LangGraph state machine (`condense_question`, `route_question`, `retrieve`, `grade_documents`, `rewrite_query`, `web_search`, `tabular_query`, `generate`, `verify_answer`, `not_found`) with SQLite checkpointer, history restoration, and `recursion_limit`. |
| `src/citewise/evaluation/{baseline,run_eval,generate_testset}.py` | Baseline vector QA, evaluation runner (Hit@1, Hit@k, MRR, unanswerable accuracy, LLM-judge, RAGAS 0.4, 5-stage ablation), and synthetic draft candidate generator. |
| `src/citewise/api/main.py` | FastAPI server (`/health`, `/documents`, `/ask`, `/ask/stream` SSE, `/feedback`) with `X-API-Key`/`Bearer` auth, CORS, thread-safe lazy services, bounded uploads off the event loop, and uniform `ErrorResponse` envelopes. |
| `app/` | Streamlit multipage app (`streamlit_app.py`, `pages/1_Evaluation.py`) and components (`resources.py`, `sidebar.py`, `chat.py`, `api_client.py`, `eval_dashboard.py`) supporting both direct local mode and optional FastAPI client mode. |

## Key Design Decisions & Trade-Offs

1. **Verify-then-display over token-by-token streaming**
   - *Choice:* `generate` produces a full grounded answer with remapped `[n]` citations, `verify_answer` checks grounding and relevance against those aligned `cited_docs`, and the UI streams node-completion progress via `st.status` / SSE before displaying the verified answer.
   - *Trade-off:* Slightly higher time-to-first-token in exchange for catching hallucinated claims and broken citations before they reach the user.
2. **Embedded local stores (ChromaDB + SQLite + JSON BM25 + DuckDB)**
   - *Choice:* Zero external infrastructure required for local development, CI, and single-container demos.
   - *Trade-off:* Single-writer constraint prevents horizontal scaling (`--max-instances > 1`) on stateless platforms like Cloud Run until vector/SQL backends are externalized.
3. **JSON BM25 persistence over `pickle`**
   - *Choice:* Atomic JSON writes eliminate arbitrary code execution on deserialization.
   - *Trade-off:* Marginally larger index files on disk compared to binary pickle.
4. **Dual-path retrieval for tabular files (DuckDB + descriptor chunks)**
   - *Choice:* Store short schema/sample descriptor chunks for semantic discovery while executing aggregations, joins, and exact filters in read-only DuckDB snapshots.
   - *Trade-off:* Requires maintaining snapshot invalidation on upload/delete, but gives exact arithmetic rather than approximate chunk-based LLM math.
5. **Fail-closed safety defaults**
   - *Choice:* `verify_answer` fails closed on parse errors; web search is off by default in the UI; `LOCAL_MODE=true` forces web fallback off even if callers request it; `sanitize_untrusted_text()` breaks delimiter breakout tags before LLM calls.
   - *Trade-off:* Occasional false refusals when an LLM returns malformed JSON, prioritized over hallucinated or prompt-injected output.
6. **Optional API-client mode in Streamlit**
   - *Choice:* Streamlit can run standalone locally or delegate writes/QA/feedback to FastAPI via `API_URL`.
   - *Trade-off:* Small client layer (`app/components/api_client.py`) to maintain, enabling clean single-writer Compose/Cloud Run deployments where `api` owns storage exclusively.
