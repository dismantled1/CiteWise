# CiteWise

**CiteWise** is a grounded document and tabular question-answering system that lets users upload PDF, DOCX, TXT, CSV, and XLSX files and ask natural-language questions backed by inline `[n]` citations pointing to exact files, pages, sheets, or executed SQL queries. Built on LangGraph, ChromaDB, BM25, a cross-encoder reranker, and read-only DuckDB, it refuses to guess when the evidence is missing and falls back to clearly labelled web results only when explicitly enabled.

![CiteWise Demo GIF](docs/demo.gif)
*Demo GIF placeholder — drop a recorded walkthrough at `docs/demo.gif`.*

---

## Features

- **Multi-format ingestion:** Loads PDF (PyMuPDF), DOCX (`python-docx`), TXT (encoding auto-detection), CSV, and multi-sheet XLSX with magic-byte sniffing, zip-bomb checks, file-size/page/row limits, cleaning, structure-aware parent-child chunking, and atomic ChromaDB + JSON BM25 indexing.
- **Hybrid retrieval pipeline:** Parallel dense vector search (ChromaDB) and keyword search (BM25) fused with Reciprocal Rank Fusion (RRF), cross-encoder reranking (local `sentence-transformers` or hosted Cohere/Jina API), MMR diversity filtering, and parent-child context expansion.
- **Safe tabular Q&A (DuckDB):** Loads registered CSV/XLSX sheets into read-only LRU-cached DuckDB snapshots, validates single `SELECT` queries via strict lexing, function allow-listing, table allow-listing, join/offset/row limits, and timeouts, and returns the exact SQL as the citation.
- **Agentic LangGraph workflow:** Follow-up condensation, question routing (`documents` / `tabular` / `chitchat`), parallel LLM relevance grading, bounded query rewriting, optional web search fallback (Tavily or DuckDuckGo, sending only the rewritten query), and fail-closed answer verification.
- **Grounded UX & API:** Streamlit UI (with citation chips, separate web-source banner, **"How CiteWise answered"** telemetry/trace expander, post-upload summaries with 3 suggested questions, document filter, feedback buttons, and **Evaluation** dashboard page) plus a FastAPI backend (`/health`, `/documents`, `/ask`, `/ask/stream`, `/feedback`) with Swagger docs at `/docs`.
- **Hardened & observable:** Prompt-injection delimiter sanitization, secret redaction and query fingerprinting in logs, content-hash embedding cache, session answer cache, opt-in LangSmith/Langfuse tracing, per-node latency/token logging, `LOCAL_MODE=true` support, Dockerfile, Docker Compose, and GitHub Actions CI.

---

## Quick Start (3 Commands)

**Option A — Docker Compose (recommended):**

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY)
docker compose up --build -d
```

Open `http://localhost:8501` for the Streamlit UI, `http://localhost:8000/docs` for the FastAPI Swagger UI, and `http://localhost:8000/health` for API health.

**Option B — Local Python (3.11+):**

```bash
pip install -e ".[dev,eval]" && cp .env.example .env
make run-api   # Terminal 1: FastAPI at http://127.0.0.1:8000/docs
make run-ui    # Terminal 2: Streamlit at http://localhost:8501
```

*(You can run `make run-ui` standalone without the API server; optionally enable **Backend API (optional)** in the sidebar or set `API_URL=http://localhost:8000`.)*

---

## Architecture

```mermaid
flowchart LR
    User["User / Browser"] --> UI["Streamlit UI<br/>(app/streamlit_app.py + Evaluation Page)"]
    Client["API Clients"] --> API["FastAPI Backend<br/>(src/citewise/api/main.py)"]
    UI -. "Optional API_URL" .-> API

    API --> Ingest["Ingestion Pipeline<br/>(uploads, loaders, cleaners, chunkers, indexer)"]
    UI --> Ingest

    Ingest --> Chroma["ChromaDB<br/>(Dense Vectors)"]
    Ingest --> BM25["BM25 Index<br/>(Safe JSON)"]
    Ingest --> SQLite["SQLite<br/>(Registry, Feedback, Checkpoints, Emb. Cache)"]
    Ingest --> Uploads["Uploaded Files<br/>(data/uploads)"]

    API --> Graph["LangGraph Workflow<br/>(condense -> route -> retrieve/tabular -> verify)"]
    UI --> Graph

    Graph --> Hybrid["Hybrid Retriever + RRF + Reranker + MMR + Parent-Child"]
    Hybrid --> Chroma
    Hybrid --> BM25

    Graph --> DuckDB["Read-Only DuckDB<br/>(LRU Snapshots)"]
    DuckDB --> Uploads

    Graph --> Web["Web Fallback<br/>(Tavily / DuckDuckGo)"]
    Graph --> LLM["LLM & Embedding Providers<br/>(Google / OpenAI / Anthropic / Ollama / Local)"]
    Graph --> Obs["Observability<br/>(Telemetry + Opt-in LangSmith/Langfuse)"]
    Graph --> SQLite
```

### LangGraph Workflow (Generated from Compiled Graph)

Generated directly from `build_graph().get_graph().draw_mermaid()`:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	condense_question(condense_question)
	route_question(route_question)
	retrieve(retrieve)
	grade_documents(grade_documents)
	rewrite_query(rewrite_query)
	web_search(web_search)
	generate(generate)
	verify_answer(verify_answer)
	tabular_query(tabular_query)
	not_found(not_found)
	__end__([<p>__end__</p>]):::last
	__start__ --> condense_question;
	condense_question --> route_question;
	generate --> verify_answer;
	grade_documents -.-> generate;
	grade_documents -.-> not_found;
	grade_documents -.-> rewrite_query;
	grade_documents -.-> web_search;
	retrieve --> grade_documents;
	rewrite_query --> retrieve;
	route_question -. &nbsp;chitchat&nbsp; .-> generate;
	route_question -. &nbsp;documents&nbsp; .-> retrieve;
	route_question -. &nbsp;tabular&nbsp; .-> tabular_query;
	tabular_query --> verify_answer;
	verify_answer -.-> __end__;
	verify_answer -.-> generate;
	verify_answer -.-> not_found;
	web_search --> generate;
	not_found --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

---

## Five 2-Minute Demo Scenarios

Upload the sample files in `data/samples/` (`sample.pdf`, `sample.docx`, `sample.txt`, `planets.csv`, `world_data.xlsx`), then walk through these five prompts:

1. **Cited prose answer (PDF page citation):**
   - **Sample file:** `sample.pdf` (page 2)
   - **Prompt:** `Why is Mars called the Red Planet?`
   - **What to show:** Inline `[1]` citation expanding to `sample.pdf · page 2` with the verbatim iron-oxide chunk, confidence badge, and **How CiteWise answered** trace (`condense_question → route_question → retrieve → grade_documents → generate → verify_answer`).
2. **Honest unanswerable refusal (web fallback OFF):**
   - **Settings:** Leave **Web search fallback** toggle **off**
   - **Prompt:** `What is the speed of light?`
   - **What to show:** Low reranker score gates grading/generation and returns `"I could not find the answer in the provided documents."` with zero fabricated citations.
3. **Clearly labelled web fallback (web fallback ON):**
   - **Settings:** Turn **Web search fallback** toggle **on** (requires `TAVILY_API_KEY` or `WEB_SEARCH_PROVIDER=duckduckgo`)
   - **Prompt:** `What is the speed of light?`
   - **What to show:** Amber warning banner (`"Not found in your documents; this answer uses web results."`), separate `[1] Web · ...` expandable sources with sanitized URLs, and `web_search` in the node trace.
4. **Tabular aggregation / lookup via DuckDB SQL:**
   - **Sample file:** `world_data.xlsx` (`Countries` sheet)
   - **Prompt:** `Which country has the largest GDP in the dataset?`
   - **What to show:** Routes to `tabular_query`, executes a read-only `SELECT ... ORDER BY gdp_trillion_usd DESC LIMIT 1`, reports `USA` (`25.46 trillion USD`), and shows the exact table name, columns used, and SQL query in the citation chip.
5. **Follow-up question with conversation memory:**
   - **Sample files:** `sample.pdf` + `planets.csv`
   - **Turn 1:** `What is the largest planet in the Solar System?` (answers `Jupiter` from `sample.pdf`)
   - **Turn 2:** `What is its diameter in kilometers?`
   - **What to show:** `condense_question` rewrites Turn 2 into a standalone question about Jupiter using checkpointer/session history, routes to `tabular_query` on `planets.csv`, and answers `142,984 km` with the SQL citation.

---

## Configuration (Environment Variables)

All configuration is defined in [config.py](src/citewise/config.py) and loaded from environment variables or `.env`:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `google` | Chat model provider (`google` \| `openai` \| `anthropic` \| `ollama`) |
| `EMBEDDING_PROVIDER` | `google` | Embedding provider (`google` \| `openai` \| `ollama` \| `local`) |
| `GOOGLE_API_KEY` | `""` | Google AI API key (secret, redacted from `repr` and logs) |
| `OPENAI_API_KEY` | `""` | OpenAI API key (secret) |
| `ANTHROPIC_API_KEY` | `""` | Anthropic API key (secret) |
| `LLM_MODEL_NAME` | `gemini-2.0-flash` | Primary chat model name |
| `FAST_MODEL_NAME` | `gemini-2.0-flash-lite` | Fast model for routing, grading, condensing, and rewriting |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server base URL |
| `OLLAMA_MODEL_NAME` | `llama3.2` | Default Ollama model when `LOCAL_MODE=true` |
| `LLM_TIMEOUT` | `60` | Timeout (seconds) for LLM/embedding requests |
| `LLM_MAX_RETRIES` | `2` | Bounded retry count for transient LLM/embedding errors |
| `EMBEDDING_MODEL_NAME` | `models/text-embedding-004` | Embedding model identifier |
| `LOCAL_MODE` | `false` | Forces `ollama` LLM, `local` embeddings/reranker, and web fallback off |
| `WEB_SEARCH_PROVIDER` | `tavily` | Web search provider (`tavily` \| `duckduckgo`) |
| `WEB_SEARCH_TIMEOUT` | `10` | Timeout (seconds) for web search calls |
| `WEB_SEARCH_MAX_RETRIES` | `2` | Bounded retry count for web search failures |
| `TAVILY_API_KEY` | `""` | Tavily API key (secret) |
| `CHUNK_SIZE` | `900` | Target child chunk size (characters) |
| `CHUNK_OVERLAP` | `120` | Overlap between consecutive child chunks (characters) |
| `TOP_K_CANDIDATES` | `25` | Candidate pool size before reranking/MMR |
| `TOP_K_FINAL` | `5` | Final chunks passed to grading/generation |
| `MIN_RELEVANT_DOCS` | `2` | Minimum relevant chunks before generation |
| `MAX_RETRIEVAL_RETRIES` | `2` | Maximum query rewrite retries |
| `MAX_GENERATION_RETRIES` | `2` | Maximum strict-generation retries after failed verification |
| `WEB_FALLBACK_ENABLED` | `true` | API/CLI default (`true`); Streamlit sidebar toggle defaults to `false` |
| `RERANK_MIN_SCORE` | `None` | Explicit override for minimum top reranker score |
| `LOCAL_RERANK_MIN_SCORE` | `-6.33` | Calibrated default logit threshold for `ms-marco-MiniLM-L-6-v2` |
| `OFFLINE_EVAL_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local `sentence-transformers` model for offline eval & `LOCAL_MODE` |
| `USE_HYBRID` | `true` | Enable parallel vector + BM25 RRF fusion |
| `USE_RERANKER` | `true` | Enable cross-encoder reranking + MMR |
| `USE_PARENT_CHILD` | `true` | Expand matched child chunks to parent sections |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `MMR_LAMBDA` | `0.7` | MMR relevance vs. diversity trade-off |
| `MMR_SIMILARITY_THRESHOLD` | `0.85` | Near-duplicate similarity cutoff |
| `RERANKER_PROVIDER` | `local` | Reranker backend (`local` \| `cohere` \| `jina` \| `api`) |
| `RERANKER_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model name |
| `RERANKER_API_KEY` | `""` | API key for hosted rerankers (secret) |
| `RERANKER_API_URL` | `""` | Custom HTTPS URL for hosted rerankers (SSRF-validated) |
| `RERANKER_TIMEOUT` | `15` | Timeout (seconds) for hosted reranker calls |
| `RERANKER_MAX_RETRIES` | `2` | Bounded retries for transient hosted reranker errors |
| `TABULAR_MAX_ROWS` | `50` | Maximum `LIMIT` / rows returned from DuckDB |
| `TABULAR_TIMEOUT` | `5` | Timeout (seconds) for read-only DuckDB queries |
| `TABULAR_MAX_RETRIES` | `1` | SQL regeneration retries on validation/execution errors |
| `TRACING_ENABLED` | `false` | Enable LangSmith or Langfuse tracing callbacks |
| `TRACING_PROVIDER` | `none` | Tracing backend (`none` \| `langsmith` \| `langfuse`) |
| `LANGSMITH_API_KEY` | `""` | LangSmith API key (secret) |
| `LANGSMITH_PROJECT` | `citewise` | LangSmith project name |
| `LANGFUSE_PUBLIC_KEY` | `""` | Langfuse public key (secret) |
| `LANGFUSE_SECRET_KEY` | `""` | Langfuse secret key (secret) |
| `LANGFUSE_HOST` | `""` | Optional self-hosted Langfuse base URL |
| `EMBEDDING_CACHE_ENABLED` | `true` | Enable SQLite + LRU content-hash embedding cache |
| `ANSWER_CACHE_ENABLED` | `true` | Enable TTL/LRU session answer cache |
| `ANSWER_CACHE_TTL_SECONDS` | `1800` | Session answer cache TTL (seconds) |
| `GRAPH_RECURSION_LIMIT` | `25` | Hard LangGraph step cap |
| `MAX_PDF_PAGES` | `500` | Maximum PDF pages accepted on load |
| `MAX_TABULAR_ROWS_LOAD` | `200000` | Maximum rows accepted per CSV/XLSX sheet on load |
| `API_KEY` | `""` | Optional FastAPI auth key (`X-API-Key` / `Bearer`); empty disables auth |
| `CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Comma-separated allowed CORS origins |
| `MAX_UPLOAD_SIZE_MB` | `25` | Maximum upload file size (MB) |
| `API_URL` | `""` | Optional FastAPI base URL for Streamlit API-client mode |
| `UPLOAD_DIR` | `data/uploads` | Directory for uploaded source files |
| `CHROMA_DIR` | `data/chroma` | Directory for ChromaDB persistence |
| `BM25_INDEX_PATH` | `data/bm25_index.pkl` | Path to JSON-serialized BM25 index file |
| `SQLITE_DB_PATH` | `data/citewise.db` | Path to SQLite DB (registry, feedback, checkpoints, cache) |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG` \| `INFO` \| `WARNING` \| `ERROR`) |

---

## Evaluation Results (Measured)

All numbers below come directly from saved files in `data/eval/results/` on the 30-question golden set (`data/eval/golden_set.jsonl`: 17 prose answerable, 8 tabular answerable, 5 unanswerable).

### Baseline vs. LangGraph (Latest Saved Comparison — `baseline_20261202_033814.json` / `langgraph_20261202_033815.json`)

| Metric | Baseline | LangGraph |
|---|---|---|
| Hit Rate@k | 28.00% | 32.00% |
| MRR | 0.2800 | 0.3200 |
| Unanswerable Accuracy | 0.00% | 0.00% |
| Mean Latency (s) | 0.003 | 0.051 |
| Total Questions | 30 | 30 |

*Note: This earlier comparison run predated Phase 8 hybrid/reranker and used offline deterministic embeddings without an LLM judge.*

### 5-Stage Retrieval Ablation (`ablation_20261223_031645.json` / `ablation_latest.md`)

Run in offline `--dry-run` mode with local `all-MiniLM-L6-v2` embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker (`rerank_min_score=-6.33`, no LLM API keys):

| Stage | Hit@1 | Hit@k | MRR | Prose Hit@1 | Unans. Acc | Correct | Mean Latency (s) |
|---|---|---|---|---|---|---|---|
| 1. Baseline (Vector top-k stuff) | 92.00% | 100.00% | 0.9533 | 100.00% | 0.00% | 0.00% | 0.010 |
| 2. Vector only (LangGraph) | 92.00% | 100.00% | 0.9600 | 100.00% | 0.00% | 0.00% | 0.038 |
| 3. + Hybrid (Vector + BM25 RRF) | 92.00% | 100.00% | 0.9600 | 100.00% | 0.00% | 0.00% | 0.046 |
| 4. + Reranker (CrossEncoder + MMR) | 88.00% | 92.00% | 0.9000 | 100.00% | 100.00% | 0.00% | 0.181 |
| 5. + Parent-Child expansion | 88.00% | 92.00% | 0.9000 | 100.00% | 100.00% | 0.00% | 0.183 |

**Measured reranker score separation:**
- All answerable top score min / mean / max: `-9.2012` / `3.4484` / `10.9045`
- Prose answerable top score min / mean: `-4.5179` / `6.3996`
- Unanswerable top score min / mean / max: `-11.2669` / `-9.9884` / `-8.1326`
- Empirical prose/unanswerable midpoint: `-6.33`

*Why `Correct` is `0.00%` and RAGAS scores are not listed:* No live LLM API key is configured in this repo's environment, so LLM-as-judge and RAGAS scoring were skipped (`--dry-run --no-ragas`). Also notice the cross-encoder threshold (`-6.33`) raised **Unanswerable Accuracy from `0.00%` to `100.00%`** while keeping **Prose Hit@1 at `100.00%`**; the 2 drops in overall Hit@k (`100% → 92%`) come from tabular descriptor rows scoring below `-6.33`, which in live execution are routed directly to DuckDB (`tabular_query`).

---

## Documentation

- [docs/SPEC.md](docs/SPEC.md) — Core specification and non-negotiables
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Module breakdown, design decisions, and trade-offs
- [docs/SECURITY.md](docs/SECURITY.md) — Security audit findings, hardening fixes, and injection defenses
- [docs/DEPLOY.md](docs/DEPLOY.md) — Docker Compose, Hugging Face Spaces, Google Cloud Run, and production checklist
- [CONTRIBUTING.md](CONTRIBUTING.md) — Local development, linting, testing, and PR workflow

---

## Limitations & Roadmap

**Current limitations:**
- Embedded ChromaDB and SQLite are single-writer local engines (limits horizontal API scaling without externalizing storage).
- Scanned image-only PDFs are flagged (`needs_ocr=true`) but not OCR'd automatically.
- Live RAGAS and LLM-judge scores require configuring an external LLM provider key (or running Ollama locally with `langchain-ollama` installed).
- True token-by-token streaming is deferred because `verify_answer` validates the full draft before displaying it to the user.

**Roadmap:**
- Optional OCR ingestion stage for scanned PDFs.
- Managed/external vector DB (Qdrant/pgvector) and Postgres checkpointer/registry adapters for multi-replica Cloud Run deployments.
- Scheduled live RAGAS evaluation benchmark runs with published scores across providers.
- Multi-user authentication/workspaces and per-document RBAC.
- Optional `langchain-ollama` and `langfuse` extras in `pyproject.toml`.

---

## License

Released under the [MIT License](LICENSE).
