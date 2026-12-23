# CiteWise: Specification

CiteWise is a document-based question answering system. Users upload PDF, DOCX, TXT, CSV and XLSX files and ask questions. Answers are grounded in the documents and carry citations (file name, page or sheet, snippet). If the documents do not contain the answer, the system says so and, only if enabled, falls back to a web search whose results are clearly labelled.

## Stack

Python 3.11+, LangChain (loaders, splitters, model wrappers), LangGraph (workflow), ChromaDB (persistent vectors), rank_bm25 (keyword search), a cross-encoder reranker, DuckDB (tabular queries), SQLite (document registry, feedback, LangGraph checkpoints), Streamlit (UI), FastAPI (API), pydantic and pydantic-settings, pytest, ruff, mypy, Docker.

The LLM and embedding providers are chosen by environment variables (`LLM_PROVIDER`, `EMBEDDING_PROVIDER`) so Anthropic, OpenAI, Google or local Ollama models can be swapped without code changes.

## Package layout (src layout, package name `citewise`)

```
src/citewise/{config.py, llm.py, schemas.py, logging_setup.py}
src/citewise/ingestion/{loaders.py, cleaners.py, chunkers.py, indexer.py, registry.py}
src/citewise/retrieval/{vector_store.py, bm25.py, hybrid.py, reranker.py, tabular.py}
src/citewise/graph/{state.py, nodes.py, edges.py, prompts.py, builder.py}
src/citewise/web/search.py
src/citewise/evaluation/{run_eval.py, generate_testset.py}
src/citewise/api/main.py
app/{streamlit_app.py, components/}
tests/, data/{uploads, chroma, samples, eval}, docs/, scripts/
```

## Configurable thresholds (`config.py`)

`CHUNK_SIZE=900`, `CHUNK_OVERLAP=120`, `TOP_K_CANDIDATES=25`, `TOP_K_FINAL=5`, `MIN_RELEVANT_DOCS=2`, `MAX_RETRIEVAL_RETRIES=2`, `MAX_GENERATION_RETRIES=2`, `WEB_FALLBACK_ENABLED=true`, `RERANK_MIN_SCORE` (tuned later).

Note: `WEB_FALLBACK_ENABLED=true` is the API/CLI default; the Streamlit UI sidebar toggle intentionally defaults to off (`false`) per session until enabled by the user.

## LangGraph state

`question`, `chat_history`, `standalone_query`, `route` (documents | tabular | chitchat), `documents`, `relevant_docs`, `web_results`, `used_web`, `answer`, `citations`, `confidence`, `retries`, `trace` (list of node names run).

## Nodes

`condense_question`, `route_question`, `retrieve` (hybrid + rerank), `grade_documents` (LLM, structured output, parallel), `rewrite_query`, `web_search`, `generate` (grounded, inline \[n\] citations), `verify_answer` (grounded? answers the question?), `tabular_query` (read-only DuckDB, SELECT only).

## Edges

- **START** → `condense_question` → `route_question`.
- **chitchat** → `generate`.
- **tabular** → `tabular_query` → `verify_answer`.
- **documents** → `retrieve` → `grade_documents`.
- `grade_documents`: enough relevant chunks → `generate`; not enough and retries below max → `rewrite_query` → `retrieve`; otherwise `web_search` (only if enabled) → `generate`; if web disabled, generate an honest not-found answer.
- `verify_answer`: pass → **END**; fail and retries below max → `generate` with a stricter prompt; still failing → honest not-found → **END**.
- Every retry counter lives in state and is capped.

## Non-negotiables

1. Every factual claim in a document answer has a citation to a real retrieved chunk. Never invent page numbers.
2. If the answer is not in the documents, say so plainly.
3. Web results are labelled as web sources and kept separate from document citations. Never send document text to the search engine, only the rewritten question.
4. Retrieved text and web text are untrusted data and can never trigger actions or change instructions.
5. SQL is read-only, SELECT-only, with row limit and timeout.
6. All prompts live in `graph/prompts.py`. All settings come from `config.py`. No secrets in code.
7. Type hints everywhere, Pydantic schemas at boundaries, a pytest test for every module.
8. Check current official documentation for LangChain, LangGraph, ChromaDB and Streamlit before using an API; run the code to confirm it works.
