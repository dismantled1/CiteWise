# Deploying CiteWise

This guide covers running CiteWise locally with Docker Compose, shipping to **Hugging Face Spaces (Docker)**, shipping to **Google Cloud Run**, and operating it safely in production.

---

## 1. Local Quickstart (Docker Compose)

From a clean checkout, copy `.env.example` to `.env`, add your provider API key(s) (and optionally `API_KEY`), and start both services:

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY)
docker compose up --build -d
```

- **Streamlit UI:** http://localhost:8501 (connected to FastAPI via `API_URL=http://api:8000`)
- **FastAPI:** http://localhost:8000
- **Interactive API Docs:** http://localhost:8000/docs
- **Health Checks:** `GET /health` (API) and `GET /_stcore/health` (UI)

The `Dockerfile` pre-downloads `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` into `/opt/hf_cache` during the build stage, runs as non-root UID/GID `1000` (`citewise`), and persists state in named Docker volumes:

| Volume | Container Path | Contents |
|---|---|---|
| `citewise_chroma` | `/app/data/chroma` | ChromaDB vector store |
| `citewise_sqlite` | `/app/data/sqlite` | `citewise.db` (registry, feedback, checkpoints, embedding cache) + `bm25_index.pkl` (JSON) |
| `citewise_uploads` | `/app/data/uploads` | Uploaded source PDF/DOCX/TXT/CSV/XLSX files |
| `citewise_eval_results` | `/app/data/eval/results` | Saved eval JSON/Markdown reports |

> **Tip:** The SQLite directory (not the single `.db` file) is mounted so SQLite WAL/SHM sidecars persist safely and Docker never creates an empty directory where a file is expected.

To stop cleanly:

```bash
docker compose down          # keeps volumes
docker compose down -v       # WARNING: deletes all indexed data and feedback
```

> **Note:** For fully local mode inside Docker (`LOCAL_MODE=true`), install `langchain-ollama` in the image and point `OLLAMA_BASE_URL` at your host or sidecar Ollama service (for example `http://host.docker.internal:11434`).

---

## 2. Deploy to Hugging Face Spaces (Docker)

Hugging Face Spaces executes Docker containers as **UID 1000** and routes HTTP traffic to a single exposed port (`7860` by default). The CiteWise image already uses UID 1000 and switches cleanly via `PORT` and `APP_MODE`.

### Steps

1. **Create a new Space**
   - Go to https://huggingface.co/new-space
   - Select **Docker** as the Space SDK and **Blank** template.
   - Choose visibility (Private recommended if uploading private documents) and hardware (at least `2 vCPU / 16 GB RAM` if running the local reranker and embedding models comfortably).

2. **Add Space YAML metadata to `README.md`** (on the Space repository):

   ```yaml
   ---
   title: CiteWise
   emoji: 📚
   colorFrom: blue
   colorTo: indigo
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```

3. **Configure Variables and Secrets** in *Space Settings → Variables and secrets*:
   - **Variables:**
     - `APP_MODE=ui`
     - `PORT=7860`
     - `LLM_PROVIDER=google` (or `openai` / `anthropic`)
     - `EMBEDDING_PROVIDER=google` (or `openai` / `local`)
     - `USE_HYBRID=true`
     - `USE_RERANKER=true`
     - `USE_PARENT_CHILD=true`
     - `WEB_FALLBACK_ENABLED=false` (recommended default for public Spaces)
   - **Secrets:**
     - `GOOGLE_API_KEY` (or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`)
     - `TAVILY_API_KEY` (only if web fallback is enabled)
     - Optional: `LANGSMITH_API_KEY` / `LANGFUSE_SECRET_KEY` when `TRACING_ENABLED=true`

4. **Enable Persistent Storage (recommended)**
   - Free Space disks reset on restart/rebuild. In *Space Settings → Persistent storage*, attach `/data` and set:
     - `CHROMA_DIR=/data/chroma`
     - `SQLITE_DB_PATH=/data/sqlite/citewise.db`
     - `BM25_INDEX_PATH=/data/sqlite/bm25_index.pkl`
     - `UPLOAD_DIR=/data/uploads`

5. **Push the repository to your Space remote**:

   ```bash
   git remote add hf https://huggingface.co/spaces/<your-user>/<your-space>
   git push hf main
   ```

6. Wait for the Docker build to finish and confirm the Space health status turns **Running**.

> **Security tip:** For a public HF Space, leave `API_KEY` unset on the standalone `APP_MODE=ui` container (it does not expose FastAPI) and restrict who can upload documents or enable Space privacy/access control so strangers cannot spend your LLM API quota.

---

## 3. Deploy to Google Cloud Run

Cloud Run runs stateless containers listening on `0.0.0.0:$PORT` (default `8080`). You can deploy **FastAPI** (`APP_MODE=api`) and **Streamlit** (`APP_MODE=ui` pointing `API_URL` at the FastAPI service URL) as two separate Cloud Run services.

### Steps

1. **Set project variables and enable APIs**:

   ```bash
   export PROJECT_ID="your-gcp-project-id"
   export REGION="us-central1"
   export REPO="citewise"
   export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/citewise:v1"

   gcloud config set project "${PROJECT_ID}"
   gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
     cloudbuild.googleapis.com secretmanager.googleapis.com storage.googleapis.com
   ```

2. **Create Artifact Registry repository and build/push the image**:

   ```bash
   gcloud artifacts repositories create "${REPO}" \
     --repository-format=docker --location="${REGION}"

   gcloud builds submit --tag "${IMAGE}" .
   ```

3. **Store secrets in Secret Manager** (never pass keys directly in CLI args or image layers):

   ```bash
   printf '%s' "${GOOGLE_API_KEY}" | gcloud secrets create citewise-google-api-key --data-file=-
   printf '%s' "$(openssl rand -hex 32)" | gcloud secrets create citewise-api-key --data-file=-
   ```

4. **Create a GCS bucket for backup / FUSE persistence** (see caveats below):

   ```bash
   export DATA_BUCKET="${PROJECT_ID}-citewise-data"
   gcloud storage buckets create "gs://${DATA_BUCKET}" --location="${REGION}" \
     --uniform-bucket-level-access
   ```

5. **Deploy the FastAPI backend (`citewise-api`)**:

   ```bash
   gcloud run deploy citewise-api \
     --image "${IMAGE}" \
     --region "${REGION}" \
     --port 8080 \
     --cpu 2 \
     --memory 4Gi \
     --timeout 300 \
     --min-instances 0 \
     --max-instances 1 \
     --execution-environment gen2 \
     --add-volume name=citewise-data,type=cloud-storage,bucket="${DATA_BUCKET}" \
     --add-volume-mount volume=citewise-data,mount-path=/mnt/data \
     --set-env-vars "APP_MODE=api,PORT=8080,LLM_PROVIDER=google,EMBEDDING_PROVIDER=google,CHROMA_DIR=/mnt/data/chroma,SQLITE_DB_PATH=/mnt/data/sqlite/citewise.db,BM25_INDEX_PATH=/mnt/data/sqlite/bm25_index.pkl,UPLOAD_DIR=/mnt/data/uploads,CORS_ORIGINS=https://<your-ui-url>" \
     --set-secrets "GOOGLE_API_KEY=citewise-google-api-key:latest,API_KEY=citewise-api-key:latest" \
     --allow-unauthenticated
   ```

   *(Remove `--allow-unauthenticated` and use IAM auth if only internal callers should reach `citewise-api`.)*

6. **Deploy the Streamlit UI (`citewise-ui`)** pointing at `citewise-api`:

   ```bash
   export API_SERVICE_URL="$(gcloud run services describe citewise-api --region "${REGION}" --format='value(status.url)')"

   gcloud run deploy citewise-ui \
     --image "${IMAGE}" \
     --region "${REGION}" \
     --port 8080 \
     --cpu 1 \
     --memory 2Gi \
     --timeout 300 \
     --min-instances 0 \
     --max-instances 2 \
     --set-env-vars "APP_MODE=ui,PORT=8080,API_URL=${API_SERVICE_URL},WEB_FALLBACK_ENABLED=false" \
     --set-secrets "API_KEY=citewise-api-key:latest" \
     --allow-unauthenticated
   ```

7. Update `CORS_ORIGINS` on `citewise-api` with the deployed `citewise-ui` URL if browser clients call the API directly.

### Ephemeral Storage on Cloud Run: How Persistence Works & Limitations

Cloud Run container filesystems are **ephemeral** — anything written to `/app/data` is lost whenever an instance scales to zero, restarts, or deploys a new revision.

How persistence works for CiteWise stores on Cloud Run:

- **Uploads & JSON BM25 index (`UPLOAD_DIR`, `BM25_INDEX_PATH`)**: A Cloud Storage (GCS) FUSE volume mount (`/mnt/data`) persists uploaded files and the atomic JSON BM25 file across restarts.
- **ChromaDB (`CHROMA_DIR`)**: ChromaDB relies on local POSIX file locking and SQLite (`chroma.sqlite3`) + HNSW segment files. Mounting GCS FUSE works **only with `--max-instances 1`** (single writer) and higher I/O latency. For production scale, move to a dedicated managed vector database (e.g., Chroma server on GCE/GKE, Qdrant Cloud, or pgvector on Cloud SQL).
- **SQLite (`SQLITE_DB_PATH`)**: **Do not rely on GCS FUSE for live SQLite WAL writes under concurrency.** GCS is object storage and does not support full POSIX `fcntl`/byte-range locking or low-latency fsyncs required by SQLite. Recommended production options:
  1. Single-instance hobby/demo deployment: keep SQLite on local ephemeral `/tmp/citewise.db` and run **Litestream** as a sidecar replicating WAL segments to GCS and restoring on startup (expect up to a few seconds of RPO on hard crash).
  2. Multi-instance production deployment: migrate the document registry, feedback table, and LangGraph checkpointer to **Cloud SQL for PostgreSQL** (via `langgraph-checkpoint-postgres`).

**Remaining limitation on Cloud Run:** Because both embedded ChromaDB and SQLite are single-writer local-file engines, you **cannot safely run `--max-instances > 1` on `citewise-api` with shared file storage**. Horizontal scaling requires externalizing the vector store and relational database.

---

## 4. Production Checklist

### Required & Key Environment Variables

| Variable | Required? | Default | Notes |
|---|---|---|---|
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | Yes (unless `LOCAL_MODE=true`) | `""` | Match active `LLM_PROVIDER` and `EMBEDDING_PROVIDER` |
| `API_KEY` | Strongly recommended for API | `""` | Empty disables auth; generate with `openssl rand -hex 32` |
| `CORS_ORIGINS` | Yes if called from browsers | `http://localhost:8501,http://127.0.0.1:8501` | Exact origins only; avoid `*` in production |
| `MAX_UPLOAD_SIZE_MB` | Recommended | `25` | Enforce same limit at reverse proxy (`client_max_body_size`) |
| `WEB_FALLBACK_ENABLED` | Optional | `true` (API/CLI), `false` (UI) | Set `false` to strictly restrict answers to indexed docs |
| `TAVILY_API_KEY` | If `web_search_provider=tavily` | `""` | Switch to `WEB_SEARCH_PROVIDER=duckduckgo` if unset |
| `TRACING_ENABLED` / `TRACING_PROVIDER` | Optional | `false` / `none` | `langsmith` or `langfuse` + matching API keys |
| `LOCAL_MODE` | Optional | `false` | Forces Ollama + local embeddings + web fallback off |
| `EMBEDDING_CACHE_ENABLED` | Recommended | `true` | Content-hash SQLite cache avoids duplicate embedding calls |
| `ANSWER_CACHE_ENABLED` | Recommended | `true` | Session TTL cache invalidated on upload/delete |
| `LOG_LEVEL` | Optional | `INFO` | Set `INFO` or `WARNING` in prod (secrets/queries are redacted) |

Additional production checks:
- Terminate TLS at your reverse proxy / load balancer / Cloud Run ingress.
- Enforce rate limiting on `POST /ask`, `POST /ask/stream`, and `POST /documents`.
- Keep containers non-root (`USER citewise`) and do not mount the Docker socket.
- Pin image digests when promoting to production.

### Key Rotation

1. **Provider keys (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TAVILY_API_KEY`)**:
   - Create a **new** key in the provider console (leave the old key active).
   - Update `.env` (Compose), Space Secrets (HF), or Secret Manager (`gcloud secrets versions add ... --data-file=-`) and roll a new revision (`docker compose up -d --force-recreate` or `gcloud run services update`).
   - Verify `GET /health` and a test `POST /ask`, then revoke the old key.
2. **CiteWise `API_KEY`**:
   - Generate a new value: `openssl rand -hex 32`.
   - Update both `api` and `ui` secrets/env simultaneously (brief restart required because single-key comparison is used).
   - Confirm old key returns `401 Unauthorized` and new key succeeds.

### Rebuild the Index from Scratch

Use this after changing `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL_NAME`, upgrading `CHUNK_SIZE`, or recovering from a corrupted store (while preserving `data/uploads/` and user feedback):

```bash
# 1. Stop writers
docker compose stop api ui

# 2. Clear derived vector & BM25 stores (keeps uploads and SQLite feedback)
docker run --rm -v citewise_citewise_chroma:/chroma -v citewise_citewise_sqlite:/sqlite alpine \
  sh -c "rm -rf /chroma/* /sqlite/bm25_index.pkl"

# 3. Restart API and re-index every file inside /app/data/uploads
docker compose start api
docker compose exec api python -c "
from pathlib import Path
from citewise.config import get_settings
from citewise.ingestion.indexer import Indexer
from citewise.ingestion.registry import DocumentRegistry
from citewise.llm import get_embeddings
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.vector_store import ChromaStore

s = get_settings()
chroma = ChromaStore(embedding_fn=get_embeddings(s), settings=s)
bm25 = BM25Index(persist_path=s.bm25_index_path, settings=s)
reg = DocumentRegistry(db_path=s.sqlite_db_path)
idx = Indexer(chroma, bm25, reg, settings=s)
for p in sorted(Path(s.upload_dir).iterdir()):
    if p.is_file():
        print(p.name, '->', idx.index_file(p, force=True), 'chunks')
reg.close()
"

# 4. Restart UI
docker compose start ui
```

### Backup & Restore Commands

**Safe online SQLite snapshot (do not `cp` a live WAL database):**

```bash
mkdir -p backups
docker compose exec -T api python -c "
import sqlite3
src = sqlite3.connect('/app/data/sqlite/citewise.db')
dst = sqlite3.connect('/app/data/sqlite/citewise.backup.db')
src.backup(dst)
dst.close(); src.close()
"
```

**Full backup (Compose named volumes):**

```bash
TS=$(date +%Y%m%d_%H%M%S)
docker compose stop api ui
for vol in citewise_chroma citewise_sqlite citewise_uploads citewise_eval_results; do
  docker run --rm \
    -v "citewise_${vol}:/data:ro" \
    -v "$(pwd)/backups:/backup" \
    alpine tar -czf "/backup/${vol}_${TS}.tar.gz" -C /data .
done
docker compose start api ui
```

**Restore from backup archives:**

```bash
TS="20261223_120000"  # replace with your archive timestamp
docker compose stop api ui
for vol in citewise_chroma citewise_sqlite citewise_uploads citewise_eval_results; do
  docker run --rm \
    -v "citewise_${vol}:/data" \
    -v "$(pwd)/backups:/backup:ro" \
    alpine sh -c "rm -rf /data/* && tar -xzf /backup/${vol}_${TS}.tar.gz -C /data && chown -R 1000:1000 /data"
done
docker compose start api ui
```

**Cloud Storage backup copy (when using GCS):**

```bash
gcloud storage rsync -r "gs://${DATA_BUCKET}" "gs://${DATA_BUCKET}-backups/$(date +%Y%m%d)"
```
