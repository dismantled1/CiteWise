"""Application settings loaded from environment / .env file."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All CiteWise configuration.  Values come from env vars / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Provider selection ──
    llm_provider: str = Field(default="google", description="google | openai | anthropic | ollama")
    embedding_provider: str = Field(default="google", description="google | openai | ollama")

    # ── API keys (optional; only the active provider is required) ──
    google_api_key: str = Field(default="", repr=False, description="Google AI API key")
    openai_api_key: str = Field(default="", repr=False, description="OpenAI API key")
    anthropic_api_key: str = Field(default="", repr=False, description="Anthropic API key")

    # ── Model names & provider resilience ──
    llm_model_name: str = Field(default="gemini-2.0-flash")
    fast_model_name: str = Field(
        default="gemini-2.0-flash-lite",
        description="Small/fast model for routing and grading",
    )
    ollama_model_name: str = Field(
        default="llama3.2",
        description="Default local Ollama model name used when LOCAL_MODE=true",
    )
    llm_timeout: int = Field(
        default=60,
        ge=1,
        le=300,
        description="Timeout in seconds for LLM and embedding API calls",
    )
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum retries for transient LLM/embedding API failures",
    )
    embedding_model_name: str = Field(default="models/text-embedding-004")
    web_search_provider: str = Field(
        default="tavily",
        description="tavily | duckduckgo",
    )
    web_search_timeout: int = Field(
        default=10,
        ge=1,
        le=60,
        description="Timeout in seconds for web search requests",
    )
    web_search_max_retries: int = Field(
        default=2,
        ge=0,
        le=4,
        description="Maximum retries for transient web search failures",
    )

    # ── Fully local mode ──
    local_mode: bool = Field(
        default=False,
        description="Force Ollama LLM, local sentence-transformers embeddings, and web off",
    )

    # ── Ollama ──
    ollama_base_url: str = Field(default="http://localhost:11434")

    # ── Retrieval thresholds (from SPEC) ──
    chunk_size: int = Field(default=900)
    chunk_overlap: int = Field(default=120)
    top_k_candidates: int = Field(default=25)
    top_k_final: int = Field(default=5)
    min_relevant_docs: int = Field(default=2)
    max_retrieval_retries: int = Field(default=2)
    max_generation_retries: int = Field(default=2)
    web_fallback_enabled: bool = Field(default=True)
    rerank_min_score: float | None = Field(
        default=None,
        description=(
            "Explicit min top reranker score override; when None, uses "
            "local_rerank_min_score for the local cross-encoder only"
        ),
    )
    local_rerank_min_score: float = Field(
        default=-6.33,
        description=("Default logit threshold calibrated for cross-encoder/ms-marco-MiniLM-L-6-v2"),
    )
    offline_eval_embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Local sentence-transformers model used during offline ablation eval",
    )

    @property
    def effective_rerank_min_score(self) -> float | None:
        """Return active rerank score threshold matching the configured provider."""
        if self.rerank_min_score is not None:
            return self.rerank_min_score
        if self.reranker_provider.lower() == "local":
            return self.local_rerank_min_score
        return None

    # ── Retrieval pipeline feature flags & tuning ──
    use_hybrid: bool = Field(
        default=True,
        description="Combine vector search and BM25 with reciprocal rank fusion",
    )
    use_reranker: bool = Field(
        default=True,
        description="Rerank candidate chunks with a cross-encoder model",
    )
    use_parent_child: bool = Field(
        default=True,
        description="Expand matched child chunks to their parent sections",
    )
    rrf_k: int = Field(default=60, ge=1, description="RRF smoothing constant k")
    mmr_lambda: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="MMR relevance vs diversity trade-off (1.0 = pure relevance)",
    )
    mmr_similarity_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Similarity threshold above which near-duplicate chunks are dropped",
    )
    reranker_provider: str = Field(
        default="local",
        description="local (sentence-transformers CrossEncoder) | cohere | jina | api",
    )
    reranker_model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model name for local or hosted reranking",
    )
    reranker_api_key: str = Field(
        default="",
        repr=False,
        description="API key for hosted reranker (Cohere / Jina / custom)",
    )
    reranker_api_url: str = Field(
        default="",
        description="Custom URL for hosted reranker API",
    )
    reranker_timeout: int = Field(
        default=15,
        ge=1,
        le=120,
        description="Timeout in seconds for hosted reranker API requests",
    )
    reranker_max_retries: int = Field(
        default=2,
        ge=0,
        le=4,
        description="Maximum retries for transient hosted reranker failures",
    )

    # ── Tabular (DuckDB) query settings ──
    tabular_max_rows: int = Field(
        default=50,
        ge=1,
        le=1000,
        description="Maximum LIMIT / row count allowed for DuckDB tabular queries",
    )
    tabular_timeout: int = Field(
        default=5,
        ge=1,
        le=60,
        description="Timeout in seconds for read-only DuckDB query execution",
    )
    tabular_max_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Number of SQL regeneration retries after a SQL validation/execution error",
    )

    # ── Tavily ──
    tavily_api_key: str = Field(default="", repr=False)

    # ── Tracing (disabled by default) ──
    tracing_enabled: bool = Field(
        default=False,
        description="Enable LangSmith or Langfuse tracing callbacks",
    )
    tracing_provider: Literal["none", "langsmith", "langfuse"] = Field(
        default="none",
        description="Tracing backend when TRACING_ENABLED=true",
    )
    langsmith_api_key: str = Field(default="", repr=False)
    langsmith_project: str = Field(default="citewise")
    langfuse_public_key: str = Field(default="", repr=False)
    langfuse_secret_key: str = Field(default="", repr=False)
    langfuse_host: str = Field(default="")

    # ── Caching & safety caps ──
    embedding_cache_enabled: bool = Field(
        default=True,
        description="Cache embeddings keyed by sha256(provider:model:text)",
    )
    answer_cache_enabled: bool = Field(
        default=True,
        description="Cache repeated question answers within a session/thread",
    )
    answer_cache_ttl_seconds: int = Field(
        default=1800,
        ge=10,
        le=86400,
        description="TTL for cached session answers in seconds",
    )
    graph_recursion_limit: int = Field(
        default=25,
        ge=5,
        le=100,
        description="Hard LangGraph step cap to prevent unbounded loops",
    )
    max_pdf_pages: int = Field(default=500, ge=1, le=5000)
    max_tabular_rows_load: int = Field(default=200_000, ge=100, le=5_000_000)

    # ── FastAPI server & optional UI API mode ──
    api_key: str = Field(
        default="",
        repr=False,
        description="Optional API key required by FastAPI endpoints (empty disables auth)",
    )
    cors_origins: str = Field(
        default="http://localhost:8501,http://127.0.0.1:8501",
        description="Comma-separated allowed CORS origins for the FastAPI server",
    )
    max_upload_size_mb: int = Field(
        default=25,
        ge=1,
        le=500,
        description="Maximum allowed upload file size in MB for POST /documents",
    )
    api_url: str = Field(
        default="",
        description="Optional FastAPI base URL for Streamlit to call instead of local execution",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated ``cors_origins`` into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    # ── Paths ──
    upload_dir: Path = Field(default=Path("data/uploads"))
    chroma_dir: Path = Field(default=Path("data/chroma"))
    bm25_index_path: Path = Field(default=Path("data/bm25_index.pkl"))
    sqlite_db_path: Path = Field(default=Path("data/citewise.db"))

    @model_validator(mode="after")
    def _enforce_local_mode(self) -> Self:
        """Force strictly local providers and disable web fallback when ``LOCAL_MODE=true``."""
        if not self.local_mode:
            return self
        object.__setattr__(self, "llm_provider", "ollama")
        object.__setattr__(self, "embedding_provider", "local")
        object.__setattr__(self, "reranker_provider", "local")
        object.__setattr__(self, "web_fallback_enabled", False)
        if self.llm_model_name.startswith("gemini-"):
            object.__setattr__(self, "llm_model_name", self.ollama_model_name)
        if self.fast_model_name.startswith("gemini-"):
            object.__setattr__(self, "fast_model_name", self.ollama_model_name)
        return self

    # ── Logging ──
    log_level: str = Field(default="INFO")


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
