"""Application settings loaded from environment / .env file."""

from pathlib import Path

from pydantic import Field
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
    google_api_key: str = Field(default="", description="Google AI API key")
    openai_api_key: str = Field(default="", description="OpenAI API key")
    anthropic_api_key: str = Field(default="", description="Anthropic API key")

    # ── Model names ──
    llm_model_name: str = Field(default="gemini-2.0-flash")
    fast_model_name: str = Field(
        default="gemini-2.0-flash-lite",
        description="Small/fast model for routing and grading",
    )
    embedding_model_name: str = Field(default="models/text-embedding-004")
    web_search_provider: str = Field(
        default="tavily",
        description="tavily | duckduckgo",
    )
    web_search_timeout: int = Field(
        default=10,
        description="Timeout in seconds for web search requests",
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
    rerank_min_score: float | None = Field(default=None, description="Tuned later")

    # ── Tavily ──
    tavily_api_key: str = Field(default="")

    # ── Paths ──
    upload_dir: Path = Field(default=Path("data/uploads"))
    chroma_dir: Path = Field(default=Path("data/chroma"))
    bm25_index_path: Path = Field(default=Path("data/bm25_index.pkl"))
    sqlite_db_path: Path = Field(default=Path("data/citewise.db"))

    # ── Logging ──
    log_level: str = Field(default="INFO")


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
