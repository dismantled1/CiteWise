"""LLM and embedding factory functions, switched by environment variables."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Literal, cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from citewise.cache import CachedEmbeddings
from citewise.config import Settings, get_settings

_LOCAL_EMB_CACHE: OrderedDict[str, Any] = OrderedDict()
_LOCAL_EMB_LOCK = threading.Lock()
_MAX_LOCAL_EMB_CACHE = 4


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Local dense embeddings via sentence-transformers (used in LOCAL_MODE and offline eval)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name

    def _get_model(self) -> Any:
        with _LOCAL_EMB_LOCK:
            cached = _LOCAL_EMB_CACHE.get(self._model_name)
            if cached is not None:
                _LOCAL_EMB_CACHE.move_to_end(self._model_name)
                return cached
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self._model_name)
            _LOCAL_EMB_CACHE[self._model_name] = model
            while len(_LOCAL_EMB_CACHE) > _MAX_LOCAL_EMB_CACHE:
                _LOCAL_EMB_CACHE.popitem(last=False)
            return model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._get_model().encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vecs]

    def embed_query(self, text: str) -> list[float]:
        vec = self._get_model().encode([text], normalize_embeddings=True)[0]
        return [float(x) for x in vec.tolist()]


def _make_llm(provider: str, model_name: str, settings: Settings) -> BaseChatModel:
    """Internal helper: instantiate a chat model with bounded timeout and retries."""
    timeout = float(settings.llm_timeout)
    max_retries = settings.llm_max_retries

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=SecretStr(settings.google_api_key),
            timeout=timeout,
            max_retries=max_retries,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=SecretStr(settings.openai_api_key),
            timeout=timeout,
            max_retries=max_retries,
        )
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return cast(
            BaseChatModel,
            ChatAnthropic(
                model=model_name,
                api_key=SecretStr(settings.anthropic_api_key),
                timeout=timeout,
                max_retries=max_retries,
            ),
        )
    elif provider == "ollama":
        from langchain_ollama import ChatOllama

        return cast(
            BaseChatModel,
            ChatOllama(
                model=model_name,
                base_url=settings.ollama_base_url,
                client_kwargs={"timeout": timeout},
            ),
        )
    else:
        raise ValueError(
            f"Unknown LLM provider={provider!r}. Choose from: google, openai, anthropic, ollama."
        )


def check_provider_credentials(
    settings: Settings,
    *,
    kind: Literal["llm", "embeddings"] = "llm",
    hint_suffix: str = "Set it in the environment or .env file.",
) -> tuple[bool, str | None]:
    """Return ``(ok, error_message)`` for the active LLM or embedding provider."""
    provider = (settings.llm_provider if kind == "llm" else settings.embedding_provider).lower()
    if provider in ("ollama", "local"):
        return True, None
    if provider == "google" and not settings.google_api_key.strip():
        return False, f"Google API key is not configured (GOOGLE_API_KEY). {hint_suffix}"
    if provider == "openai" and not settings.openai_api_key.strip():
        return False, f"OpenAI API key is not configured (OPENAI_API_KEY). {hint_suffix}"
    if provider == "anthropic" and kind == "llm" and not settings.anthropic_api_key.strip():
        return False, f"Anthropic API key is not configured (ANTHROPIC_API_KEY). {hint_suffix}"
    return True, None


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """Return a chat model for the configured provider."""
    s = settings or get_settings()
    return _make_llm(s.llm_provider.lower(), s.llm_model_name, s)


def get_fast_llm(settings: Settings | None = None) -> BaseChatModel:
    """Return a small/fast chat model used for routing and grading."""
    s = settings or get_settings()
    return _make_llm(s.llm_provider.lower(), s.fast_model_name, s)


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Return an embedding model (optionally wrapped in content-hash cache)."""
    s = settings or get_settings()
    provider = s.embedding_provider.lower()
    timeout = float(s.llm_timeout)
    base: Embeddings

    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        base = GoogleGenerativeAIEmbeddings(
            model=s.embedding_model_name,
            api_key=SecretStr(s.google_api_key),
            request_options={"timeout": timeout},
        )
        model_id = s.embedding_model_name
    elif provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        base = OpenAIEmbeddings(
            model=s.embedding_model_name,
            api_key=SecretStr(s.openai_api_key),
            timeout=timeout,
            max_retries=s.llm_max_retries,
        )
        model_id = s.embedding_model_name
    elif provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        base = cast(
            Embeddings,
            OllamaEmbeddings(
                model=s.embedding_model_name,
                base_url=s.ollama_base_url,
                client_kwargs={"timeout": timeout},
            ),
        )
        model_id = s.embedding_model_name
    elif provider == "local":
        model_id = s.offline_eval_embedding_model
        base = LocalSentenceTransformerEmbeddings(model_name=model_id)
    else:
        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER={provider!r}. Choose from: google, openai, ollama, local."
        )

    if s.embedding_cache_enabled:
        return CachedEmbeddings(
            base,
            namespace=f"{provider}:{model_id}",
            db_path=s.sqlite_db_path,
        )
    return base
