"""LLM and embedding factory functions, switched by environment variables."""

from __future__ import annotations

from typing import cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from citewise.config import Settings, get_settings


def _make_llm(provider: str, model_name: str, settings: Settings) -> BaseChatModel:
    """Internal helper: instantiate a chat model for a provider + model name."""
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.google_api_key,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=SecretStr(settings.openai_api_key),
        )
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return cast(
            BaseChatModel,
            ChatAnthropic(
                model=model_name,
                api_key=settings.anthropic_api_key,
            ),
        )
    elif provider == "ollama":
        from langchain_ollama import ChatOllama

        return cast(
            BaseChatModel,
            ChatOllama(
                model=model_name,
                base_url=settings.ollama_base_url,
            ),
        )
    else:
        raise ValueError(
            f"Unknown LLM provider={provider!r}. "
            "Choose from: google, openai, anthropic, ollama."
        )


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """Return a chat model for the configured provider."""
    s = settings or get_settings()
    return _make_llm(s.llm_provider.lower(), s.llm_model_name, s)


def get_fast_llm(settings: Settings | None = None) -> BaseChatModel:
    """Return a small/fast chat model used for routing and grading."""
    s = settings or get_settings()
    return _make_llm(s.llm_provider.lower(), s.fast_model_name, s)


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Return an embedding model for the configured provider."""
    s = settings or get_settings()
    provider = s.embedding_provider.lower()

    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=s.embedding_model_name,
            api_key=SecretStr(s.google_api_key),
        )
    elif provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=s.embedding_model_name,
            api_key=SecretStr(s.openai_api_key),
        )
    elif provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return cast(
            Embeddings,
            OllamaEmbeddings(
                model=s.embedding_model_name,
                base_url=s.ollama_base_url,
            ),
        )
    else:
        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER={provider!r}. "
            "Choose from: google, openai, ollama."
        )
