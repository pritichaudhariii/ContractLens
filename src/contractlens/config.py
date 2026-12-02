"""Application configuration, loaded from environment variables (and a local .env file)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

EMBEDDING_DIMENSIONS: dict[str, int] = {
    "hashing": 384,
    "voyage-law-2": 1024,
    "voyage-4": 1024,
    "voyage-4-lite": 1024,
    "voyage-4-large": 1024,
    "voyage-finance-2": 1024,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True)

    # ---- Service --------------------------------------------------------------
    app_name: str = "ContractLens"
    environment: Literal["development", "test", "production"] = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    api_key: str | None = Field(default=None, description="If set, requests must send X-API-Key")
    cors_origins: list[str] = ["*"]

    # ---- Storage ----------------------------------------------------------------
    database_url: str | None = Field(default=None, description="postgresql://user:pass@host:5432/db")
    store_backend: Literal["auto", "pgvector", "memory"] = "auto"

    # ---- Providers --------------------------------------------------------------
    # Azure AI Foundry is the primary provider for generation, embeddings and the eval judge.
    # Endpoint styles: "azure_openai" (https://<resource>.openai.azure.com, deployment names) or
    # "inference" (https://<resource>.services.ai.azure.com/models, any deployed model).
    azure_foundry_endpoint: str | None = None
    azure_foundry_api_key: str | None = None
    azure_foundry_api_style: Literal["azure_openai", "inference"] = "azure_openai"
    azure_foundry_api_version: str = "2024-10-21"
    azure_foundry_chat_deployment: str = "gpt-4o-mini"
    azure_foundry_judge_deployment: str | None = Field(
        default=None, description="Deployment for the eval judge; defaults to the chat deployment"
    )
    azure_foundry_embedding_deployment: str = "text-embedding-3-small"
    azure_foundry_embedding_dimension: int = 1536
    azure_foundry_timeout_s: float = 60.0

    # OpenAI-compatible providers (chat completions + embeddings): Gemini, OpenAI, OpenRouter,
    # Groq, DeepSeek, or a local Ollama. Setting a key is enough; the provider is picked from it.
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    openrouter_api_key: str | None = None
    groq_api_key: str | None = None
    deepseek_api_key: str | None = None
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    llm_base_url: str | None = Field(default=None, description="Override the provider's base URL (proxies, gateways)")
    llm_model: str | None = Field(default=None, description="Chat model for an OpenAI-compatible provider")
    llm_timeout_s: float = 90.0

    # Anthropic for generation, Voyage for embeddings and reranking.
    anthropic_api_key: str | None = None
    anthropic_model: str | None = None
    judge_model: str | None = Field(default=None, description="Model that grades answers; defaults to the chat model")
    llm_provider: Literal[
        "auto", "foundry", "anthropic", "gemini", "openai", "openrouter", "groq", "deepseek", "ollama", "fake"
    ] = "auto"

    voyage_api_key: str | None = None
    embedding_provider: Literal["auto", "foundry", "voyage", "gemini", "openai", "ollama", "hashing"] = "auto"
    embedding_model: str | None = Field(default=None, description="Defaults per provider, e.g. voyage-law-2")
    embedding_dimension_override: int | None = Field(
        default=None, alias="embedding_dimension", description="Vector size when the model supports choosing one"
    )
    reranker: Literal["auto", "voyage", "none"] = "auto"
    rerank_model: str = "rerank-2.5"

    # ---- Retrieval & generation ------------------------------------------------------
    chunk_size_chars: int = 1400
    chunk_overlap_chars: int = 200
    retrieval_top_k: int = 8
    retrieval_candidates: int = 24
    rrf_k: int = 60
    max_context_chars: int = 12000
    answer_max_tokens: int = 1024

    # ---- Eval ------------------------------------------------------------------------------
    eval_gold_path: str = "data/gold/questions.jsonl"
    eval_reports_dir: str = "reports"

    # ---- Derived ------------------------------------------------------------------------
    @property
    def foundry_configured(self) -> bool:
        return bool(self.azure_foundry_endpoint and self.azure_foundry_api_key)

    def compat_api_key(self, provider: str) -> str | None:
        """The key for an OpenAI-compatible provider; Ollama needs none."""
        return {
            "gemini": self.gemini_api_key,
            "openai": self.openai_api_key,
            "openrouter": self.openrouter_api_key,
            "groq": self.groq_api_key,
            "deepseek": self.deepseek_api_key,
            "ollama": None,
        }.get(provider)

    def compat_base_url(self, provider: str) -> str:
        from contractlens.providers import provider_for

        if self.llm_base_url:
            return self.llm_base_url
        return self.ollama_base_url if provider == "ollama" else provider_for(provider).base_url

    @property
    def resolved_llm_provider(self) -> str:
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.foundry_configured:
            return "foundry"
        if self.anthropic_api_key:
            return "anthropic"
        for name in ("gemini", "openai", "openrouter", "groq", "deepseek"):
            if self.compat_api_key(name):
                return name
        return "fake"

    @property
    def resolved_embedding_provider(self) -> str:
        if self.embedding_provider != "auto":
            return self.embedding_provider
        if self.foundry_configured:
            return "foundry"
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "voyage" if self.voyage_api_key else "hashing"

    @property
    def resolved_reranker(self) -> str:
        if self.reranker != "auto":
            return self.reranker
        return "voyage" if self.voyage_api_key else "none"

    @property
    def resolved_store_backend(self) -> str:
        if self.store_backend != "auto":
            return self.store_backend
        return "pgvector" if self.database_url else "memory"

    @property
    def resolved_embedding_model(self) -> str:
        from contractlens.providers import PROVIDERS

        provider = self.resolved_embedding_provider
        if provider == "foundry":
            return self.azure_foundry_embedding_deployment
        if provider in PROVIDERS:
            return self.embedding_model or PROVIDERS[provider].default_embedding_model or ""
        return self.embedding_model or "voyage-law-2"

    @property
    def embedding_dimension(self) -> int:
        from contractlens.providers import PROVIDERS

        provider = self.resolved_embedding_provider
        if provider == "hashing":
            return EMBEDDING_DIMENSIONS["hashing"]
        if provider == "foundry":
            return self.azure_foundry_embedding_dimension
        if self.embedding_dimension_override:
            return self.embedding_dimension_override
        if provider in PROVIDERS:
            return PROVIDERS[provider].default_embedding_dimension or 1024
        return EMBEDDING_DIMENSIONS.get(self.resolved_embedding_model, 1024)

    @property
    def resolved_llm_model(self) -> str | None:
        from contractlens.providers import PROVIDERS

        provider = self.resolved_llm_provider
        if provider == "foundry":
            return self.azure_foundry_chat_deployment
        if provider in PROVIDERS:
            return self.llm_model or PROVIDERS[provider].default_chat_model
        return self.anthropic_model

    @property
    def resolved_judge_model(self) -> str | None:
        if self.resolved_llm_provider == "foundry":
            return self.azure_foundry_judge_deployment or self.azure_foundry_chat_deployment
        return self.judge_model or self.resolved_llm_model


@lru_cache
def get_settings() -> Settings:
    return Settings()
