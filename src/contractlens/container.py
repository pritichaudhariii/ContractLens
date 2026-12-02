"""Wires configuration into concrete components. One place to construct the store, embedder,
LLM, reranker, ingestor and the compiled graph so the API, CLI and eval harness share it."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from contractlens.config import Settings, get_settings
from contractlens.embeddings import Embedder, build_embedder
from contractlens.foundry import FoundryClient, FoundryConfig
from contractlens.graph import ContractLens, GraphDeps
from contractlens.ingest.service import Ingestor
from contractlens.llm import LLM, build_llm
from contractlens.rerank import Reranker, build_reranker
from contractlens.store.base import DocumentStore
from contractlens.store.memory import InMemoryStore
from contractlens.store.pgvector import PgVectorStore

log = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    store: DocumentStore
    embedder: Embedder
    llm: LLM
    judge_llm: LLM
    reranker: Reranker
    ingestor: Ingestor
    lens: ContractLens

    def describe(self) -> dict[str, str | int]:
        return {
            "store": self.store.name,
            "embedding_provider": self.embedder.name,
            "embedding_dimension": self.embedder.dimension,
            "llm": f"{self.llm.name}:{self.llm.model}",
            "judge_llm": f"{self.judge_llm.name}:{self.judge_llm.model}",
            "reranker": self.reranker.name,
            "environment": self.settings.environment,
        }

    def close(self) -> None:
        self.store.close()


COMPAT = ("gemini", "openai", "openrouter", "groq", "deepseek", "ollama")


def _embedding_key(settings: Settings, provider: str) -> str | None:
    return settings.compat_api_key(provider) if provider in COMPAT else settings.voyage_api_key


def _build_llm(settings: Settings, provider: str, model: str | None, foundry: FoundryClient | None) -> LLM:
    if provider in COMPAT:
        return build_llm(
            provider,
            api_key=settings.compat_api_key(provider),
            model=model,
            base_url=settings.compat_base_url(provider),
            timeout_s=settings.llm_timeout_s,
        )
    return build_llm(provider, api_key=settings.anthropic_api_key, model=model, foundry=foundry)


def build_container(settings: Settings | None = None, *, store: DocumentStore | None = None) -> Container:
    settings = settings or get_settings()

    foundry = None
    if settings.foundry_configured:
        foundry = FoundryClient(
            FoundryConfig(
                endpoint=settings.azure_foundry_endpoint,
                api_key=settings.azure_foundry_api_key,
                api_style=settings.azure_foundry_api_style,
                api_version=settings.azure_foundry_api_version,
                timeout_s=settings.azure_foundry_timeout_s,
            )
        )

    embedding_provider = settings.resolved_embedding_provider
    embedder = build_embedder(
        embedding_provider,
        api_key=_embedding_key(settings, embedding_provider),
        model=settings.resolved_embedding_model,
        dimension=settings.embedding_dimension,
        foundry=foundry,
        base_url=settings.compat_base_url(embedding_provider) if embedding_provider in COMPAT else None,
        timeout_s=settings.llm_timeout_s,
    )
    if store is None:
        if settings.resolved_store_backend == "pgvector":
            assert settings.database_url, "DATABASE_URL is required for the pgvector store"
            store = PgVectorStore(settings.database_url, dimension=embedder.dimension)
        else:
            store = InMemoryStore()
    provider = settings.resolved_llm_provider
    llm = _build_llm(settings, provider, settings.resolved_llm_model, foundry)
    judge_llm = (
        llm
        if settings.resolved_judge_model == settings.resolved_llm_model
        else _build_llm(settings, provider, settings.resolved_judge_model, foundry)
    )
    reranker = build_reranker(settings.resolved_reranker, api_key=settings.voyage_api_key, model=settings.rerank_model)
    ingestor = Ingestor(store, embedder, chunk_size=settings.chunk_size_chars, overlap=settings.chunk_overlap_chars)
    lens = ContractLens(
        GraphDeps(
            store=store,
            embedder=embedder,
            llm=llm,
            reranker=reranker,
            top_k=settings.retrieval_top_k,
            candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            max_context_chars=settings.max_context_chars,
            answer_max_tokens=settings.answer_max_tokens,
        )
    )
    container = Container(settings, store, embedder, llm, judge_llm, reranker, ingestor, lens)
    log.info("ContractLens components: %s", container.describe())
    return container
