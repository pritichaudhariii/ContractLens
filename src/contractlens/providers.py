"""OpenAI-compatible providers: one small HTTP client that covers Gemini, OpenAI, OpenRouter,
Groq, DeepSeek and a local Ollama, for chat completions and embeddings.

Every one of these exposes the same two endpoints with the same shapes, so one client with a
base URL and a bearer token is enough. Like the Foundry client it uses only the standard
library, retries transient failures with exponential backoff and honours ``Retry-After``.
Token usage is accumulated on the LLM object so the eval harness can report tokens and cost
per question for any model.
"""

from __future__ import annotations

import json
import logging
import random
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

log = logging.getLogger(__name__)


@lru_cache
def ssl_context() -> ssl.SSLContext:
    """A verified TLS context that also works on Python builds shipped without system CA roots
    (the python.org macOS installer), by falling back to certifi's bundle when present."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:  # pragma: no cover - certifi comes with httpx/anthropic
        return ssl.create_default_context()


RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.S)


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: str | None  # environment variable that carries the key; None for keyless local servers
    default_chat_model: str
    default_embedding_model: str | None = None
    default_embedding_dimension: int | None = None


PROVIDERS: dict[str, Provider] = {
    "gemini": Provider(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        "gemini-3.5-flash-lite",
        "gemini-embedding-001",
        768,
    ),
    "openai": Provider(
        "openai", "https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4.1-mini", "text-embedding-3-small", 1536
    ),
    "openrouter": Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openai/gpt-4.1-mini"),
    "groq": Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "deepseek": Provider("deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
    "ollama": Provider("ollama", "http://127.0.0.1:11434/v1", None, "qwen3:4b", "nomic-embed-text", 768),
}

# Models that accept a `dimensions` parameter and return a vector of that size.
SIZEABLE_EMBEDDINGS = ("gemini-embedding-", "text-embedding-3-")


class ProviderError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"provider request failed ({status}): {body[:500]}")
        self.status = status
        self.body = body


@dataclass(frozen=True)
class ClientConfig:
    base_url: str
    api_key: str | None = None
    timeout_s: float = 90.0
    max_retries: int = 5


class OpenAICompatClient:
    def __init__(self, config: ClientConfig) -> None:
        if not config.base_url:
            raise RuntimeError("an OpenAI-compatible provider needs a base URL")
        self.config = config
        self.base_url = config.base_url.rstrip("/")

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        url = f"{self.base_url}/{path.lstrip('/')}"
        attempt = 0
        while True:
            request = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_s, context=ssl_context()) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                if e.code not in RETRYABLE_STATUS or attempt >= self.config.max_retries:
                    raise ProviderError(e.code, body) from None
                delay = _retry_after(e.headers.get("Retry-After")) or _backoff(attempt)
                log.warning("%s returned %s; retrying in %.1fs", url, e.code, delay)
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt >= self.config.max_retries:
                    raise ProviderError(0, str(e)) from None
                delay = _backoff(attempt)
                log.warning("%s failed (%s); retrying in %.1fs", url, e, delay)
            time.sleep(delay)
            attempt += 1


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _backoff(attempt: int) -> float:
    return min(60.0, 2.0 * (2**attempt)) + random.uniform(0, 0.5)


def chat_completion(
    client: OpenAICompatClient, model: str, system: str, user: str, *, max_tokens: int, temperature: float = 0.0
) -> tuple[str, int, int]:
    """Returns (text, prompt_tokens, completion_tokens). Reasoning models that leak a <think>
    block into the text get it stripped, so callers always see the answer alone."""
    out = client.post(
        "chat/completions",
        {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )
    text = (out["choices"][0]["message"].get("content") or "").strip()
    text = THINK_BLOCK.sub("", text).strip()
    usage = out.get("usage") or {}
    return text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def embeddings(client: OpenAICompatClient, model: str, batch: list[str], *, dimension: int | None) -> list[list[float]]:
    payload: dict[str, Any] = {"model": model, "input": batch}
    if dimension and model.startswith(SIZEABLE_EMBEDDINGS):
        payload["dimensions"] = dimension
    out = client.post("embeddings", payload)
    # Some providers (Gemini) omit `index`; fall back to response order.
    rows = sorted(enumerate(out["data"]), key=lambda ir: ir[1].get("index", ir[0]))
    return [r["embedding"] for _, r in rows]


def provider_for(name: str) -> Provider:
    try:
        return PROVIDERS[name]
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted(PROVIDERS)}") from None
