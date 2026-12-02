"""OpenAI-compatible providers against a local mock server (URL shape, bearer auth, retry on
429, token accounting, <think> stripping, embedding ordering and sizing), provider resolution
from keys, and the model-comparison table built from offline candidates."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from contractlens.config import Settings
from contractlens.embeddings import OpenAICompatEmbedder, build_embedder
from contractlens.evals.compare import Candidate, load_reports, run_compare, settings_for, to_markdown, write_reports
from contractlens.evals.gold import load_gold
from contractlens.evals.harness import load_thresholds
from contractlens.evals.judge import build_judge
from contractlens.evals.pricing import cost_usd, price_per_1m
from contractlens.llm import OpenAICompatLLM, build_llm
from contractlens.providers import PROVIDERS, ClientConfig, OpenAICompatClient, ProviderError

from .conftest import GOLD, offline_settings


class MockProvider(BaseHTTPRequestHandler):
    calls: list[dict] = []
    fail_first = 0

    def log_message(self, *args):
        pass

    def _send(self, status: int, payload: dict, headers: dict | None = None) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockProvider.calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if MockProvider.fail_first > 0:
            MockProvider.fail_first -= 1
            return self._send(429, {"error": "slow down"}, {"Retry-After": "0"})
        if self.path.endswith("/embeddings"):
            n = len(body["input"])
            dim = body.get("dimensions", 4)
            rows = [{"embedding": [float(i)] * dim} for i in range(n)]  # no `index`, like Gemini
            return self._send(200, {"data": rows})
        if body["messages"][-1]["content"] == "bad":
            return self._send(400, {"error": "bad request"})
        text = "<think>reasoning...</think>  The cap is $2,000,000 [1].  "
        return self._send(
            200, {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 12, "completion_tokens": 7}}
        )


@pytest.fixture()
def server():
    MockProvider.calls, MockProvider.fail_first = [], 0
    httpd = HTTPServer(("127.0.0.1", 0), MockProvider)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def test_chat_completion_url_auth_usage_and_think_stripping(server):
    llm = build_llm("gemini", api_key="k", model="gemini-3.5-flash-lite", base_url=server)
    assert isinstance(llm, OpenAICompatLLM) and llm.name == "gemini"
    out = llm.complete("sys", "What is the cap?", max_tokens=50)
    assert out == "The cap is $2,000,000 [1]."
    call = MockProvider.calls[-1]
    assert call["path"] == "/v1/chat/completions" and call["auth"] == "Bearer k"
    assert call["body"]["model"] == "gemini-3.5-flash-lite" and call["body"]["temperature"] == 0.0
    assert llm.usage() == (12, 7)
    llm.complete("sys", "again", max_tokens=50)
    assert llm.usage() == (24, 14)


def test_retries_on_429_then_fails_fast_on_400(server):
    client = OpenAICompatClient(ClientConfig(base_url=server, api_key="k", max_retries=3, timeout_s=5))
    MockProvider.fail_first = 2
    out = client.post("chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert out["choices"] and len(MockProvider.calls) == 3
    with pytest.raises(ProviderError) as err:
        client.post("chat/completions", {"model": "m", "messages": [{"role": "user", "content": "bad"}]})
    assert err.value.status == 400


def test_embeddings_batch_sizing_and_order(server):
    embedder = build_embedder("gemini", api_key="k", model="gemini-embedding-001", dimension=4, base_url=server)
    assert isinstance(embedder, OpenAICompatEmbedder)
    embedder.batch_size = 2
    vectors = embedder.embed_documents(["a", "b", "c"])
    assert [v[0] for v in vectors] == [0.0, 1.0, 0.0]  # two batches, response order kept
    assert all(len(v) == 4 for v in vectors)
    assert MockProvider.calls[0]["body"]["dimensions"] == 4  # sizeable model asks for the configured size
    assert len(MockProvider.calls) == 2
    wrong = build_embedder("gemini", api_key="k", model="gemini-embedding-001", dimension=8, base_url=server)
    MockProvider.calls.clear()
    # the mock honours `dimensions`, so force a mismatch through a model that cannot be sized
    other = OpenAICompatEmbedder(wrong.client, "nomic-embed-text", 8, provider="ollama")
    with pytest.raises(RuntimeError, match="dimensions"):
        other.embed_query("x")


def test_provider_resolution_from_keys():
    s = Settings(_env_file=None, gemini_api_key="g")
    assert (s.resolved_llm_provider, s.resolved_llm_model) == ("gemini", PROVIDERS["gemini"].default_chat_model)
    assert (s.resolved_embedding_provider, s.resolved_embedding_model, s.embedding_dimension) == (
        "gemini",
        "gemini-embedding-001",
        768,
    )
    assert s.resolved_judge_model == s.resolved_llm_model
    s = Settings(
        _env_file=None, openai_api_key="o", llm_model="gpt-4.1", judge_model="gpt-4.1-mini", embedding_dimension=512
    )
    assert (s.resolved_llm_provider, s.resolved_llm_model, s.resolved_judge_model) == (
        "openai",
        "gpt-4.1",
        "gpt-4.1-mini",
    )
    assert s.embedding_dimension == 512
    s = Settings(_env_file=None, anthropic_api_key="a", anthropic_model="claude-sonnet-5-5", gemini_api_key="g")
    assert s.resolved_llm_provider == "anthropic" and s.resolved_embedding_provider == "gemini"
    assert Settings(_env_file=None).resolved_llm_provider == "fake"
    with pytest.raises(RuntimeError):
        build_llm("openai", api_key=None, model="gpt-4.1-mini", base_url="http://x")


def test_pricing_lookup():
    assert price_per_1m("gemini-3.5-flash-lite") == (0.30, 2.50)
    assert price_per_1m("openai/gpt-4.1-mini") == (0.40, 1.60)
    assert price_per_1m("some-unknown-model") is None
    assert cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert cost_usd(None, 10, 10) is None


def test_compare_offline_candidates_produce_one_table(corpus_container, tmp_path: Path):
    base = offline_settings()
    candidates = [Candidate.parse("fake"), Candidate.parse("fake:again")]  # distinct labels, same stand-in
    assert Candidate.parse("gemini:gemini-3.5-flash-lite").label == "gemini:gemini-3.5-flash-lite"
    assert settings_for(base, Candidate.parse("gemini:x")).resolved_llm_model == "x"
    with pytest.raises(ValueError):
        Candidate.parse("nope:model")
    questions = load_gold(GOLD)[:6]
    thresholds = load_thresholds("evals/thresholds.yaml", "offline")
    reports = run_compare(
        base,
        candidates,
        questions,
        shared=corpus_container,
        judge=build_judge("heuristic", None),
        thresholds=thresholds,
        profile="offline",
    )
    assert len(reports) == 2 and all(r.questions == 6 for r in reports)
    quality = lambda r: {k: v for k, v in r.aggregates.items() if "latency" not in k}  # noqa: E731
    assert quality(reports[0]) == quality(reports[1])  # deterministic stand-in; only timings differ
    assert reports[0].input_tokens == 0 and reports[0].cost_usd is None
    md = to_markdown(reports, judge="heuristic", questions=6)
    assert "| Model |" in md and "extractive stand-in" in md and "$0.00" in md
    write_reports(reports, candidates, tmp_path)
    loaded = load_reports(tmp_path)
    assert len(loaded) == 2 and quality(loaded[0]) == quality(reports[0])
