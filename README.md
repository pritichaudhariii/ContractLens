# ContractLens

[![CI](https://github.com/pritichaudhariii/ContractLens/actions/workflows/ci.yml/badge.svg)](https://github.com/pritichaudhariii/ContractLens/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Question answering over contracts and regulatory filings, where every sentence of the answer cites the passage it came from. Ask "what is the liability cap in the Helix agreement?" and get the clause, the section it lives in, and a grounding check that flags any citation the passage does not actually support. Before every release, an evaluation harness runs 150 gold questions through the system and blocks the deploy if faithfulness or relevance regress; the same harness compares models on the same questions and measures how much each retrieval decision is worth.

**Stack:** Python 3.12 · LangGraph · FastAPI · PostgreSQL + pgvector · any model provider (Gemini, OpenAI, Azure AI Foundry, Anthropic, Voyage, OpenRouter, Groq, DeepSeek, local Ollama) · Docker · Terraform for AWS ECS · GitHub Actions

![ContractLens: a streamed answer with the workflow trace, one citation flagged as unsupported, and the sources behind it](docs/screenshot.png)

<details>
<summary>Click a citation to open the document at the exact sentence · the Evals tab shows the latest release-gate run</summary>

![Document viewer with the supporting sentence highlighted](docs/viewer.png)

![Evaluation dashboard](docs/evals.png)

</details>

## What's in it

- **LangGraph workflow**: `analyze_query → retrieve → process_context → generate → ground_check`, with a revision loop when a citation fails verification and an abstain path when nothing relevant is found. The API streams each node as it finishes, and the UI shows the run live.
- **Hybrid retrieval on pgvector**: vector search (HNSW) plus full-text search (GIN), fused with reciprocal rank fusion. Questions that name a document ("the NDA", "the 10-K") are scoped to it before searching, which the ablation below shows is the single biggest retrieval win on this kind of corpus.
- **Section-aware ingestion**: PDFs, Markdown and text are chunked at clause boundaries so each citation carries a document, section, page and the character span of its supporting sentence. Click a citation and the document opens there.
- **Grounding check outside the model**: every cited sentence is checked against the passage it cites, with numbers and amounts weighted heavily. An unsupported citation gets one revision pass and is then flagged on the answer rather than hidden.
- **Eval harness with a release gate**: 150 questions across 10 documents, scored on faithfulness and relevance (LLM judge), fact correctness, retrieval hit rate, citation precision and grounded rate against thresholds in `evals/thresholds.yaml`. Exit code 1 fails the build. Every report carries tokens and list-price cost per 1,000 questions.
- **Model comparison and retrieval ablation**: `contractlens compare` runs the same questions through several models with one pinned judge and writes one table; `contractlens retrieval-eval` scores vector-only, keyword-only and hybrid retrieval, scoped and unscoped, on recall and rank of the gold section.
- **Any model provider**: Azure AI Foundry, Anthropic and Voyage have their own adapters; Gemini, OpenAI, OpenRouter, Groq, DeepSeek and a local Ollama share one OpenAI-compatible client for generation, embeddings and the judge. Setting one key is enough. Rate limits and transient errors are retried with backoff, honouring `Retry-After`.
- **Runs without keys**: a deterministic extractive stand-in model and hashing embeddings let the whole stack, harness included, run in CI and are the floor every real model is compared against.
- **Deployable**: Dockerfile, Compose stack with pgvector, Terraform for ECS Fargate + RDS + ALB, and GitHub Actions for CI and gated deploys. Structured request logs with request ids.

## How it works

![architecture: ingestion into pgvector, the LangGraph answering workflow with a grounding check and revision loop, and the evaluation, ablation and surfaces around it](docs/architecture.svg)

The UI, the CLI and the eval harness all call the same graph the API does. The decisions behind this shape, what they cost, and a production path are in [docs/DESIGN.md](docs/DESIGN.md).

## Evaluation

The gold set is 150 questions over 10 fictional documents written for this project (an MSA, an NDA, a DPA, a SaaS subscription, a lease, a credit agreement, an executive employment contract, a 10-K, an 8-K and a proxy statement), each with a reference answer, the facts a correct answer must contain, and the document and section it comes from. Because the documents are fictional, every gold fact is verifiable against its source.

### Models on the same questions

| Model | Faithfulness | Relevance | Facts | Retrieval hit | Citation precision | Grounded | Abstained | p50 | p95 | Tokens / question | Cost / 1K questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| extractive stand-in (no LLM) | 98% | 82% | 83% | 97% | 95% | 100% | 1% | 0.4s | 1.4s | 0 | $0.00 |
| `gemini-3.5-flash-lite` (gemini) | 99% | 97% | 97% | 97% | 99% | 98% | 2% | 3.7s | 16.2s | 1,723 | $0.63 |

*Faithfulness* and *relevance* are the judge's scores (claims supported by the passages; answer matches the reference). *Facts* is the share of expected facts present in the answer. *Retrieval hit* is whether the gold document reached the model. *Citation precision* is the share of citations pointing at the gold document. *Grounded* is the share of answers where every citation passed the grounding check. Cost uses list prices from `contractlens/evals/pricing.py`; the judge's own tokens are not included.

**What this run showed (2026-12-03, free-tier Gemini).** Gemini 3.5 Flash-Lite answered 97% of the questions with the same substance as the reference, contained 97% of the expected facts, and 99% of its citations pointed at the right document, at about 1,700 tokens and 0.06 cents per question. The stand-in's gap is where you would expect it: on `clause`, `list` and `date` questions (relevance 0.63 to 0.68 by category) an extractive answer cannot compose the clause into a reply, while a model can. Retrieval hit rate is identical in both rows because retrieval is the same code; only the answering changes. The model abstained on 2% of questions (3 of 150) where the gold set says the answer is in the corpus, which is the honest cost of the "answer only from the passages" rule, and three questions across both rows hit a dropped connection to the provider and count as zeros rather than being re-run.

One caveat on the judge: it is the same model as the candidate, which is known to flatter. The harness pins one judge across every row so rows stay comparable; swapping in a stronger, different judge is `--judge openai:gpt-4.1` once a key is available. The JSON behind every row is in `docs/eval_reports/compare/`.

### What each retrieval decision is worth

`contractlens retrieval-eval` runs every gold question through vector-only, keyword-only and hybrid retrieval, with and without document scoping, and reports whether the gold document and the gold *section* made it into the top k and at what rank. The table below is the offline run (hashing embeddings, deterministic, part of CI); the full report with every row is in [docs/retrieval-ablation.md](docs/retrieval-ablation.md).

| Retrieval | Scoped to the named document | doc recall@8 | section recall@8 | MRR (document) | MRR (section) |
| --- | :---: | ---: | ---: | ---: | ---: |
| vector | yes | 0.967 | 0.912 | 0.946 | 0.639 |
| vector | no | 0.960 | 0.735 | 0.791 | 0.516 |
| keyword | yes | 0.973 | 0.939 | 0.962 | 0.792 |
| keyword | no | 1.000 | 0.939 | 0.938 | 0.759 |
| hybrid | yes | 0.973 | 0.939 | 0.958 | 0.752 |
| hybrid | no | 0.993 | 0.878 | 0.898 | 0.678 |

Two things to read from it. Scoping the question to the document it names is the big win: for vector search it lifts section recall at k=8 from 0.74 to 0.91 and the rank of the gold section (MRR) from 0.79 to 0.95. And with the offline hashing embedder, keyword search is the stronger single retriever on this corpus, because the gold questions reuse clause vocabulary; hybrid matches it rather than beating it, and its margin over vector-only (section recall 0.88 vs 0.74 unscoped) is the argument for fusion. With a real embedding model the vector side gets much stronger and the retrievers disagree more, which is exactly when rank fusion earns its place; the command exists so that claim is re-checked rather than assumed whenever the embedder changes.

```bash
contractlens eval                                   # the release gate: metrics vs thresholds, exit 1 on a miss
contractlens compare -c fake -c gemini:gemini-3.5-flash-lite -c openai:gpt-4.1-mini   # one table, docs/model-comparison.md
contractlens retrieval-eval                         # the ablation, docs/retrieval-ablation.md
```

## Run it

You need Python 3.11+ and Docker. Everything works without API keys.

```bash
git clone https://github.com/pritichaudhariii/ContractLens.git
cd ContractLens
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

docker compose up -d db            # PostgreSQL 16 + pgvector
contractlens ingest data/corpus    # index the 10 sample documents
contractlens serve                 # http://localhost:8000
```

Then try:

```bash
contractlens ask "How long does the NDA's confidentiality obligation survive?"
contractlens eval                  # the release gate
pytest                             # 39 tests, including a real pgvector suite
```

For real answers, copy `.env.example` to `.env` and set one key: `GEMINI_API_KEY` (free tier is enough; Gemini is then used for answers, embeddings and the judge), `OPENAI_API_KEY`, or the Azure AI Foundry endpoint and key. `LLM_MODEL`, `JUDGE_MODEL`, `EMBEDDING_MODEL` and `EMBEDDING_DIMENSION` override the defaults. Changing embedding providers changes the vector size, so re-ingest afterwards. Without Docker, the API falls back to an in-memory store, and `--embedded-postgres` on `eval`, `compare` and `retrieval-eval` starts a throwaway pgvector on its own.

## API

| | |
| --- | --- |
| `POST /ask` | question → answer, citations, grounding result, timing trace |
| `POST /ask/stream` | the same, as server-sent events: one per workflow node, then the answer |
| `POST /documents` | upload a PDF, `.md` or `.txt` |
| `GET /documents` · `GET /documents/{id}` · `DELETE /documents/{id}` | list, read (with passages) and remove indexed documents |
| `GET /evals/latest` · `GET /evals/history` | the latest eval report and the run history |
| `GET /health` · `GET /stats` · `GET /graph` | status, index statistics, and the workflow as Mermaid |

Set `API_KEY` to require an `X-API-Key` header.

## Deploy

`infra/terraform` provisions a VPC, ECS Fargate service behind an ALB, RDS PostgreSQL 16, ECR, Secrets Manager and autoscaling. `terraform apply` with a DB password and your model provider's endpoint and key (stored in Secrets Manager and injected into the task), then push an image. The deploy workflow runs the eval harness in the production profile as the gate, pushes the image to ECR and rolls the service forward.

## Layout

```
src/contractlens/
├── graph.py          the LangGraph workflow: analyze, retrieve, process, generate, ground-check, abstain
├── retrieval.py      hybrid retrieval with reciprocal rank fusion      scope.py   which document a question names
├── grounding.py      per-sentence citation check                      ingest/    parse · section-aware chunking
├── store/            pgvector (HNSW + GIN) and an in-memory twin      embeddings.py · llm.py · providers.py · rerank.py
├── evals/            gold set · metrics · judges · harness (release gate) · compare · retrieval_eval · pricing
├── api/ · ui/        FastAPI with SSE streaming · single-file web UI (answer, viewer, evals)
data/corpus/          10 sample documents          data/gold/   150-question gold set
docs/                 DESIGN.md · architecture.svg · model-comparison.md · retrieval-ablation.md · eval_reports/ · screenshots
evals/thresholds.yaml release gate                 infra/       AWS ECS Terraform
```

MIT licensed.
