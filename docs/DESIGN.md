# Design notes

What ContractLens is for, the decisions behind it, what they cost, and what a production version would change. Read the [README](../README.md) first for what it does.

## The problem, as an engineering problem

People who work with contracts do not want a summary. They want the clause, the number in it, and a way to check that the system did not make it up. A question-answering system over legal and regulatory text therefore has a different bar from a chatbot: a confident wrong answer is worse than no answer, and an answer without a verifiable source is not an answer at all.

That shapes everything below. Retrieval has to land on the right clause, not just the right document. Generation has to cite at sentence granularity. Something other than the model has to check the citations. And the whole pipeline has to be measured on questions with known answers before any change ships.

## Decisions

### 1. Chunk at clause boundaries, and carry enough metadata to cite

Contracts and filings are hierarchical: numbered clauses, articles, headed sections, SEC "Items". The chunker starts a new chunk at every heading, packs paragraphs up to a character budget, and keeps a sentence-aligned overlap between consecutive chunks of the same section. Each chunk records its document, section title, page and character span.

*Why:* a chunk that respects clause boundaries is both a better retrieval unit (the liability cap lives in one clause, not across two arbitrary windows) and a better citation (the answer can say "9. Limitation of Liability, p. 7" and the viewer can open the document there). Fixed-size windows would be simpler and worse on both counts.

### 2. Hybrid retrieval, fused by rank

Dense vector search and full-text search run side by side and are merged with reciprocal rank fusion. RRF is rank-based, so it needs no score calibration between the two retrievers and degrades gracefully when one returns nothing: an exact clause number has no semantic signal, a paraphrased question has no lexical overlap, and each retriever covers the other's blind spot.

*What the ablation shows:* with the offline hashing embedder, keyword search is the stronger single retriever on this corpus, because the gold questions reuse clause vocabulary, and hybrid matches it rather than beating it. Hybrid's margin over vector-only is large (section recall at k=8 rises from 0.74 to 0.88 unscoped). With a real embedding model the vector side gets much stronger and the two retrievers disagree more, which is where fusion earns its keep. The ablation command exists so that claim is re-checked rather than assumed every time the embedder changes.

### 3. Scope the question to the document it names

Questions about contracts usually name the document ("the NDA", "the Helix subscription agreement", "the 10-K"). Those words dominate lexical retrieval and drag in preambles from every document instead of the clause that answers the question. `analyze_query` detects the document up front and retrieval is filtered to it; if the scoped search comes up short the corpus-wide results top it up.

*Why this is the single biggest retrieval win here:* in the ablation, scoping lifts vector-only section recall at k=8 from 0.74 to 0.91 and MRR from 0.79 to 0.95. The cost is a dependency on document titles and a small alias table; the failure mode (scoping to the wrong document, 4 of 150 questions) is bounded by the top-up.

### 4. Cite every sentence, then check every citation outside the model

The model is told to cite every factual sentence with the passage number. A deterministic grounding check then splits the answer into sentences, looks up each cited passage, and scores lexical support, with numbers, amounts and dates weighted heavily because they carry the meaning in contracts: a 30-day notice period is not a 60-day one. A citation below the support threshold is marked unsupported. The model gets one revision pass with the failing markers named; after that the flag stays on the answer rather than being hidden.

*Why not ask the model to self-check:* a model grading its own citations has the same blind spots that produced the error. A cheap check that does not share them, applied to every answer in production, catches the expensive class of failure (a plausible number from the wrong clause) at near-zero cost. The check is lexical, so it is conservative: it can flag a correct paraphrase, which is the right direction to err.

### 5. Abstain when retrieval finds nothing

If retrieval returns no candidates the graph routes to a fixed "not in the documents" answer with no citations and no model call. The eval set contains questions that have no answer in the corpus, and `abstention_rate` is reported so that a change which makes the system answer everything is visible.

### 6. Deterministic metrics first, LLM judge second

Five of the metrics need no model: retrieval hit (the gold document reached the model), section hit, citation precision (citations point at the gold document), fact correctness (the facts a human wrote down are present, with number normalisation so "thirty (30) days" matches "30 days"), and grounded rate. They run on every commit with no keys. Faithfulness and relevance come from a judge: an LLM judge when a model is configured, a heuristic one (lexical support, fact recall and token F1) otherwise.

*Why the split:* the deterministic metrics catch regressions in retrieval, chunking and grounding, which is where most engineering changes land, without spending a cent or depending on a judge's mood. The judge adds what they cannot measure, whether the prose actually answers the question, and is pinned to one model across every row of a comparison so the rows are comparable.

### 7. The evaluation is a release gate, not a dashboard

`contractlens eval` compares the aggregates with thresholds per profile (`production` when a real model answers, `offline` for the stand-in) and exits non-zero on a miss. CI runs the offline profile on every push; the deploy workflow runs the production profile before an image is rolled forward.

*Why thresholds rather than "look at the report":* numbers nobody is forced to look at drift. A build that fails when faithfulness drops under 0.90 gets looked at.

### 8. One pipeline, any model

Generation, embeddings and the judge sit behind small interfaces. Azure AI Foundry, Anthropic and Voyage have their own adapters; Gemini, OpenAI, OpenRouter, Groq, DeepSeek and a local Ollama share one OpenAI-compatible client. Token usage is accumulated on the LLM object, so every eval report carries tokens and list-price cost per 1,000 questions, and `contractlens compare` runs the same questions through several models with one judge and writes one table.

*Why:* model choice is a cost and quality trade-off that changes every few months. It should be a command, not a migration.

### 9. Everything runs without keys

A deterministic extractive stand-in model and a hashing embedder drive the whole graph, the grounding check, the UI and the eval harness with no network. That is what the tests, the demo and CI use, and the stand-in is the floor every real model is compared against.

## Failure modes considered

| Failure | Mitigation |
| --- | --- |
| The right document, the wrong clause | Clause-boundary chunking; section recall and section MRR are first-class metrics |
| Question names a document, retrieval drowns in preambles | Document scoping in `analyze_query`, with corpus-wide top-up |
| Paraphrased question with no lexical overlap, or an exact clause number with no semantic signal | Hybrid retrieval fused by rank |
| A plausible number from the wrong passage | Per-sentence grounding check weighted toward numbers; one revision pass; flag stays on |
| Model answers a question the corpus cannot answer | Abstain path with no model call; abstention rate reported |
| A prompt or model change quietly degrades quality | Thresholded eval in CI and before deploy |
| Judge drift makes rows incomparable | One judge pinned across every row of a comparison |
| Provider outage or rate limit mid-run | Retries with backoff honouring `Retry-After`; a crashed question is a scored failure, not a crashed run |
| Embedding model changes silently | Dimension is checked on every call; a mismatch is an error that says to re-ingest |

## Known limitations

- The corpus is ten fictional documents written for the project, so that every gold fact is verifiable. Real contracts are longer, scanned, and inconsistently formatted; the PDF path is exercised but not hardened against bad OCR.
- The grounding check is lexical. It is conservative by design and will flag some correct paraphrases.
- The heuristic judge is a stand-in for the offline profile; relevance numbers from it are not comparable with LLM-judged ones, which is why profiles have different thresholds.
- Costs use list prices; free tiers, batch pricing and caching differ.

## A production path

1. **Corpus.** Replace the sample documents with the real repository behind an access-controlled upload, keeping document-level permissions on retrieval (filter by what the caller may see before searching, not after).
2. **Retrieval.** A real embedding model (the ablation says which retriever to trust afterwards), a cross-encoder reranker on the fused candidates, and query rewriting for multi-part questions.
3. **Evaluation from usage.** Log questions, answers and citation clicks; have reviewers label a sample each week; grow the gold set from real questions and keep the synthetic set as a regression suite.
4. **Grounding.** Add an entailment model behind the same `support_score` interface for the cases the lexical check cannot judge, and keep the lexical check as the fast path.
5. **Operations.** Prompt caching for the static instructions, per-request cost caps, drift alerts on grounded rate and abstention rate, and the compare table as the gate for any model upgrade.
