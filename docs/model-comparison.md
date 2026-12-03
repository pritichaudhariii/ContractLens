150 gold questions over the same index; the same retrieval, prompts and grounding check for every row, only the answering model changes. Judge: `llm:gemini-3.5-flash-lite` for every row. Generated 2026-12-03.

| Model | Faithfulness | Relevance | Facts | Retrieval hit | Citation precision | Grounded | Abstained | p50 | p95 | Tokens / question | Cost / 1K questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| extractive stand-in (no LLM) | 98% | 82% | 83% | 97% | 95% | 100% | 1% | 0.4s | 1.4s | 0 | $0.00 |
| `gemini-3.5-flash-lite` (gemini) | 99% | 97% | 97% | 97% | 99% | 98% | 2% | 3.7s | 16.2s | 1,723 | $0.63 |

*Faithfulness* and *relevance* are the judge's scores (claims supported by the passages; answer matches the reference). *Facts* is the share of expected facts present in the answer. *Retrieval hit* is whether the gold document reached the model. *Citation precision* is the share of citations pointing at the gold document. *Grounded* is the share of answers where every citation passed the grounding check. Cost uses list prices from `contractlens/evals/pricing.py`; the judge's own tokens are not included.
