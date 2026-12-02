"""Retrieval ablation: vector-only vs keyword-only vs hybrid, with and without document scoping.

The answer harness measures the whole pipeline; this module isolates the retrieval layer so the
two design choices in `retrieval.py` and `scope.py` can be defended with numbers rather than
intuition. It runs every gold question through each (mode, scoped) combination, cuts the
candidate list at k and scores it against the gold document and section. Nothing here calls a
model, so it runs offline with the hashing embedder in a few seconds.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from contractlens.config import get_settings
from contractlens.container import Container, build_container
from contractlens.evals.gold import GoldQuestion, load_gold
from contractlens.evals.harness import ingest_folder, start_embedded_postgres
from contractlens.models import Chunk
from contractlens.retrieval import HybridRetriever
from contractlens.scope import scope_documents

RETRIEVAL_MODES = ("vector", "keyword", "hybrid")
DEFAULT_KS = (3, 8)
DEFAULT_OUT = "docs/retrieval-ablation.md"


@dataclass
class RetrievalRow:
    mode: str
    scoped: bool
    k: int
    n: int
    doc_recall: float
    section_recall: float
    section_n: int
    mrr: float
    section_mrr: float
    mean_candidates: float
    scope_accuracy: float | None = None

    @property
    def label(self) -> str:
        return f"{self.mode}/{'scoped' if self.scoped else 'unscoped'}@{self.k}"


@dataclass
class RetrievalReport:
    components: dict
    questions: int
    ks: tuple[int, ...]
    rows: list[RetrievalRow] = field(default_factory=list)
    # category -> {"n", "doc_recall", "section_recall", "section_n"} for hybrid + scoping at the largest k
    by_category: dict[str, dict[str, float | int]] = field(default_factory=dict)
    by_category_mode: str = "hybrid"
    by_category_k: int = 8

    def row(self, mode: str, scoped: bool, k: int) -> RetrievalRow:
        for r in self.rows:
            if r.mode == mode and r.scoped == scoped and r.k == k:
                return r
        raise KeyError(f"no row for {mode} scoped={scoped} k={k}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Judged:
    """One question's candidate list reduced to the ranks that matter for the metrics."""

    category: str
    has_section: bool
    returned: int
    doc_rank: int | None
    section_rank: int | None


def _judge(chunks: Sequence[Chunk], gold: GoldQuestion) -> _Judged:
    doc_id, section = gold.source.document_id, gold.source.section
    doc_rank = next((i for i, c in enumerate(chunks, start=1) if c.document_id == doc_id), None)
    section_rank = (
        next((i for i, c in enumerate(chunks, start=1) if c.document_id == doc_id and c.section == section), None)
        if section
        else None
    )
    return _Judged(gold.category, bool(section), len(chunks), doc_rank, section_rank)


def _candidates(container: Container, mode: str, question: str, k: int, document_ids: list[str] | None) -> list[Chunk]:
    store, embedder = container.store, container.embedder
    if mode == "vector":
        return [c for c, _ in store.vector_search(embedder.embed_query(question), k, document_ids=document_ids)]
    if mode == "keyword":
        return [c for c, _ in store.keyword_search(question, k, document_ids=document_ids)]
    if mode == "hybrid":
        retriever = HybridRetriever(
            store, embedder, candidates=container.settings.retrieval_candidates, rrf_k=container.settings.rrf_k
        )
        return [rc.chunk for rc in retriever.retrieve(question, k=k, document_ids=document_ids)]
    raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {RETRIEVAL_MODES}")


def _summarize(mode: str, scoped: bool, k: int, judged: list[_Judged], scope_accuracy: float | None) -> RetrievalRow:
    n = len(judged)
    with_section = [j for j in judged if j.has_section]
    doc_hits = [j for j in judged if j.doc_rank is not None]
    section_hits = [j for j in with_section if j.section_rank is not None]
    return RetrievalRow(
        mode=mode,
        scoped=scoped,
        k=k,
        n=n,
        doc_recall=round(len(doc_hits) / n, 4) if n else 0.0,
        section_recall=round(len(section_hits) / len(with_section), 4) if with_section else 0.0,
        section_n=len(with_section),
        mrr=round(sum(1 / j.doc_rank for j in doc_hits) / n, 4) if n else 0.0,
        section_mrr=round(sum(1 / j.section_rank for j in section_hits) / len(with_section), 4)
        if with_section
        else 0.0,
        mean_candidates=round(statistics.fmean(j.returned for j in judged), 2) if judged else 0.0,
        scope_accuracy=None if scope_accuracy is None else round(scope_accuracy, 4),
    )


def run_retrieval_eval(
    container: Container, questions: list[GoldQuestion], ks: Sequence[int] = DEFAULT_KS
) -> RetrievalReport:
    ks = tuple(sorted(set(ks)))
    k_max = ks[-1]
    documents = container.store.list_documents()

    # Every store returns its top-k in a fixed order and RRF fuses then cuts, so the list at a
    # smaller k is a prefix of the list at k_max. Retrieve once per question and slice.
    judged: dict[tuple[str, bool, int], list[_Judged]] = {
        (m, s, k): [] for m in RETRIEVAL_MODES for s in (True, False) for k in ks
    }
    scope_correct = 0
    for gold in questions:
        decision = scope_documents(gold.question, documents)
        scoped_ids = decision.document_ids or None
        if not scoped_ids or scoped_ids == [gold.source.document_id]:
            scope_correct += 1
        for mode in RETRIEVAL_MODES:
            for scoped in (True, False):
                chunks = _candidates(container, mode, gold.question, k_max, scoped_ids if scoped else None)
                for k in ks:
                    judged[(mode, scoped, k)].append(_judge(chunks[:k], gold))

    scope_accuracy = scope_correct / len(questions) if questions else 0.0
    rows = [
        _summarize(mode, scoped, k, judged[(mode, scoped, k)], scope_accuracy if scoped else None)
        for mode in RETRIEVAL_MODES
        for scoped in (True, False)
        for k in ks
    ]

    by_category: dict[str, dict[str, float | int]] = {}
    groups: dict[str, list[_Judged]] = {}
    for j in judged[("hybrid", True, k_max)]:
        groups.setdefault(j.category, []).append(j)
    for category, items in sorted(groups.items()):
        summary = _summarize("hybrid", True, k_max, items, None)
        by_category[category] = {
            "n": summary.n,
            "doc_recall": summary.doc_recall,
            "section_recall": summary.section_recall,
            "section_n": summary.section_n,
        }

    return RetrievalReport(
        components=container.describe(),
        questions=len(questions),
        ks=ks,
        rows=rows,
        by_category=by_category,
        by_category_mode="hybrid",
        by_category_k=k_max,
    )


# ---- reporting -----------------------------------------------------------------------------------

TABLE_HEADER = "| Mode | Scoped | k | n | doc_recall@k | section_recall@k (n) | MRR | section MRR | mean candidates | scope accuracy |"


def to_markdown(report: RetrievalReport) -> str:
    c = report.components
    lines = [
        "# Retrieval ablation",
        "",
        f"{report.questions} gold questions · embedder `{c.get('embedding_provider')}` ({c.get('embedding_dimension')}d) "
        f"· store `{c.get('store')}` · k ∈ {{{', '.join(str(k) for k in report.ks)}}}.",
        "",
        "`doc_recall@k`: the gold document is among the k passages. `section_recall@k`: a passage from the gold "
        "document *and* its gold section is among the k (over questions with a gold section). MRR uses the rank of "
        "the first such passage. `scope accuracy`: questions where scoping picked the gold document or stayed open.",
        "",
        TABLE_HEADER,
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report.rows:
        scope = "–" if r.scope_accuracy is None else f"{r.scope_accuracy:.3f}"
        lines.append(
            f"| {r.mode} | {'yes' if r.scoped else 'no'} | {r.k} | {r.n} | {r.doc_recall:.3f} | "
            f"{r.section_recall:.3f} ({r.section_n}) | {r.mrr:.3f} | {r.section_mrr:.3f} | {r.mean_candidates:.2f} | {scope} |"
        )
    lines += [
        "",
        f"## By category — {report.by_category_mode}, scoped, k={report.by_category_k}",
        "",
        "| Category | n | doc_recall | section_recall (n) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, agg in report.by_category.items():
        lines.append(
            f"| {name} | {agg['n']} | {agg['doc_recall']:.3f} | {agg['section_recall']:.3f} ({agg['section_n']}) |"
        )
    return "\n".join(lines) + "\n"


def write_markdown(report: RetrievalReport, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(report), encoding="utf-8")
    return out


# ---- CLI -----------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="contractlens.evals.retrieval_eval",
        description="Compare vector, keyword and hybrid retrieval with and without document scoping on the gold set.",
    )
    p.add_argument("--gold", default=None, help="Path to the gold JSONL (default from settings)")
    p.add_argument("--ingest", default=None, help="Ingest this folder into the store before evaluating")
    p.add_argument("--out", default=DEFAULT_OUT, help=f"Markdown report path (default {DEFAULT_OUT})")
    p.add_argument("--embedded-postgres", action="store_true", help="Run against a throwaway PostgreSQL + pgvector")
    p.add_argument("--limit", type=int, default=None, help="Only run the first N questions")
    p.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS), help="Cut-offs to report (default 3 8)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    embedded = None
    if args.embedded_postgres:
        embedded = start_embedded_postgres()
        os.environ["DATABASE_URL"] = embedded.get_uri()
        get_settings.cache_clear()
        settings = get_settings()

    container = build_container(settings)
    try:
        if args.ingest:
            ingest_folder(container, Path(args.ingest))
        if container.store.count_chunks() == 0:
            print("The store is empty. Pass --ingest data/corpus (or ingest first).", file=sys.stderr)
            return 2

        gold_path = args.gold or settings.eval_gold_path
        questions = load_gold(gold_path)
        if args.limit:
            questions = questions[: args.limit]

        report = run_retrieval_eval(container, questions, ks=args.k)
        markdown = to_markdown(report)
        print(markdown)
        out = write_markdown(report, args.out)
        print(f"report: {out}")
        return 0
    finally:
        container.close()
        if embedded is not None:
            embedded.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
