"""Model comparison: the same gold questions, the same index, the same judge, one row per model.

`contractlens compare -c fake -c gemini:gemini-3.5-flash-lite -c openai:gpt-4.1-mini` builds one
container per candidate on top of a shared store (ingested once), runs the eval harness for
each, and writes one table with quality, latency, tokens and cost per 1,000 questions. The
judge is fixed across rows so the comparison is fair: an LLM judge when one is configured, the
heuristic judge otherwise.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from contractlens.config import Settings, get_settings
from contractlens.container import Container, build_container
from contractlens.evals.gold import GoldQuestion, load_gold
from contractlens.evals.harness import (
    EvalHarness,
    EvalReport,
    QuestionResult,
    ingest_folder,
    load_thresholds,
    start_embedded_postgres,
)
from contractlens.evals.judge import Judge, build_judge
from contractlens.providers import PROVIDERS

log = logging.getLogger(__name__)

DEFAULT_OUT = "docs/model-comparison.md"
COLUMNS = (
    ("faithfulness", "Faithfulness"),
    ("answer_relevance", "Relevance"),
    ("fact_correctness", "Facts"),
    ("retrieval_hit_rate", "Retrieval hit"),
    ("citation_precision", "Citation precision"),
    ("grounded_rate", "Grounded"),
    ("abstention_rate", "Abstained"),
)


@dataclass(frozen=True)
class Candidate:
    provider: str
    model: str | None = None

    @classmethod
    def parse(cls, spec: str) -> Candidate:
        provider, _, model = spec.partition(":")
        provider = provider.strip()
        known = ("fake", "anthropic", "foundry", *PROVIDERS)
        if provider not in known:
            raise ValueError(f"unknown candidate provider {provider!r}; choose from {known}")
        return cls(provider, model.strip() or None)

    @property
    def label(self) -> str:
        return self.provider if self.model is None else f"{self.provider}:{self.model}"


def settings_for(base: Settings, cand: Candidate) -> Settings:
    """The base settings with only the chat model swapped; embeddings and store stay identical."""
    overrides: dict = {"llm_provider": cand.provider}
    if cand.provider == "anthropic":
        overrides["anthropic_model"] = cand.model or base.anthropic_model
    elif cand.provider == "foundry":
        overrides["azure_foundry_chat_deployment"] = cand.model or base.azure_foundry_chat_deployment
    elif cand.provider != "fake":
        overrides["llm_model"] = cand.model
    # The judge is chosen once by the caller; keep every candidate's own judge out of the way.
    overrides["judge_model"] = None
    return base.model_copy(update=overrides)


def run_compare(
    base: Settings,
    candidates: list[Candidate],
    questions: list[GoldQuestion],
    *,
    shared: Container,
    judge: Judge,
    thresholds: dict[str, float],
    profile: str,
    on_row=None,
    on_report=None,
) -> list[EvalReport]:
    reports: list[EvalReport] = []
    for cand in candidates:
        container = build_container(settings_for(base, cand), store=shared.store)
        harness = EvalHarness(container, judge, thresholds=thresholds, profile=profile)
        report = harness.run(questions, progress=on_row is None)
        if on_row:
            for r in report.results:
                on_row(cand, r)
        reports.append(report)
        if on_report:
            on_report(cand, report)
    return reports


def to_markdown(reports: list[EvalReport], *, judge: str, questions: int) -> str:
    head = ["Model", *[label for _, label in COLUMNS], "p50", "p95", "Tokens / question", "Cost / 1K questions"]
    lines = [
        f"{questions} gold questions over the same index; the same retrieval, prompts and grounding check for every "
        f"row, only the answering model changes. Judge: `{judge}` for every row. "
        f"Generated {datetime.now(UTC):%Y-%m-%d}.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join([" --- "] + [" ---: "] * (len(head) - 1)) + "|",
    ]
    for r in reports:
        a = r.aggregates
        tokens = (r.input_tokens + r.output_tokens) / r.questions if r.questions else 0
        cost = r.cost_per_1k_questions_usd
        cells = [_model_cell(r)]
        cells += [_pct(a.get(key)) for key, _ in COLUMNS]
        cells += [_secs(a.get("p50_latency_ms")), _secs(a.get("p95_latency_ms")), f"{tokens:,.0f}"]
        cells.append("$0.00" if not tokens else ("n/a" if cost is None else f"${cost:,.2f}"))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "*Faithfulness* and *relevance* are the judge's scores (claims supported by the passages; answer matches the "
        "reference). *Facts* is the share of expected facts present in the answer. *Retrieval hit* is whether the gold "
        "document reached the model. *Citation precision* is the share of citations pointing at the gold document. "
        "*Grounded* is the share of answers where every citation passed the grounding check. Cost uses list prices "
        "from `contractlens/evals/pricing.py`; the judge's own tokens are not included.",
    ]
    return "\n".join(lines) + "\n"


def write_reports(reports: list[EvalReport], candidates: list[Candidate], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for cand, report in zip(candidates, reports, strict=True):
        slim = replace(report, results=[QuestionResult(**asdict(r)) for r in report.results])
        (out_dir / f"{_slug(cand.label)}.json").write_text(
            json.dumps(asdict(slim), indent=1, ensure_ascii=False), encoding="utf-8"
        )


def load_reports(out_dir: Path) -> list[EvalReport]:
    reports: list[EvalReport] = []
    for path in sorted(out_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        results = [QuestionResult(**r) for r in data.pop("results", [])]
        reports.append(EvalReport(results=results, **data))
    return reports


# ---- CLI ---------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="contractlens compare", description="Same questions, several models, one table")
    p.add_argument(
        "-c",
        "--candidate",
        action="append",
        required=True,
        help="provider[:model], e.g. fake, gemini:gemini-3.5-flash-lite",
    )
    p.add_argument("--judge", default="auto", help="auto | heuristic | provider:model used to grade every row")
    p.add_argument("--gold", default=None)
    p.add_argument("--ingest", default=None, help="Ingest this folder into the store first")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--reports-dir", default="reports/compare")
    p.add_argument("--thresholds", default="evals/thresholds.yaml")
    p.add_argument("--embedded-postgres", action="store_true")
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

    candidates = [Candidate.parse(c) for c in args.candidate]
    shared = build_container(settings)
    try:
        if args.ingest:
            ingest_folder(shared, Path(args.ingest))
        if shared.store.count_chunks() == 0:
            print("The store is empty. Pass --ingest data/corpus (or ingest first).", file=sys.stderr)
            return 2
        judge = _choose_judge(args.judge, settings, candidates)
        questions = load_gold(args.gold or settings.eval_gold_path)
        if args.limit:
            questions = questions[: args.limit]
        profile = "production" if judge.name == "llm" else "offline"
        thresholds = load_thresholds(args.thresholds, profile)

        print(f"ContractLens compare — {len(questions)} questions, {len(candidates)} candidate(s), judge {judge.name}")

        def on_report(cand: Candidate, report: EvalReport) -> None:
            a = report.aggregates
            print(
                f"  {cand.label:<36} faith={a['faithfulness']:.2f} rel={a['answer_relevance']:.2f} "
                f"facts={a['fact_correctness']:.2f} hit={a['retrieval_hit_rate']:.2f} p50={a['p50_latency_ms']:.0f}ms",
                flush=True,
            )

        reports = run_compare(
            settings,
            candidates,
            questions,
            shared=shared,
            judge=judge,
            thresholds=thresholds,
            profile=profile,
            on_report=on_report,
        )
        judge_label = judge.name if judge.name != "llm" else f"llm:{judge.llm.model}"
        md = to_markdown(reports, judge=judge_label, questions=len(questions))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        write_reports(reports, candidates, Path(args.reports_dir))
        print("\n" + md)
        print(f"written: {out} (per-model JSON in {args.reports_dir}/)")
        return 0
    finally:
        shared.close()
        if embedded is not None:
            embedded.cleanup()


def _choose_judge(spec: str, settings: Settings, candidates: list[Candidate]) -> Judge:
    """auto: an LLM judge on the configured provider when one is available, else heuristic.
    provider:model: build that model as the judge for every row."""
    if spec == "heuristic":
        return build_judge("heuristic", None)
    if spec == "auto":
        if settings.resolved_llm_provider == "fake":
            return build_judge("heuristic", None)
        return build_judge("llm", build_container(settings.model_copy(update={"judge_model": None})).judge_llm)
    cand = Candidate.parse(spec)
    if cand.provider == "fake":
        return build_judge("heuristic", None)
    return build_judge("llm", build_container(settings_for(settings, cand)).llm)


def _model_cell(r: EvalReport) -> str:
    llm = str(r.components.get("llm", r.model))
    return "extractive stand-in (no LLM)" if llm.startswith("fake") else f"`{r.model}` ({llm.split(':', 1)[0]})"


def _pct(v) -> str:
    return "-" if v is None else f"{v:.0%}"


def _secs(ms) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f}s"


def _slug(label: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in label)
