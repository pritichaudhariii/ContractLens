from __future__ import annotations

import pytest

from contractlens.evals.gold import load_gold
from contractlens.evals.retrieval_eval import (
    RETRIEVAL_MODES,
    TABLE_HEADER,
    RetrievalReport,
    run_retrieval_eval,
    to_markdown,
    write_markdown,
)
from tests.conftest import GOLD

RATE_FIELDS = ("doc_recall", "section_recall", "mrr", "section_mrr")


@pytest.fixture(scope="module")
def report(corpus_container) -> RetrievalReport:
    questions = load_gold(GOLD)[:40]
    return run_retrieval_eval(corpus_container, questions, ks=(3, 8))


def test_report_has_one_row_per_mode_scope_and_k(report):
    assert report.questions == 40
    assert len(report.rows) == 12
    combos = {(r.mode, r.scoped, r.k) for r in report.rows}
    assert combos == {(m, s, k) for m in RETRIEVAL_MODES for s in (True, False) for k in (3, 8)}
    assert all(r.n == 40 for r in report.rows)


def test_metrics_are_rates(report):
    for r in report.rows:
        for name in RATE_FIELDS:
            assert 0.0 <= getattr(r, name) <= 1.0, (r.label, name)
        assert r.mrr <= r.doc_recall and r.section_mrr <= r.section_recall
        assert 0 <= r.mean_candidates <= r.k
        assert r.section_n <= r.n
        if r.scoped:
            assert r.scope_accuracy is not None and 0.0 <= r.scope_accuracy <= 1.0
        else:
            assert r.scope_accuracy is None
    for agg in report.by_category.values():
        assert 0.0 <= agg["doc_recall"] <= 1.0
    assert sum(agg["n"] for agg in report.by_category.values()) == 40


def test_recall_grows_with_k(report):
    for mode in RETRIEVAL_MODES:
        for scoped in (True, False):
            assert report.row(mode, scoped, 8).doc_recall >= report.row(mode, scoped, 3).doc_recall
            assert report.row(mode, scoped, 8).section_recall >= report.row(mode, scoped, 3).section_recall


def test_hybrid_scoped_is_not_worse_than_either_unscoped_retriever(report):
    hybrid = report.row("hybrid", True, 8).doc_recall
    best_single = max(report.row("vector", False, 8).doc_recall, report.row("keyword", False, 8).doc_recall)
    assert hybrid >= best_single - 0.05


def test_markdown_rendering(report, tmp_path):
    md = to_markdown(report)
    assert TABLE_HEADER in md
    assert "hashing" in md and "memory" in md
    assert md.count("| hybrid |") == 4
    assert "## By category" in md
    out = write_markdown(report, tmp_path / "sub" / "ablation.md")
    assert out.read_text(encoding="utf-8") == md
