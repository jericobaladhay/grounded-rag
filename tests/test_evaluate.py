from pathlib import Path

import pytest
from pypdf import PdfReader

from grounded_rag.evaluate import EvalCase, evaluate, first_relevant_rank, load_cases
from grounded_rag.ingest import Chunk

ROOT = Path(__file__).parent.parent


def chunk(source: str, page: int) -> Chunk:
    return Chunk(id=f"{source}-p{page}", source=source, page=page, text="")


def test_first_relevant_rank():
    results = [chunk("a.pdf", 1), chunk("a.pdf", 2), chunk("b.pdf", 7)]
    assert first_relevant_rank(results, frozenset({"b.pdf#7"})) == 3
    assert first_relevant_rank(results, frozenset({"c.pdf#1"})) is None


def test_evaluate_computes_hit_rates_and_mrr():
    cases = [
        EvalCase("q1", frozenset({"a.pdf#1"})),  # found at rank 1
        EvalCase("q2", frozenset({"a.pdf#3"})),  # found at rank 3
        EvalCase("q3", frozenset({"z.pdf#9"})),  # never found
    ]

    def retrieve(question: str, k: int) -> list[Chunk]:
        return [chunk("a.pdf", page) for page in range(1, k + 1)]

    report = evaluate(cases, retrieve, ks=(1, 3, 5))

    assert report.hit_at == {
        1: pytest.approx(1 / 3),
        3: pytest.approx(2 / 3),
        5: pytest.approx(2 / 3),
    }
    assert report.mrr == pytest.approx((1 + 1 / 3) / 3)
    assert report.misses == ["q3"]


def test_eval_set_points_at_real_pages():
    """Every answer page in the eval set must exist in the demo documents."""
    page_counts = {
        path.name: len(PdfReader(path).pages)
        for path in (ROOT / "data" / "docs").glob("*.pdf")
    }
    cases = load_cases(ROOT / "eval" / "retrieval.json")
    assert len(cases) >= 20
    for case in cases:
        for entry in case.relevant:
            source, page = entry.rsplit("#", 1)
            assert source in page_counts, entry
            assert 1 <= int(page) <= page_counts[source], entry
