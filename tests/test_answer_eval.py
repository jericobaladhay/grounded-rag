from pathlib import Path

from pypdf import PdfReader

from grounded_rag.evaluate import (
    AnswerCase,
    contains_facts,
    evaluate_answers,
    load_answer_cases,
)
from grounded_rag.generate import NO_ANSWER, Answer, Citation

ROOT = Path(__file__).parent.parent


def fake_answer(text: str, citations: list[Citation] | None = None) -> Answer:
    return Answer(text=text, citations=citations or [], retrieved=[], latency_ms=2000)


def test_contains_facts_accepts_any_alternative_in_each_group():
    groups = (("72", "seventy-two"), ("Commission",))
    assert contains_facts("Notify the commission within seventy-two hours", groups)
    assert not contains_facts("Notify within 72 hours", groups)


def test_evaluate_answers_scores_each_metric():
    cases = [
        AnswerCase("breach", (("72",),), frozenset({"irr.pdf#21"})),
        AnswerCase("penalty", (("500,000",),), frozenset({"act.pdf#20"})),
        AnswerCase("nba", should_refuse=True),
        AnswerCase("adobo", should_refuse=True),
    ]
    replies = {
        "breach": fake_answer("Within 72 hours [1].", [Citation(1, "irr.pdf", 21)]),
        "penalty": fake_answer("A fine applies [1].", [Citation(1, "act.pdf", 3)]),
        "nba": fake_answer(NO_ANSWER),
        "adobo": fake_answer("Simmer chicken in vinegar and soy sauce."),
    }

    report = evaluate_answers(cases, lambda q: replies[q])

    assert report.accuracy == 0.5
    assert report.citation_accuracy == 0.5
    assert report.correct_refusals == 0.5
    assert report.false_refusals == 0.0
    assert report.avg_latency_s == 2.0
    assert "Should have refused: adobo" in report.failures


def test_wrong_refusals_are_counted():
    cases = [AnswerCase("breach", (("72",),), frozenset({"irr.pdf#21"}))]
    report = evaluate_answers(cases, lambda q: fake_answer(NO_ANSWER))
    assert report.false_refusals == 1.0
    assert report.accuracy == 0.0


def test_answer_eval_set_is_valid():
    page_counts = {
        path.name: len(PdfReader(path).pages)
        for path in (ROOT / "data" / "docs").glob("*.pdf")
    }
    cases = load_answer_cases(ROOT / "eval" / "answers.json")
    answerable = [c for c in cases if not c.should_refuse]
    assert len(answerable) >= 12
    assert sum(c.should_refuse for c in cases) >= 6
    for case in answerable:
        assert case.must_include and case.relevant, case.question
        for entry in case.relevant:
            source, page = entry.rsplit("#", 1)
            assert 1 <= int(page) <= page_counts[source], entry
