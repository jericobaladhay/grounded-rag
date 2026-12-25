"""Measure retrieval quality and answer quality against labeled questions."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from grounded_rag.ingest import Chunk

if TYPE_CHECKING:
    from grounded_rag.generate import Answer

Retriever = Callable[[str, int], list[Chunk]]


@dataclass(frozen=True)
class EvalCase:
    question: str
    relevant: frozenset[str]  # entries like "ra-10173-irr.pdf#21"


@dataclass
class EvalReport:
    total: int
    hit_at: dict[int, float]  # k -> share of questions with a relevant page in top k
    mrr: float  # mean reciprocal rank of the first relevant result
    misses: list[str] = field(default_factory=list)


def load_cases(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(c["question"], frozenset(c["relevant"])) for c in raw]


def first_relevant_rank(results: list[Chunk], relevant: frozenset[str]) -> int | None:
    """1-based rank of the first result from a relevant page, or None."""
    for rank, chunk in enumerate(results, start=1):
        if f"{chunk.source}#{chunk.page}" in relevant:
            return rank
    return None


def evaluate(
    cases: list[EvalCase], retrieve: Retriever, ks: tuple[int, ...] = (1, 3, 5)
) -> EvalReport:
    depth = max(ks)
    ranks = []
    misses = []
    for case in cases:
        rank = first_relevant_rank(retrieve(case.question, depth), case.relevant)
        ranks.append(rank)
        if rank is None:
            misses.append(case.question)

    total = len(cases)
    hit_at = {k: sum(1 for r in ranks if r and r <= k) / total for k in ks}
    mrr = sum(1 / r for r in ranks if r) / total
    return EvalReport(total=total, hit_at=hit_at, mrr=mrr, misses=misses)


def format_report(report: EvalReport, label: str) -> str:
    """Render the report as a Markdown table row set, ready for the README."""
    headers = " | ".join(f"Hit@{k}" for k in report.hit_at)
    values = " | ".join(f"{v:.0%}" for v in report.hit_at.values())
    lines = [
        f"| Method | {headers} | MRR |",
        "|---" * (len(report.hit_at) + 2) + "|",
        f"| {label} | {values} | {report.mrr:.2f} |",
    ]
    if report.misses:
        lines.append(f"\nNot found in top {max(report.hit_at)} ({len(report.misses)}):")
        lines.extend(f"- {q}" for q in report.misses)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Answer quality: does the generated answer state the right facts, cite a
# correct page, and refuse questions the documents cannot answer?
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnswerCase:
    question: str
    # Every group must be matched by at least one of its alternatives,
    # e.g. (("72", "seventy-two"),) accepts either way of writing the number.
    must_include: tuple[tuple[str, ...], ...] = ()
    relevant: frozenset[str] = frozenset()
    should_refuse: bool = False


@dataclass
class AnswerReport:
    answerable: int
    unanswerable: int
    accuracy: float  # answerable questions whose answer states every required fact
    citation_accuracy: float  # answerable questions that cite at least one right page
    correct_refusals: float  # unanswerable questions that were refused
    false_refusals: float  # answerable questions that were wrongly refused
    avg_latency_s: float
    failures: list[str] = field(default_factory=list)


def load_answer_cases(path: Path) -> list[AnswerCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        AnswerCase(
            question=c["question"],
            must_include=tuple(tuple(group) for group in c.get("must_include", [])),
            relevant=frozenset(c.get("relevant", [])),
            should_refuse=c.get("should_refuse", False),
        )
        for c in raw
    ]


def contains_facts(text: str, must_include: tuple[tuple[str, ...], ...]) -> bool:
    lowered = text.lower()
    return all(any(alt.lower() in lowered for alt in group) for group in must_include)


def evaluate_answers(
    cases: list[AnswerCase],
    ask: Callable[[str], "Answer"],
    on_progress: Callable[[int, int, str], None] | None = None,
) -> AnswerReport:
    answerable = [c for c in cases if not c.should_refuse]
    unanswerable = [c for c in cases if c.should_refuse]
    correct = cited = refused_ok = refused_wrong = 0
    latencies: list[float] = []
    failures: list[str] = []

    for i, case in enumerate(cases, start=1):
        if on_progress:
            on_progress(i, len(cases), case.question)
        result = ask(case.question)
        latencies.append(result.latency_ms / 1000)

        if case.should_refuse:
            if result.is_refusal:
                refused_ok += 1
            else:
                failures.append(f"Should have refused: {case.question}")
            continue

        if result.is_refusal:
            refused_wrong += 1
            failures.append(f"Wrongly refused: {case.question}")
            continue
        if contains_facts(result.text, case.must_include):
            correct += 1
        else:
            failures.append(f"Missing facts: {case.question}")
        if any(f"{c.source}#{c.page}" in case.relevant for c in result.citations):
            cited += 1
        else:
            failures.append(f"No correct citation: {case.question}")

    def share(count: int, total: int) -> float:
        return count / total if total else 0.0

    return AnswerReport(
        answerable=len(answerable),
        unanswerable=len(unanswerable),
        accuracy=share(correct, len(answerable)),
        citation_accuracy=share(cited, len(answerable)),
        correct_refusals=share(refused_ok, len(unanswerable)),
        false_refusals=share(refused_wrong, len(answerable)),
        avg_latency_s=sum(latencies) / len(latencies) if latencies else 0.0,
        failures=failures,
    )


def format_answer_report(report: AnswerReport) -> str:
    rows = [
        (f"Answer accuracy ({report.answerable} answerable)", report.accuracy),
        ("Citation accuracy", report.citation_accuracy),
        (
            f"Correct refusals ({report.unanswerable} unanswerable)",
            report.correct_refusals,
        ),
        ("False refusals", report.false_refusals),
    ]
    lines = ["| Metric | Result |", "|---|---|"]
    lines += [f"| {name} | {value:.0%} |" for name, value in rows]
    lines.append(f"| Average latency | {report.avg_latency_s:.1f}s |")
    if report.failures:
        lines.append(f"\nFailures ({len(report.failures)}):")
        lines.extend(f"- {f}" for f in report.failures)
    return "\n".join(lines)
