"""Measure how often retrieval finds a page that answers the question."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from grounded_rag.ingest import Chunk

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
