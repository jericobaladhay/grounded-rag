"""Command-line entry point: build the index, search it, and answer questions."""

import argparse
import time
from pathlib import Path

from grounded_rag.embeddings import embed
from grounded_rag.evaluate import (
    evaluate,
    evaluate_answers,
    format_answer_report,
    format_report,
    load_answer_cases,
    load_cases,
)
from grounded_rag.generate import answer
from grounded_rag.ingest import load_directory
from grounded_rag.store import VectorStore

DOCS_DIR = Path("data/docs")
INDEX_DIR = Path("data/index")
EVAL_FILE = Path("eval/retrieval.json")
ANSWER_EVAL_FILE = Path("eval/answers.json")


def build_index() -> None:
    start = time.perf_counter()
    chunks = load_directory(DOCS_DIR)
    print(f"Embedding {len(chunks)} chunks...")
    vectors = embed([c.text for c in chunks], kind="document")
    VectorStore(chunks, vectors).save(INDEX_DIR)
    elapsed = time.perf_counter() - start
    print(f"Saved index to {INDEX_DIR} ({vectors.shape[1]} dimensions, {elapsed:.1f}s)")


def search(question: str, k: int) -> None:
    store = VectorStore.load(INDEX_DIR)
    query_vector = embed([question], kind="query")[0]
    for rank, (chunk, score) in enumerate(store.search(query_vector, k), start=1):
        print(f"\n#{rank}  score {score:.3f}  {chunk.source}, page {chunk.page}")
        print(chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""))


def ask(question: str) -> None:
    result = answer(question, VectorStore.load(INDEX_DIR))
    print(f"\n{result.text}\n")
    if result.citations:
        print("Sources:")
        for c in result.citations:
            print(f"  [{c.number}] {c.source}, page {c.page}")
    print(f"\n({result.latency_ms / 1000:.1f}s)")


def run_eval() -> None:
    store = VectorStore.load(INDEX_DIR)
    cases = load_cases(EVAL_FILE)
    # Embed every question in one batch instead of one request per question
    vectors = embed([c.question for c in cases], kind="query")
    by_question = dict(zip((c.question for c in cases), vectors, strict=True))

    def retrieve(question: str, k: int):
        return [chunk for chunk, _ in store.search(by_question[question], k)]

    report = evaluate(cases, retrieve)
    print(f"Evaluated {report.total} questions\n")
    print(format_report(report, label="Vector search"))


def run_answer_eval() -> None:
    store = VectorStore.load(INDEX_DIR)
    cases = load_answer_cases(ANSWER_EVAL_FILE)
    print(f"Answering {len(cases)} questions. This takes several minutes on a CPU.\n")

    def progress(i: int, total: int, question: str) -> None:
        print(f"  [{i}/{total}] {question}")

    report = evaluate_answers(cases, lambda q: answer(q, store), on_progress=progress)
    print()
    print(format_answer_report(report))


def main() -> None:
    parser = argparse.ArgumentParser(prog="grounded-rag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="embed the documents and save the index")
    search_cmd = commands.add_parser(
        "search", help="find the chunks closest to a question"
    )
    search_cmd.add_argument("question")
    search_cmd.add_argument("-k", type=int, default=3, help="number of results")
    ask_cmd = commands.add_parser("ask", help="answer a question with citations")
    ask_cmd.add_argument("question")
    commands.add_parser("eval", help="score retrieval against eval/retrieval.json")
    commands.add_parser(
        "eval-answers", help="score generated answers against eval/answers.json"
    )

    args = parser.parse_args()
    if args.command == "index":
        build_index()
    elif args.command == "search":
        search(args.question, args.k)
    elif args.command == "ask":
        ask(args.question)
    elif args.command == "eval":
        run_eval()
    else:
        run_answer_eval()
