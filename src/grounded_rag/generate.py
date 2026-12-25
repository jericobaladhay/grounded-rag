"""Answer a question from retrieved chunks, citing the sources it used."""

import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import numpy as np

from grounded_rag.embeddings import OLLAMA_URL, embed
from grounded_rag.ingest import Chunk
from grounded_rag.store import VectorStore

CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
NO_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You answer questions using only the numbered sources provided.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- After each fact, cite its source number in square brackets, like [2].
- If the sources do not contain the answer, reply exactly: {NO_ANSWER}
- Keep the answer under 120 words."""

CITATION = re.compile(r"\[(\d+)\]")

Embedder = Callable[[list[str], str], np.ndarray]


@dataclass(frozen=True)
class Citation:
    number: int
    source: str
    page: int


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    retrieved: list[tuple[Chunk, float]]
    latency_ms: float

    @property
    def is_refusal(self) -> bool:
        return NO_ANSWER.lower() in self.text.lower()


def build_messages(question: str, chunks: list[Chunk]) -> list[dict]:
    """Number each chunk so the model can cite it as [1], [2], and so on."""
    sources = "\n\n".join(
        f"[{n}] {c.source}, page {c.page}\n{c.text}"
        for n, c in enumerate(chunks, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"},
    ]


def extract_citations(text: str, chunks: list[Chunk]) -> list[Citation]:
    """Map [n] markers in the answer back to their chunks, ignoring invalid numbers."""
    seen: list[int] = []
    for match in CITATION.findall(text):
        n = int(match)
        if 1 <= n <= len(chunks) and n not in seen:
            seen.append(n)
    return [Citation(n, chunks[n - 1].source, chunks[n - 1].page) for n in seen]


def answer(
    question: str,
    store: VectorStore,
    k: int = 5,
    embed_fn: Embedder = embed,
    client: httpx.Client | None = None,
) -> Answer:
    start = time.perf_counter()
    query_vector = embed_fn([question], "query")[0]
    retrieved = store.search(query_vector, k)
    chunks = [chunk for chunk, _ in retrieved]

    client = client or httpx.Client(timeout=300)
    resp = client.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": build_messages(question, chunks),
            "stream": False,
            # temperature 0 makes answers repeatable, which keeps evaluation fair
            "options": {"temperature": 0, "num_ctx": 4096},
        },
    )
    resp.raise_for_status()
    text = resp.json()["message"]["content"].strip()

    return Answer(
        text=text,
        citations=extract_citations(text, chunks),
        retrieved=retrieved,
        latency_ms=(time.perf_counter() - start) * 1000,
    )
