import json

import httpx
import numpy as np

from grounded_rag.generate import (
    NO_ANSWER,
    answer,
    build_messages,
    extract_citations,
)
from grounded_rag.ingest import Chunk
from grounded_rag.store import VectorStore

CHUNKS = [
    Chunk(
        "irr-p21-c3", "ra-10173-irr.pdf", 21, "Notify within seventy-two (72) hours."
    ),
    Chunk("act-p20-c0", "ra-10173-data-privacy-act.pdf", 20, "Fine of Php500,000."),
]


def make_store() -> VectorStore:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    return VectorStore(CHUNKS, vectors)


def fake_embed(texts: list[str], kind: str) -> np.ndarray:
    return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)


def fake_llm(reply: str, requests: list[dict]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": reply}})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_sources_are_numbered_with_file_and_page():
    messages = build_messages("How fast?", CHUNKS)
    user = messages[1]["content"]
    assert "[1] ra-10173-irr.pdf, page 21" in user
    assert "[2] ra-10173-data-privacy-act.pdf, page 20" in user
    assert user.endswith("Question: How fast?")
    assert NO_ANSWER in messages[0]["content"]


def test_citations_map_back_to_pages_and_skip_invalid_numbers():
    citations = extract_citations("Within 72 hours [1]. Also [1] and [7].", CHUNKS)
    assert [(c.number, c.source, c.page) for c in citations] == [
        (1, "ra-10173-irr.pdf", 21)
    ]


def test_answer_sends_retrieved_chunks_and_returns_citations():
    requests: list[dict] = []
    client = fake_llm("The Commission must be notified within 72 hours [1].", requests)

    result = answer("How fast?", make_store(), k=2, embed_fn=fake_embed, client=client)

    payload = requests[0]
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0
    assert "seventy-two (72) hours" in payload["messages"][1]["content"]
    assert result.citations[0].page == 21
    assert not result.is_refusal


def test_refusal_is_detected():
    client = fake_llm(NO_ANSWER, [])
    result = answer("Who won?", make_store(), embed_fn=fake_embed, client=client)
    assert result.is_refusal
    assert result.citations == []
