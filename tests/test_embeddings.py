import json

import httpx
import numpy as np

from grounded_rag.embeddings import BATCH_SIZE, embed


def fake_ollama(requests: list[dict]) -> httpx.Client:
    """An httpx client whose 'Ollama' returns a fixed vector per input text."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200, json={"embeddings": [[3.0, 4.0]] * len(body["input"])}
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_vectors_are_normalized_to_unit_length():
    vectors = embed(["hello"], kind="document", client=fake_ollama([]))
    assert np.allclose(vectors, [[0.6, 0.8]])


def test_document_and_query_prefixes_are_added():
    requests: list[dict] = []
    client = fake_ollama(requests)
    embed(["a passage"], kind="document", client=client)
    embed(["a question"], kind="query", client=client)
    assert requests[0]["input"] == ["search_document: a passage"]
    assert requests[1]["input"] == ["search_query: a question"]


def test_large_inputs_are_sent_in_batches():
    requests: list[dict] = []
    texts = [f"text {i}" for i in range(BATCH_SIZE * 2 + 5)]
    vectors = embed(texts, kind="document", client=fake_ollama(requests))
    assert [len(r["input"]) for r in requests] == [BATCH_SIZE, BATCH_SIZE, 5]
    assert vectors.shape == (len(texts), 2)
