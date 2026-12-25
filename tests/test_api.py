import numpy as np
import pytest
from fastapi.testclient import TestClient

from grounded_rag import api, generate
from grounded_rag.generate import NO_ANSWER, Answer, Citation
from grounded_rag.ingest import Chunk
from grounded_rag.store import VectorStore

CHUNK = Chunk("irr-p21-c3", "ra-10173-irr.pdf", 21, "Notify within 72 hours.")


@pytest.fixture
def client(monkeypatch):
    store = VectorStore([CHUNK], np.array([[1.0, 0.0]], dtype=np.float32))
    api.app.dependency_overrides[api.get_store] = lambda: store

    def fake_answer(question, store):
        if "NBA" in question:
            return Answer(NO_ANSWER, [], [(CHUNK, 0.41)], 900.0)
        return Answer(
            text="Within 72 hours [1].",
            citations=[Citation(1, "ra-10173-irr.pdf", 21)],
            retrieved=[(CHUNK, 0.8123)],
            latency_ms=1234.5,
        )

    monkeypatch.setattr(generate, "answer", fake_answer)
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_ask_returns_answer_citations_and_passages(client):
    resp = client.post(
        "/api/ask", json={"question": "How fast must breaches be reported?"}
    )
    data = resp.json()
    assert resp.status_code == 200
    assert data["answer"] == "Within 72 hours [1]."
    assert data["refused"] is False
    assert data["citations"] == [
        {"number": 1, "source": "ra-10173-irr.pdf", "page": 21}
    ]
    assert data["passages"][0]["score"] == 0.812
    assert data["latency_ms"] == 1234


def test_refusals_are_flagged(client):
    data = client.post("/api/ask", json={"question": "Who won the NBA Finals?"}).json()
    assert data["refused"] is True
    assert data["citations"] == []


@pytest.mark.parametrize("question", ["", "hi", "x" * 501])
def test_invalid_questions_are_rejected(client, question):
    assert client.post("/api/ask", json={"question": question}).status_code == 422


def test_chat_page_has_security_headers(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Data Privacy Act Assistant" in resp.text
    assert "script-src 'self'" in resp.headers["Content-Security-Policy"]
    assert client.get("/app.js").status_code == 200


def test_missing_index_returns_helpful_error(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "INDEX_DIR", tmp_path)
    api.get_store.cache_clear()
    with pytest.raises(api.HTTPException) as error:
        api.get_store()
    assert error.value.status_code == 503
    assert "grounded-rag index" in error.value.detail
    api.get_store.cache_clear()
