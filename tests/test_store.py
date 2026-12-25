import numpy as np
import pytest

from grounded_rag.ingest import Chunk
from grounded_rag.store import VectorStore


def make_store() -> VectorStore:
    chunks = [
        Chunk(id=f"doc-p{i}-c0", source="doc.pdf", page=i, text=f"chunk {i}")
        for i in range(1, 4)
    ]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    return VectorStore(chunks, vectors)


def test_search_returns_closest_chunks_first():
    results = make_store().search(np.array([0.0, 1.0], dtype=np.float32), k=2)
    assert [chunk.page for chunk, _ in results] == [2, 3]
    assert results[0][1] == pytest.approx(1.0)


def test_save_and_load_round_trip(tmp_path):
    store = make_store()
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.chunks == store.chunks
    assert np.array_equal(loaded.vectors, store.vectors)


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        VectorStore([], np.zeros((1, 2), dtype=np.float32))
