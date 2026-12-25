"""Turn text into embedding vectors using a local Ollama model."""

import os
from typing import Literal

import httpx
import numpy as np

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
BATCH_SIZE = 32

# nomic-embed-text is trained with these prefixes. Using them noticeably
# improves retrieval, because questions and passages are embedded differently.
PREFIXES = {"document": "search_document: ", "query": "search_query: "}


def embed(
    texts: list[str],
    kind: Literal["document", "query"],
    client: httpx.Client | None = None,
) -> np.ndarray:
    """Return one unit-length vector per text, as a (len(texts), dim) array."""
    client = client or httpx.Client(timeout=120)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = [PREFIXES[kind] + t for t in texts[start : start + BATCH_SIZE]]
        resp = client.post(
            f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": batch}
        )
        resp.raise_for_status()
        vectors.extend(resp.json()["embeddings"])

    matrix = np.asarray(vectors, dtype=np.float32)
    # Normalize so that a dot product equals cosine similarity
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)
