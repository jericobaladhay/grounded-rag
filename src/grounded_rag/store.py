"""A small exact vector index stored on disk.

For a few thousand chunks, comparing the query against every vector takes
well under a millisecond, so an exact NumPy search is simpler and more
accurate than an approximate vector database.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from grounded_rag.ingest import Chunk


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = vectors

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the k chunks most similar to the query, best first."""
        scores = self.vectors @ query_vector
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        chunks = [asdict(c) for c in self.chunks]
        (directory / "chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        vectors = np.load(directory / "vectors.npy")
        raw = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        return cls([Chunk(**c) for c in raw], vectors)
