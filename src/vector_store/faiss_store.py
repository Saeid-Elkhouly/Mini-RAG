"""Store normalized embeddings in FAISS and link them to JSON chunk records."""

import json
from pathlib import Path

import faiss
import numpy as np


class FaissStore:
    """Holds a FAISS vector index alongside its matching chunk texts and metadata."""

    def __init__(self):
        self.index = None
        self.records = []

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize vectors so inner product in FAISS equals cosine similarity."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Zero-length embeddings cannot be indexed")
        return np.ascontiguousarray(vectors / norms)

    def build(self, embeddings: np.ndarray, records: list[dict]) -> None:
        """Build a new FAISS index from chunk embeddings and store their text records."""
        vectors = self._normalize(embeddings)
        if len(vectors) != len(records):
            raise ValueError("Each embedding must map to exactly one record")
        self.records = list(records)
        # IndexFlatIP computes exact inner product; on normalized vectors this is cosine similarity.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        if len(vectors):
            self.index.add(vectors)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[dict]:
        """Return the top_k most similar chunk dicts with their similarity scores."""
        if self.index is None:
            raise RuntimeError("Build or load the FAISS index before searching")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not self.records:
            return []

        query = self._normalize(np.asarray(query_embedding).reshape(1, -1))
        scores, ids = self.index.search(query, min(top_k, len(self.records)))

        # FAISS returns integer row positions; use them to look up text and metadata.
        results = []
        for score, record_id in zip(scores[0], ids[0]):
            if record_id >= 0:
                results.append({**self.records[int(record_id)], "score": float(score)})
        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index (index.faiss) and chunk metadata (records.json)."""
        if self.index is None:
            raise RuntimeError("No index to save")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "records.json").write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "FaissStore":
        """Load saved index.faiss and records.json into a ready FaissStore."""
        directory = Path(directory)
        index_path = directory / "index.faiss"
        records_path = directory / "records.json"
        if not index_path.exists() or not records_path.exists():
            raise FileNotFoundError("FAISS index or records file is missing; rebuild the index")

        store = cls()
        store.index = faiss.read_index(str(index_path))
        store.records = json.loads(records_path.read_text(encoding="utf-8"))
        if store.index.ntotal != len(store.records):
            raise ValueError("FAISS index and JSON records are out of sync")
        return store
