"""Retrieve the most relevant document chunks for a user question."""

from src.embeddings.embedding_model import embed_query
from src.vector_store.faiss_store import FaissStore


def retrieve_chunks(question: str, store: FaissStore, top_k: int = 4) -> list[dict]:
    """Embed the user question and search FAISS for the top_k closest chunks.

    Input: question string and a loaded/built FaissStore.
    Output: list of matching chunk dicts (text, metadata, score) for prompt building.
    """
    if not store.records:
        return []
    query_vector = embed_query(question)
    return store.search(query_vector, top_k=top_k)
