"""Connect document indexing, retrieval, and Gemini generation into simple functions."""

from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from src.embeddings.embedding_model import embed_documents
from src.generation.llm import generate_answer
from src.generation.prompt_builder import build_prompt
from src.ingestion.document_loader import load_documents
from src.ingestion.text_splitter import chunk_documents
from src.retrieval.retriever import retrieve_chunks
from src.vector_store.faiss_store import FaissStore


def build_index(
    documents_dir: str | Path = "data/documents",
    index_dir: str | Path = "data/vector_store",
) -> FaissStore:
    """Load documents, chunk text, embed chunks with Gemini, and save the FAISS store."""
    load_dotenv()
    pages = load_documents(documents_dir)
    records = chunk_documents(pages)

    store = FaissStore()
    if records:
        embeddings = embed_documents([record["text"] for record in records])
        store.build(embeddings, records)
    else:
        store.build(np.empty((0, 1), dtype=np.float32), [])

    store.save(index_dir)
    return store


def load_or_build_index(
    documents_dir: str | Path = "data/documents",
    index_dir: str | Path = "data/vector_store",
) -> FaissStore:
    """Load saved index files if present, otherwise rebuild them from documents_dir."""
    index_dir = Path(index_dir)
    if (index_dir / "index.faiss").exists() and (index_dir / "records.json").exists():
        return FaissStore.load(index_dir)
    return build_index(documents_dir=documents_dir, index_dir=index_dir)


def answer_question(
    question: str,
    store: FaissStore | None = None,
    documents_dir: str | Path = "data/documents",
    index_dir: str | Path = "data/vector_store",
    top_k: int = 4,
) -> dict:
    """Run the full Q&A flow: ensure index -> retrieve chunks -> build prompt -> generate answer."""
    load_dotenv()
    if store is None:
        store = load_or_build_index(documents_dir=documents_dir, index_dir=index_dir)

    retrieved = retrieve_chunks(question, store, top_k=top_k)
    prompt = build_prompt(question, retrieved)
    answer = generate_answer(prompt)
    return {"question": question, "answer": answer, "sources": retrieved}
