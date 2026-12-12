"""Generate vector embeddings with Google Gemini for documents and queries."""

import os

import numpy as np
from google import genai
from google.genai import types

from src.gemini_errors import format_gemini_error

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    model: str | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Convert a list of texts into a 2D float32 NumPy array of embeddings.

    Both document chunks and user questions must use the same embedding model
    so their vectors live in the same semantic space for FAISS similarity search.
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model_name = model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    client = genai.Client()  # Reads GEMINI_API_KEY from environment variables.
    vectors = []

    try:
        # Send texts in batches so large documents stay within API request limits.
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = client.models.embed_content(
                model=model_name,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors.extend(item.values for item in response.embeddings)
    except Exception as exc:
        raise RuntimeError(format_gemini_error("embedding", exc)) from exc

    result = np.asarray(vectors, dtype=np.float32)
    if result.ndim != 2 or len(result) != len(texts) or not np.isfinite(result).all():
        raise RuntimeError("Gemini returned invalid or incomplete embeddings")
    return result


def embed_documents(texts: list[str], model: str | None = None) -> np.ndarray:
    """Embed document chunks using RETRIEVAL_DOCUMENT task type before FAISS indexing."""
    return embed_texts(texts, task_type="RETRIEVAL_DOCUMENT", model=model)


def embed_query(text: str, model: str | None = None) -> np.ndarray:
    """Embed one user question as a 1D vector for FAISS similarity search."""
    return embed_texts([text], task_type="RETRIEVAL_QUERY", model=model)[0]
