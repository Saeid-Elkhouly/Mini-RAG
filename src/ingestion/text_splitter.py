"""Clean extracted text and split it into overlapping chunks for embedding."""

import re


def clean_text(text: str) -> str:
    """Normalize line endings and extra whitespace without changing document wording."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    """Split text into chunks up to chunk_size characters with character overlap.

    Chunking keeps each embedding focused on one topic, while overlap prevents
    important sentences at chunk boundaries from being cut off.
    """
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    text = text.strip()
    if not text:
        return []

    # Break into paragraphs first; split oversized paragraphs into sentences.
    units = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
        else:
            units.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph) if part.strip())

    chunks = []
    current = ""
    for unit in units:
        # Handle any single sentence longer than chunk_size by slicing characters.
        while len(unit) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(unit[:chunk_size].strip())
            unit = unit[chunk_size - overlap :].strip()

        candidate = f"{current}\n\n{unit}" if current else unit
        if current and len(candidate) > chunk_size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n{unit}".strip()
            if len(current) > chunk_size:
                current = unit
        else:
            current = candidate

    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_documents(pages: list[dict], chunk_size: int = 900, overlap: int = 120) -> list[dict]:
    """Clean and split loaded pages into chunk records ready for embedding and FAISS.

    Input: list of {"text": str, "metadata": dict} from load_documents().
    Output: list of smaller chunk dicts with the same source and page metadata.
    """
    records = []
    for page in pages:
        cleaned = clean_text(page["text"])
        for chunk in split_text(cleaned, chunk_size=chunk_size, overlap=overlap):
            if chunk:
                records.append({"text": chunk, "metadata": dict(page["metadata"])})
    return records
