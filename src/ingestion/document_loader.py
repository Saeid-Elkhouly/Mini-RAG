"""Load PDF and plain-text documents with source metadata for RAG ingestion."""

from pathlib import Path
import warnings

from pypdf import PdfReader


def load_document(path: str | Path) -> list[dict]:
    """Read a PDF (page by page) or TXT file into a list of text/metadata dicts.

    Input: path to a .pdf or .txt file.
    Output: list of {"text": str, "metadata": {"source": filename, "page": int | None}}.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    try:
        if suffix == ".txt":
            text = path.read_text(encoding="utf-8-sig")
            if not text.strip():
                warnings.warn(f"Skipping empty text file: {path.name}", stacklevel=2)
                return []
            return [{"text": text, "metadata": {"source": path.name, "page": None}}]

        if suffix == ".pdf":
            reader = PdfReader(str(path))
            pages = []
            # Keep 1-based page numbers so final answers can cite the exact PDF page.
            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append({"text": text, "metadata": {"source": path.name, "page": page_number}})
            if not pages:
                warnings.warn(f"No extractable text found in {path.name} (scanned PDFs need OCR).", stacklevel=2)
            return pages

        warnings.warn(f"Skipping unsupported file: {path.name}", stacklevel=2)
    except Exception as exc:
        warnings.warn(f"Could not read {path.name}: {exc}", stacklevel=2)

    return []


def load_documents(directory: str | Path) -> list[dict]:
    """Load all .pdf and .txt files in a directory before cleaning and chunking."""
    directory = Path(directory)
    if not directory.exists():
        return []

    pages = []
    for path in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}:
            pages.extend(load_document(path))
    return pages
