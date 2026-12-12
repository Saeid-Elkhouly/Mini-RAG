"""Build a grounded prompt from retrieved chunks and the user question."""


def build_prompt(question: str, retrieved: list[dict]) -> str:
    """Format retrieved chunks with source/page labels into a strict Gemini prompt.

    Why: Instructing Gemini to rely only on the supplied excerpts prevents outside
    guessing and helps the model refuse when the documents lack the answer.
    """
    context_blocks = []
    for item in retrieved:
        metadata = item.get("metadata", {})
        page = f", page {metadata['page']}" if metadata.get("page") else ""
        source_label = f"[Source: {metadata.get('source', 'unknown')}{page}]"
        context_blocks.append(f"{source_label}\n{item['text']}")

    context_text = "\n\n".join(context_blocks) or "No relevant context was retrieved."
    return (
        "Answer the question using only the source excerpts below. Do not use outside knowledge "
        "or guess. If the excerpts do not provide enough information, say that the answer was "
        "not found in the available documents. Cite source filename and page when available.\n\n"
        f"Source excerpts:\n{context_text}\n\nQuestion: {question}\nAnswer:"
    )
