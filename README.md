# Software Quality Assurance RAG Assistant

A simple, modular Retrieval-Augmented Generation (RAG) university project that answers questions about software quality assurance using the NIST *Procedure for Software Quality Assurance* PDF and Google Gemini.

## Main Features

- Loads `.pdf` (page-by-page with page numbers) and `.txt` files from `data/documents/`.
- Cleans whitespace and splits documents into overlapping paragraph/sentence-aware chunks.
- Generates vector embeddings via Google Gemini (`gemini-embedding-001`).
- Stores normalized vectors in a local FAISS index (`index.faiss`) alongside chunk text and source metadata (`records.json`).
- Retrieves top-K relevant chunks using cosine similarity and generates grounded answers with source citations via Gemini (`gemini-3.8-flash`).
- Automatically rebuilds the vector index from `data/documents/` if `index.faiss` or `records.json` is missing.

## Source Document

This project uses the NIST *Procedure for Software Quality Assurance* document as its knowledge source.

[NIST – Procedure for Software Quality Assurance (PDF)](https://www.nist.gov/system/files/documents/2018/01/12/procedure-for-software-qa-20180101.pdf)

## Technologies Used

- **Python 3.14**
- **Google Gen AI SDK (`google-genai`)** — embeddings and answer generation
- **FAISS (`faiss-cpu`)** & **NumPy** — vector normalization and similarity search
- **pypdf** — PDF text extraction
- **python-dotenv** — loading API configuration from `.env`
- **Jupyter** — interactive notebooks

## Project Structure

```text
mini-rag/
├── data/
│   ├── documents/
│   │   └── nist-software-qa-procedure.pdf
│   └── vector_store/                  # generated locally by document processing
├── notebooks/
│   ├── 01_document_processing.ipynb   # load PDF, chunk, embed, build FAISS index
│   └── 02_question_answering.ipynb    # load index, retrieve chunks, answer questions
├── src/
│   ├── embeddings/embedding_model.py  # embed_texts, embed_documents, embed_query
│   ├── generation/llm.py              # generate_answer
│   ├── generation/prompt_builder.py   # build_prompt
│   ├── ingestion/document_loader.py   # load_document, load_documents
│   ├── ingestion/text_splitter.py     # clean_text, split_text, chunk_documents
│   ├── retrieval/retriever.py         # retrieve_chunks
│   ├── vector_store/faiss_store.py    # FaissStore class
│   ├── gemini_errors.py               # format_gemini_error
│   └── rag_pipeline.py                # build_index, load_or_build_index, answer_question
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Environment Setup

1. Create and activate a Python virtual environment from the project root:

```powershell
python -m venv .venv-rag
.\.venv-rag\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Configure your Gemini API key:

Copy `.env.example` to `.env` (if `.env` does not already exist) and set your key from Google AI Studio:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_GENERATION_MODEL=gemini-3.8-flash
```

Keep `.env` private — it is excluded from Git by `.gitignore`.

## How to Run the Notebooks

With `.venv-rag` activated, launch Jupyter from the project root:

```powershell
jupyter notebook
```

1. **Run `notebooks/01_document_processing.ipynb`**:

   Loads documents from `data/documents/`, extracts and chunks text, generates Gemini embeddings, and saves `data/vector_store/index.faiss` and `data/vector_store/records.json`.

2. **Run `notebooks/02_question_answering.ipynb`**:

   Loads the saved FAISS index and records, embeds a question, retrieves the top matching chunks, builds a grounded prompt, and generates an answer with Gemini.

## Rebuilding the Vector Index

If you add, replace, or remove files in `data/documents/`, or if `data/vector_store/` is deleted, rebuild the index by re-running `notebooks/01_document_processing.ipynb` or via Python:

```python
from src.rag_pipeline import build_index

build_index()
```

Note: `answer_question()` also calls `load_or_build_index()`, which rebuilds the index automatically if `index.faiss` or `records.json` is missing.