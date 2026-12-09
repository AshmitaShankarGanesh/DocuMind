# DocuMind – AI Document Assistant

**DocuMind** is a Retrieval-Augmented Generation (RAG) document question-answering application built with Python, Streamlit, PyPDF, LangChain, HuggingFace Sentence Transformers, FAISS, and the Groq LLM API.

Upload one or more text-based PDF documents, index their contents into an in-memory FAISS vector store, and ask natural-language questions answered strictly from your uploaded documents with page-level source citations and inspectable retrieved excerpts.

---

## Problem Statement & Motivation

Reading and cross-referencing long PDFs—such as technical manuals, policy handbooks, event brochures, or research reports—is slow and error-prone when done manually. Standard keyword search misses semantically related passages, while general-purpose LLM chat interfaces can hallucinate facts not present in the source material.

**DocuMind** solves this by combining local semantic vector retrieval with strict grounded prompting:

- Every answer is generated **solely from the top-K retrieved PDF excerpts** (chat history is never injected as document context).
- If the uploaded documents do not contain enough information, DocuMind responds with a clear fallback message rather than guessing.
- Every response includes deduplicated **filename + page number citations** and an expandable **source excerpt inspector** showing exact retrieved text and L2 distance scores.

---

## Key Features

- **Multi-PDF Upload & Validation**: Validates `.pdf` extension, non-empty content, `50 MB` per-file size limit (`MAX_FILE_SIZE_MB`), and `%PDF-` magic header; isolates per-file errors for corrupted, encrypted/password-protected, zero-page, or image-only PDFs.
- **Page-Level Extraction & Unicode Currency Preservation**: Extracts text page-by-page using `pypdf` with `source`, `page` (1-indexed), and `total_pages` metadata, including font-encoding and context-aware recovery for the Indian Rupee symbol (`₹`).
- **Recursive Text Chunking**: Splits extracted pages using `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`) while preserving metadata and `chunk_index`.
- **Cached Local Embeddings**: Loads `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized vectors on CPU) once per server process via `@st.cache_resource` and `@lru_cache`.
- **FAISS Similarity Search**: Indexes all uploaded PDFs together in an in-memory FAISS vector store with one-click **Rebuild Index** when files change and **Clear Docs** to reset the session.
- **Strictly Grounded Groq LLM Responses**: Queries `ChatGroq` (`llama-3.1-8b-instant`, `temperature=0.1`) with a strict system prompt that forbids external knowledge or fabrication.
- **Citations & Excerpt Inspector**: Displays deduplicated source citations (`filename` + `Page N`) and an expandable **View Retrieved Source Excerpts** panel with L2 distance scores.

---

## Technology Stack

| Component | Technology |
| :--- | :--- |
| Language | Python 3.10+ (tested on Python 3.12) |
| Web UI | Streamlit |
| PDF Parsing | PyPDF (`pypdf`) |
| Text Splitting | LangChain (`langchain-text-splitters`) |
| Embeddings | HuggingFace (`sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface`) |
| Vector Store | FAISS (`faiss-cpu` via `langchain-community`) |
| LLM Inference | Groq API (`langchain-groq`, `llama-3.1-8b-instant`) |
| Configuration | `python-dotenv` |
| Testing | `pytest`, `reportlab`, `streamlit.testing.v1.AppTest` |

---

## System Architecture

```mermaid
flowchart TD
    A["Uploaded PDF(s) via Streamlit Sidebar"] --> B["Validation (Extension, Size <= 50 MB, %PDF- Header)"]
    B --> C["PyPDF Page-Level Extraction & Rupee Normalization"]
    C --> D["RecursiveCharacterTextSplitter (1000 chars / 200 overlap)"]
    D --> E["HuggingFace Embeddings (all-MiniLM-L6-v2, 384-dim)"]
    E --> F["In-Memory FAISS Vector Index"]

    Q["User Question (Streamlit Chat Input)"] --> QE["Query Embedding (all-MiniLM-L6-v2)"]
    QE --> F
    F -->|"Top-4 Chunks + L2 Scores"| G["Context Formatter & Strict Grounded Prompt"]
    G --> H["Groq LLM (llama-3.1-8b-instant)"]
    H --> I["Grounded Answer + Deduplicated Citations + Source Excerpts"]
```

---

## How the RAG Pipeline Works

1. **PDF Extraction (`core/pdf_processor.py`)**:
   - `validate_pdf_file` checks file extension, byte size, and `%PDF-` header.
   - `extract_text_from_pdf` opens the PDF with `pypdf.PdfReader`, rejects encrypted/unreadable/blank files, normalizes non-standard Rupee glyph encodings and broken `/ToUnicode` mappings where a TrueType `cmap` is available, and runs context-aware `normalize_extracted_text` so `₹` amounts are preserved without altering legitimate square bullets (`■`).
2. **Text Chunking (`core/text_splitter.py`)**:
   - `split_documents` splits each page `Document` using `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", ". ", " ", ""]`, `chunk_size=1000`, and `chunk_overlap=200`, retaining `source`, `page`, `total_pages`, and `chunk_index`.
3. **Embedding Generation (`core/embeddings.py`)**:
   - `get_embedding_model` loads `sentence-transformers/all-MiniLM-L6-v2` on CPU with normalized embeddings (`normalize_embeddings=True`), attempting local cache first before falling back to HuggingFace Hub.
4. **FAISS Vector Search (`core/vector_store.py`)**:
   - `create_vector_store` / `rebuild_vector_store` builds an in-memory FAISS index from the chunked documents.
   - `retrieve_relevant_chunks` runs `similarity_search_with_score` for the top `k=4` chunks.
5. **Context Retrieval & Prompting (`core/rag_pipeline.py`)**:
   - `format_context` formats each retrieved chunk with `[Excerpt N | Source: <filename> | Page: <page>]`.
   - `_RAG_PROMPT` sends only the retrieved excerpts and current user question to the model—never prior chat turns.
6. **Groq LLM Response Generation (`core/rag_pipeline.py`)**:
   - `create_llm` initializes `ChatGroq` using `GROQ_API_KEY` and `GROQ_MODEL_NAME`.
   - If the retrieved context cannot answer the question, the model returns:
     `"I couldn't find sufficient information in the uploaded documents to answer this question."`

---

## Project Folder Structure

```text
DocuMind/
├── app.py                     # Streamlit UI, sidebar manager, chat interface, excerpt inspector
├── config.py                  # Environment loading and application/RAG configuration constants
├── pytest.ini                 # Pytest configuration
├── requirements.txt           # Python dependencies
├── .env.example               # Template environment variables (placeholders only)
├── .gitignore                 # Excludes .env, secrets, venv, caches, and local data
├── README.md                  # Project documentation
├── .streamlit/
│   └── config.toml            # Light blue-and-white Streamlit theme settings
├── core/
│   ├── __init__.py
│   ├── embeddings.py          # Cached HuggingFace Sentence Transformer loader
│   ├── pdf_processor.py       # PDF validation, PyPDF extraction, and Rupee normalization
│   ├── rag_pipeline.py        # Context formatting, grounded prompt, and Groq LLM execution
│   ├── text_splitter.py       # RecursiveCharacterTextSplitter wrapper
│   └── vector_store.py        # FAISS index creation, rebuilding, and similarity search
├── utils/
│   ├── __init__.py
│   └── helpers.py             # File validation, byte/name helpers, citation deduplication
├── tests/
│   └── test_documind.py       # Automated unit, RAG pipeline, and Streamlit AppTest suite
└── data/
    └── .gitkeep
```

---

## Installation & Setup (Windows)

### 1. Clone the Repository

```powershell
git clone https://github.com/AshmitaShankarGanesh/DocuMind.git
cd DocuMind
```

### 2. Create and Activate a Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

---

## Groq API Key Configuration

1. Create an API key in the [Groq Console](https://console.groq.com/keys).
2. Copy `.env.example` to `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

3. Open `.env` and replace the placeholder with your actual key:

   ```env
   GROQ_API_KEY=your_actual_groq_api_key
   ```

4. Optional configuration overrides in `.env` (defaults shown in `.env.example`):
   - `GROQ_MODEL_NAME=llama-3.1-8b-instant`
   - `LLM_TEMPERATURE=0.1`
   - `EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2`
   - `CHUNK_SIZE=1000`
   - `CHUNK_OVERLAP=200`
   - `TOP_K_RESULTS=4`
   - `MAX_FILE_SIZE_MB=50`

> **Security Note:** `.env` and `.streamlit/secrets.toml` are listed in `.gitignore`. Never commit real API keys to version control.

---

## Running the Streamlit Application

With your virtual environment activated:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`), upload one or more PDFs in the **Document Manager** sidebar, click **Process PDFs**, and ask questions in the chat input.

---

## Example Questions & Expected Behaviour

- **Grounded factual lookup**: *"What is the first-place prize mentioned in the brochure?"*
  - Expected: Returns the exact figure (e.g., `₹25,000`) grounded in the retrieved chunk, with filename/page citations and expandable source excerpts.
- **Cross-document comparison**: *"Compare the leave policy in handbook.pdf and policy.pdf."*
  - Expected: Synthesizes retrieved passages from both PDFs and cites both filenames and page numbers.
- **Out-of-scope question**: *"What is the weather forecast in Tokyo tomorrow?"*
  - Expected: Returns `"I couldn't find sufficient information in the uploaded documents to answer this question."` instead of fabricating an answer.

---

## Running Tests

Activate the virtual environment and run the full test suite:

```powershell
.\venv\Scripts\Activate.ps1
pytest -v
```

The test suite (`tests/test_documind.py`) covers:
- Single and multi-PDF validation and page-level extraction
- Graceful rejection of non-PDFs, empty files, corrupted PDFs, and blank/image-only PDFs
- Recursive chunking with metadata preservation
- Local HuggingFace embeddings and FAISS top-K retrieval
- Grounded RAG prompt construction, citation deduplication, and unanswerable fallback
- Index rebuilding and missing `GROQ_API_KEY` error handling
- Indian Rupee (`₹`) recovery across standard-font PDFs, `/Encoding /Differences`, broken `/ToUnicode` with TTF `cmap`, preservation of legitimate square bullets (`■`), and end-to-end RAG + Streamlit `AppTest` rendering

---

## Current Limitations

- **No OCR for scanned PDFs**: Image-only/scanned PDFs without an embedded text layer raise a clear error (`"No extractable text found..."`) rather than running OCR.
- **In-memory FAISS index**: The vector store lives in the Streamlit session (`st.session_state`) and is rebuilt when files change or the session resets.
- **Password-protected PDFs**: Encrypted PDFs that cannot be unlocked with an empty password are rejected.
- **Single-turn retrieval context**: Each question retrieves fresh chunks independently; multi-turn conversational coreference (e.g., *"tell me more about that"*) is not resolved against prior chat turns.

---

## Future Enhancements

- Add optional OCR fallback (e.g., Tesseract / `pytesseract`) for scanned image-based PDFs.
- Support persistent FAISS index storage on disk for large document collections.
- Add support for additional document formats (`.docx`, `.txt`, `.md`).
- Implement hybrid retrieval (BM25 + dense vector search) and optional query rewriting for follow-up questions.
