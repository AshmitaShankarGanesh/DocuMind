"""DocuMind – Streamlit user interface and session management."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    GROQ_MODEL_NAME,
    TOP_K_RESULTS,
    is_groq_configured,
)
from core.vector_store import rebuild_vector_store
from core.embeddings import get_embedding_model
from core.pdf_processor import PDFDocumentStats, extract_text_from_pdfs
from core.rag_pipeline import RAGPipelineError, answer_question
from core.text_splitter import split_documents
from utils.helpers import (
    SourceCitation,
    format_citations_markdown,
    format_file_size,
)


st.set_page_config(
    page_title=f"{APP_TITLE} – AI Document Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_styles() -> None:
    """Apply a clean light blue-and-white theme styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }
        section[data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
        .documind-header {
            background: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 100%);
            border: 1px solid #DBEAFE;
            border-left: 5px solid #2563EB;
            border-radius: 10px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1rem;
        }
        .documind-title {
            font-size: 2rem;
            font-weight: 700;
            color: #1E3A8A;
            margin: 0;
            line-height: 1.2;
        }
        .documind-subtitle {
            font-size: 1rem;
            color: #475569;
            margin: 0.25rem 0 0 0;
        }
        .metric-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2563EB;
            border-radius: 8px;
            padding: 0.8rem 1rem;
            text-align: left;
        }
        .metric-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.2rem;
        }
        .metric-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #1E3A8A;
        }
        .empty-state-box {
            background-color: #F8FAFC;
            border: 1px dashed #93C5FD;
            border-radius: 10px;
            padding: 1.5rem;
            margin-top: 0.5rem;
        }
        .citation-bar {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 6px;
            padding: 0.45rem 0.75rem;
            margin-top: 0.5rem;
            font-size: 0.88rem;
            color: #1E40AF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading HuggingFace embedding model...")
def _load_cached_embeddings():
    """Load the Sentence Transformer embedding model once per server process."""
    return get_embedding_model()


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "messages": [],
        "vector_store": None,
        "doc_stats": [],
        "total_chunks": 0,
        "indexed_signature": (),
        "processing_errors": [],
        "processing_status": "No documents indexed yet.",
        "uploader_key": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _compute_file_signature(uploaded_files: list[Any]) -> tuple[tuple[str, int], ...]:
    """Return a deterministic signature of currently uploaded filenames and sizes."""
    return tuple((f.name, f.size) for f in uploaded_files)


def _process_uploaded_pdfs(uploaded_files: list[Any]) -> None:
    """Extract, chunk, embed, and index uploaded PDFs into FAISS."""
    if not uploaded_files:
        st.session_state.vector_store = None
        st.session_state.doc_stats = []
        st.session_state.total_chunks = 0
        st.session_state.indexed_signature = ()
        st.session_state.processing_errors = []
        st.session_state.processing_status = "No documents indexed yet."
        return

    with st.spinner("Extracting text, chunking pages, and building FAISS index..."):
        batch_result = extract_text_from_pdfs(uploaded_files)
        st.session_state.processing_errors = batch_result.errors
        st.session_state.doc_stats = batch_result.stats_list

        if not batch_result.documents:
            st.session_state.vector_store = None
            st.session_state.total_chunks = 0
            st.session_state.indexed_signature = ()
            st.session_state.processing_status = (
                "Processing failed: no valid text could be extracted."
            )
            return

        chunks = split_documents(
            batch_result.documents,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        embeddings = _load_cached_embeddings()
        st.session_state.vector_store = rebuild_vector_store(chunks, embeddings)
        st.session_state.total_chunks = len(chunks)
        st.session_state.indexed_signature = _compute_file_signature(uploaded_files)
        st.session_state.processing_status = (
            f"Ready — indexed {len(batch_result.stats_list)} document(s), "
            f"{batch_result.total_pages} page(s), {len(chunks)} chunk(s)."
        )


def _clear_chat() -> None:
    """Clear conversation messages without removing indexed documents."""
    st.session_state.messages = []


def _clear_all_documents() -> None:
    """Clear uploaded files, FAISS index, stats, and chat history."""
    st.session_state.vector_store = None
    st.session_state.doc_stats = []
    st.session_state.total_chunks = 0
    st.session_state.indexed_signature = ()
    st.session_state.processing_errors = []
    st.session_state.processing_status = "No documents indexed yet."
    st.session_state.messages = []
    st.session_state.uploader_key += 1


def _render_sidebar() -> None:
    """Render the sidebar for PDF upload, indexing, and session controls."""
    with st.sidebar:
        st.markdown("## Document Manager")
        st.caption("Upload one or more PDF files to build your searchable knowledge base.")

        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Supported format: text-based PDF documents.",
        )

        current_signature = _compute_file_signature(uploaded_files or [])
        index_stale = bool(uploaded_files) and (
            current_signature != st.session_state.indexed_signature
        )

        col1, col2 = st.columns(2)
        with col1:
            process_label = (
                "Rebuild Index"
                if st.session_state.vector_store is not None
                else "Process PDFs"
            )
            if st.button(
                process_label,
                type="primary",
                use_container_width=True,
                disabled=not uploaded_files,
            ):
                _process_uploaded_pdfs(uploaded_files)

        with col2:
            if st.button(
                "Clear Docs",
                use_container_width=True,
                disabled=(
                    st.session_state.vector_store is None and not uploaded_files
                ),
            ):
                _clear_all_documents()
                st.rerun()

        if index_stale:
            st.info(
                "Uploaded files changed. Click **Process PDFs** / **Rebuild Index** "
                "to update the FAISS index."
            )
        elif not uploaded_files and st.session_state.vector_store is not None:
            st.warning(
                "All files were removed from the uploader. Click **Clear Docs** to "
                "reset the index."
            )

        if st.button(
            "Clear Chat History",
            use_container_width=True,
            disabled=not st.session_state.messages,
        ):
            _clear_chat()
            st.rerun()

        st.divider()
        st.markdown("### Processing Status")
        if st.session_state.vector_store is not None:
            st.success(st.session_state.processing_status)
        else:
            st.info(st.session_state.processing_status)

        if st.session_state.processing_errors:
            st.markdown("#### File Warnings / Errors")
            for fname, err_msg in st.session_state.processing_errors:
                st.error(f"**{fname}**: {err_msg}")

        if st.session_state.doc_stats:
            st.markdown("### Indexed Documents")
            for stat in st.session_state.doc_stats:
                st.markdown(
                    f"- **{stat.filename}**  \n"
                    f"  {stat.num_pages} page(s) · {stat.total_chars:,} chars · "
                    f"{format_file_size(stat.size_bytes)}"
                )

        st.divider()
        st.markdown("### Configuration")
        if is_groq_configured():
            st.success(f"Groq API Key: Configured (`{GROQ_MODEL_NAME}`)")
        else:
            st.warning(
                "Groq API Key: Not configured. Set `GROQ_API_KEY` in `.env` "
                "(copy `.env.example` to `.env`) to generate answers."
            )
        st.caption(
            f"Chunk size: {CHUNK_SIZE} chars · Overlap: {CHUNK_OVERLAP} chars · "
            f"Top-K: {TOP_K_RESULTS}"
        )


def _render_header_and_metrics() -> None:
    """Render application title banner and document index metrics."""
    st.markdown(
        f"""
        <div class="documind-header">
            <div class="documind-title">📘 {APP_TITLE}</div>
            <p class="documind-subtitle">{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    doc_stats: list[PDFDocumentStats] = st.session_state.doc_stats
    num_docs = len(doc_stats)
    total_pages = sum(s.num_pages for s in doc_stats)
    total_chars = sum(s.total_chars for s in doc_stats)
    total_chunks = st.session_state.total_chunks

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("Uploaded Documents", str(num_docs)),
        ("Total Pages", str(total_pages)),
        ("Extracted Characters", f"{total_chars:,}"),
        ("Indexed Chunks", str(total_chunks)),
    ]
    for col, (label, val) in zip((c1, c2, c3, c4), metrics):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.write("")


def _render_empty_state() -> None:
    """Render helpful onboarding instructions when no documents are indexed."""
    st.markdown(
        """
        <div class="empty-state-box">
            <h4 style="color:#1E3A8A; margin-top:0;">Get Started with DocuMind</h4>
            <ol style="color:#334155; margin-bottom:0.75rem;">
                <li>Upload one or more PDF files using the <strong>Document Manager</strong> sidebar on the left.</li>
                <li>Click <strong>Process PDFs</strong> to extract text, split into chunks, and build the FAISS vector index.</li>
                <li>Ask natural-language questions below—DocuMind retrieves the most relevant passages and cites exact filenames and page numbers.</li>
            </ol>
            <p style="color:#64748B; margin-bottom:0; font-size:0.9rem;">
                <strong>Note:</strong> Answers are strictly grounded in your uploaded PDFs. If an answer is not present in the documents, DocuMind will tell you clearly instead of guessing.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_message_sources(msg: dict[str, Any]) -> None:
    """Render deduplicated citations and expandable retrieved source chunks."""
    citations: list[SourceCitation] = msg.get("citations", [])
    retrieved_chunks: list[dict[str, Any]] = msg.get("retrieved_chunks", [])

    if citations:
        citation_label = (
            "Sources:"
            if msg.get("has_sufficient_context", True)
            else "Inspected sources (insufficient match):"
        )
        st.markdown(
            f'<div class="citation-bar"><strong>{citation_label}</strong> '
            f"{format_citations_markdown(citations)}</div>",
            unsafe_allow_html=True,
        )

    if retrieved_chunks:
        with st.expander(
            f"View Retrieved Source Excerpts ({len(retrieved_chunks)} chunk(s))",
            expanded=False,
        ):
            for idx, chunk in enumerate(retrieved_chunks, start=1):
                st.markdown(
                    f"**Excerpt {idx}** — `{chunk['source']}` (Page {chunk['page']}) "
                    f"· L2 Distance: `{chunk['score']:.4f}`"
                )
                st.text(chunk["content"])
                if idx < len(retrieved_chunks):
                    st.divider()


def _render_chat_interface() -> None:
    """Render conversational history and question input box."""
    if st.session_state.vector_store is None:
        _render_empty_state()

    if not is_groq_configured():
        st.info(
            "**Groq API key required for answer generation:** Create a `.env` file "
            "in the project root (copied from `.env.example`) and set "
            "`GROQ_API_KEY=your_actual_key`, then restart Streamlit."
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_message_sources(msg)

    prompt_disabled = st.session_state.vector_store is None
    placeholder = (
        "Ask a question about your uploaded PDFs..."
        if not prompt_disabled
        else "Upload and process at least one PDF in the sidebar to start asking questions..."
    )

    user_question = st.chat_input(placeholder, disabled=prompt_disabled)
    if not user_question:
        return

    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant context and generating answer..."):
            try:
                rag_result = answer_question(
                    question=user_question,
                    vector_store=st.session_state.vector_store,
                    k=TOP_K_RESULTS,
                )
            except RAGPipelineError as exc:
                error_msg = f"Unable to generate answer: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_msg,
                        "citations": [],
                        "retrieved_chunks": [],
                        "has_sufficient_context": False,
                    }
                )
                return

        st.markdown(rag_result.answer)
        retrieved_chunks = [
            {
                "source": (doc.metadata or {}).get("source", "Unknown document"),
                "page": (doc.metadata or {}).get("page", "N/A"),
                "content": doc.page_content,
                "score": score,
            }
            for doc, score in zip(rag_result.source_documents, rag_result.scores)
        ]
        assistant_msg = {
            "role": "assistant",
            "content": rag_result.answer,
            "citations": rag_result.citations,
            "retrieved_chunks": retrieved_chunks,
            "has_sufficient_context": rag_result.has_sufficient_context,
        }
        _render_message_sources(assistant_msg)
        st.session_state.messages.append(assistant_msg)


def main() -> None:
    """Run the DocuMind Streamlit application."""
    _inject_custom_styles()
    _init_session_state()
    _render_sidebar()
    _render_header_and_metrics()
    _render_chat_interface()


if __name__ == "__main__":
    main()
