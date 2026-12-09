"""RAG orchestration pipeline connecting FAISS retrieval with Groq LLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from config import (
    GROQ_MODEL_NAME,
    INSUFFICIENT_INFO_MESSAGE,
    LLM_TEMPERATURE,
    TOP_K_RESULTS,
    get_groq_api_key,
)
from core.vector_store import retrieve_relevant_chunks
from utils.helpers import SourceCitation, deduplicate_citations


class RAGPipelineError(Exception):
    """Raised when the RAG pipeline cannot be configured or executed."""


@dataclass
class RAGResponse:
    """Structured output returned by the RAG pipeline."""

    answer: str
    source_documents: list[Document]
    citations: list[SourceCitation]
    scores: list[float]
    has_sufficient_context: bool


_RAG_SYSTEM_PROMPT = f"""You are DocuMind, a precise AI document intelligence assistant.
Answer the user's question strictly using ONLY the retrieved document excerpts provided below.

Rules:
1. Rely exclusively on the provided context. Do not use external knowledge, assumptions, or prior messages.
2. Do not fabricate facts, numbers, quotes, or citations.
3. If the provided context does not contain enough information to answer the question, respond with EXACTLY:
"{INSUFFICIENT_INFO_MESSAGE}"
4. Keep your answer clear, accurate, and directly grounded in the document text."""

_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _RAG_SYSTEM_PROMPT),
        (
            "human",
            "Retrieved Document Context:\n{context}\n\nUser Question:\n{question}",
        ),
    ]
)


def format_context(documents: Sequence[Document]) -> str:
    """Format retrieved Document chunks with source and page headers for the LLM."""
    formatted_blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        metadata = doc.metadata or {}
        source = metadata.get("source", "Unknown document")
        page = metadata.get("page", "N/A")
        formatted_blocks.append(
            f"[Excerpt {idx} | Source: {source} | Page: {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_blocks)


def create_llm(
    api_key: str | None = None,
    model_name: str = GROQ_MODEL_NAME,
    temperature: float = LLM_TEMPERATURE,
) -> ChatGroq:
    """Initialize the Groq chat model using the configured API key.

    Raises:
        RAGPipelineError: If no valid Groq API key is configured.
    """
    resolved_key = (api_key or get_groq_api_key()).strip()
    if not resolved_key:
        raise RAGPipelineError(
            "Groq API key is not configured. Add GROQ_API_KEY to your .env file "
            "(see .env.example) and restart the application."
        )

    return ChatGroq(
        api_key=resolved_key,
        model=model_name,
        temperature=temperature,
    )


def answer_question(
    question: str,
    vector_store: FAISS | None,
    k: int = TOP_K_RESULTS,
    llm: Any | None = None,
    model_name: str = GROQ_MODEL_NAME,
) -> RAGResponse:
    """Run retrieval-augmented generation for a single user question.

    Only the retrieved document chunks from FAISS and the current question are
    passed to the LLM—chat history is never injected as document context.
    """
    cleaned_question = question.strip()
    if not cleaned_question:
        raise RAGPipelineError("Please enter a non-empty question.")
    if vector_store is None:
        raise RAGPipelineError(
            "No documents are indexed yet. Upload and process at least one PDF first."
        )

    results = retrieve_relevant_chunks(vector_store, cleaned_question, k=k)
    if not results:
        return RAGResponse(
            answer=INSUFFICIENT_INFO_MESSAGE,
            source_documents=[],
            citations=[],
            scores=[],
            has_sufficient_context=False,
        )

    retrieved_docs = [doc for doc, _ in results]
    scores = [float(score) for _, score in results]
    citations = deduplicate_citations(retrieved_docs)
    context_str = format_context(retrieved_docs)

    chat_model = llm if llm is not None else create_llm(model_name=model_name)
    chain = _RAG_PROMPT | chat_model

    try:
        response = chain.invoke({"context": context_str, "question": cleaned_question})
    except Exception as exc:
        raise RAGPipelineError(
            f"Error communicating with the Groq LLM: {exc}"
        ) from exc

    raw_content = getattr(response, "content", response)
    answer_text = str(raw_content).strip() if raw_content is not None else ""
    if not answer_text:
        answer_text = INSUFFICIENT_INFO_MESSAGE

    insufficient = INSUFFICIENT_INFO_MESSAGE.lower() in answer_text.lower()
    if insufficient:
        answer_text = INSUFFICIENT_INFO_MESSAGE

    return RAGResponse(
        answer=answer_text,
        source_documents=retrieved_docs,
        citations=citations,
        scores=scores,
        has_sufficient_context=not insufficient,
    )
