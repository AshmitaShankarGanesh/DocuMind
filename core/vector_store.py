"""FAISS vector store creation, rebuilding, and similarity retrieval."""

from __future__ import annotations

from typing import Sequence

import faiss  # noqa: F401 - Eagerly load FAISS DLLs before PyTorch/OpenMP thread pools
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import TOP_K_RESULTS


def create_vector_store(
    chunks: Sequence[Document],
    embeddings: Embeddings,
) -> FAISS:
    """Build a new FAISS index from chunked Documents.

    Args:
        chunks: Chunked Document objects with metadata.
        embeddings: Embedding model shared across indexing and retrieval.

    Returns:
        Populated FAISS vector store instance.

    Raises:
        ValueError: If chunks is empty.
    """
    if not chunks:
        raise ValueError("Cannot create FAISS index from an empty chunk list.")
    return FAISS.from_documents(list(chunks), embeddings)


def rebuild_vector_store(
    chunks: Sequence[Document],
    embeddings: Embeddings,
) -> FAISS | None:
    """Rebuild the FAISS index from scratch for the current set of chunks.

    Returns None when no chunks are provided (e.g., when all documents are cleared).
    """
    if not chunks:
        return None
    return create_vector_store(chunks, embeddings)


def add_documents_to_vector_store(
    vector_store: FAISS | None,
    chunks: Sequence[Document],
    embeddings: Embeddings,
) -> FAISS | None:
    """Append new chunks to an existing FAISS index, or create one if None."""
    if not chunks:
        return vector_store
    if vector_store is None:
        return create_vector_store(chunks, embeddings)
    vector_store.add_documents(list(chunks))
    return vector_store


def retrieve_relevant_chunks(
    vector_store: FAISS,
    query: str,
    k: int = TOP_K_RESULTS,
) -> list[tuple[Document, float]]:
    """Retrieve the top-k most similar chunks and their distance scores from FAISS.

    Args:
        vector_store: Indexed FAISS vector store.
        query: User's natural-language question.
        k: Maximum number of chunks to retrieve.

    Returns:
        List of (Document, score) tuples ordered by relevance.

    Raises:
        ValueError: If query is empty or k <= 0.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Query must not be empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    return vector_store.similarity_search_with_score(cleaned_query, k=k)
