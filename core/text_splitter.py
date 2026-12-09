"""Text chunking utilities using LangChain's RecursiveCharacterTextSplitter."""

from __future__ import annotations

from typing import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split page-level Documents into overlapping chunks while preserving metadata.

    Args:
        documents: Page-level LangChain Document objects.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Character overlap between consecutive chunks.

    Returns:
        List of chunked Document objects with preserved source and page metadata.

    Raises:
        ValueError: If chunk_size or chunk_overlap are invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(list(documents))
    for idx, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata or {})
        metadata.setdefault("source", "Unknown document")
        metadata.setdefault("page", "N/A")
        metadata["chunk_index"] = idx
        chunk.metadata = metadata

    return chunks
