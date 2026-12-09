"""HuggingFace Sentence Transformer embedding initialization."""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL_NAME


@lru_cache(maxsize=2)
def get_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
    local_files_only: bool | None = None,
) -> HuggingFaceEmbeddings:
    """Load and cache the HuggingFace embedding model.

    Using an LRU cache ensures the embedding model is initialized once and
    reused for both document indexing and query embedding. Attempts local cache
    first (fast, offline-friendly) before falling back to HuggingFace Hub.

    Args:
        model_name: HuggingFace Sentence Transformer model identifier.
        local_files_only: Force local-only (True), online check (False), or
            auto local-first with online fallback (None).

    Returns:
        Initialized HuggingFaceEmbeddings instance.
    """
    encode_kwargs = {"normalize_embeddings": True}

    if local_files_only is not None:
        model_kwargs = {"device": "cpu", "local_files_only": local_files_only}
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )

    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu", "local_files_only": True},
            encode_kwargs=encode_kwargs,
        )
    except Exception:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu", "local_files_only": False},
            encode_kwargs=encode_kwargs,
        )
