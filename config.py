"""Application configuration and environment management for DocuMind."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent
ENV_PATH: Path = BASE_DIR / ".env"
DATA_DIR: Path = BASE_DIR / "data"

# Load environment variables from .env if present (do not override real env vars)
load_dotenv(dotenv_path=ENV_PATH, override=False)

APP_TITLE: str = "DocuMind"
APP_SUBTITLE: str = "Your AI-powered document intelligence assistant."

# Model & RAG settings
EMBEDDING_MODEL_NAME: str = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)
GROQ_MODEL_NAME: str = os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "4"))
MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))

INSUFFICIENT_INFO_MESSAGE: str = (
    "I couldn't find sufficient information in the uploaded documents "
    "to answer this question."
)

_PLACEHOLDER_KEYS = {"", "your_groq_api_key_here", "gsk_your_key_here", "changeme"}


def get_groq_api_key() -> str:
    """Return the configured Groq API key from the environment, or empty string."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key.lower() in _PLACEHOLDER_KEYS:
        return ""
    return key


def is_groq_configured() -> bool:
    """Return True if a non-placeholder Groq API key is configured."""
    return bool(get_groq_api_key())
