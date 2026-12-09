"""Validation and formatting utilities for DocuMind."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from langchain_core.documents import Document

from config import MAX_FILE_SIZE_MB


@dataclass(frozen=True)
class FileValidationResult:
    """Result of validating an uploaded PDF file."""

    is_valid: bool
    filename: str
    size_bytes: int
    error_message: str | None = None


@dataclass(frozen=True)
class SourceCitation:
    """A unique document citation with source filename and page number."""

    source: str
    page: int | str


def get_uploaded_file_bytes(uploaded_file: Any) -> bytes:
    """Safely read raw bytes from a Streamlit UploadedFile, file-like object, or Path."""
    if isinstance(uploaded_file, (str, Path)):
        return Path(uploaded_file).read_bytes()

    if hasattr(uploaded_file, "getvalue"):
        data = uploaded_file.getvalue()
        if isinstance(data, bytes):
            return data

    if hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        data = uploaded_file.read()
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        if isinstance(data, bytes):
            return data

    raise ValueError("Unsupported file object: unable to read bytes.")


def get_uploaded_filename(uploaded_file: Any) -> str:
    """Extract a clean filename from an UploadedFile, file-like object, or Path."""
    if isinstance(uploaded_file, (str, Path)):
        return Path(uploaded_file).name
    name = getattr(uploaded_file, "name", None)
    if name:
        return Path(str(name)).name
    return "unknown.pdf"


def validate_pdf_file(
    uploaded_file: Any,
    max_size_mb: int = MAX_FILE_SIZE_MB,
) -> FileValidationResult:
    """Validate that an uploaded file is a non-empty, header-valid PDF within size limits."""
    filename = get_uploaded_filename(uploaded_file)

    if not filename.lower().endswith(".pdf"):
        return FileValidationResult(
            is_valid=False,
            filename=filename,
            size_bytes=0,
            error_message=f"'{filename}' is not a PDF file (.pdf extension required).",
        )

    try:
        file_bytes = get_uploaded_file_bytes(uploaded_file)
    except Exception as exc:
        return FileValidationResult(
            is_valid=False,
            filename=filename,
            size_bytes=0,
            error_message=f"Could not read '{filename}': {exc}",
        )

    size_bytes = len(file_bytes)
    if size_bytes == 0:
        return FileValidationResult(
            is_valid=False,
            filename=filename,
            size_bytes=0,
            error_message=f"'{filename}' is empty (0 bytes).",
        )

    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        return FileValidationResult(
            is_valid=False,
            filename=filename,
            size_bytes=size_bytes,
            error_message=(
                f"'{filename}' exceeds the maximum allowed size of {max_size_mb} MB."
            ),
        )

    # Check standard PDF magic header anywhere in the first 1024 bytes (per PDF spec)
    if b"%PDF-" not in file_bytes[:1024]:
        return FileValidationResult(
            is_valid=False,
            filename=filename,
            size_bytes=size_bytes,
            error_message=f"'{filename}' does not have a valid PDF file header.",
        )

    return FileValidationResult(
        is_valid=True,
        filename=filename,
        size_bytes=size_bytes,
        error_message=None,
    )


def deduplicate_citations(documents: Sequence[Document]) -> list[SourceCitation]:
    """Return unique (source, page) citations preserving retrieval order."""
    seen: set[tuple[str, int | str]] = set()
    citations: list[SourceCitation] = []

    for doc in documents:
        metadata = doc.metadata or {}
        source = str(metadata.get("source", "Unknown document"))
        page = metadata.get("page", "N/A")
        key = (source, page)
        if key not in seen:
            seen.add(key)
            citations.append(SourceCitation(source=source, page=page))

    return citations


def format_citations_markdown(citations: Iterable[SourceCitation]) -> str:
    """Format unique citations into a clean, readable markdown string."""
    parts = [f"`{c.source}` (Page {c.page})" for c in citations]
    return " · ".join(parts)


def format_file_size(size_bytes: int) -> str:
    """Convert byte count to a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"
