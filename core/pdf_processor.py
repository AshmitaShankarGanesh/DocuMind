"""PDF loading and page-level text extraction using PyPDF."""

from __future__ import annotations

import io
import re
import struct
from dataclasses import dataclass
from typing import Any, Sequence

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    StreamObject,
)

from utils.helpers import (
    get_uploaded_file_bytes,
    get_uploaded_filename,
    validate_pdf_file,
)


_RUPEE_SYMBOL = "\u20b9"
_PLACEHOLDER_CHARS = "\u25a0\u25a1\ufffd"
_RUPEE_GLYPH_ALIASES = frozenset(
    {
        "/indianrupee",
        "/rupeeindian",
        "/indianrupeesign",
        "/rupee_indian",
        "/indian_rupee",
    }
)
_PLACEHOLDER_CMAP_HEX = (b"<25a0>", b"<25a1>", b"<fffd>", b"<0000>")

_MONETARY_KEYWORDS_RE = re.compile(
    r"\b(?:prize|prizes|award|awards|reward|rewards|fee|fees|cost|costs|price|prices|"
    r"amount|budget|stipend|salary|bonus|fine|pay|worth|value|total|grant|grants|"
    r"scholarship|deposit|rent|charge|charges|discount|cash|win|inr|rs|rupee|rupees|"
    r"lakh|lakhs|crore|crores|only)\b|/-\b|/month|/year|/person|/team",
    re.IGNORECASE,
)

_LEADING_MONETARY_LABEL_RE = re.compile(
    r"(?:^|\b)(?:prize|prizes|award|awards|reward|rewards|fee|fees|cost|costs|price|prices|"
    r"amount|budget|stipend|salary|bonus|fine|pay|worth|value|total|grant|grants|"
    r"scholarship|deposit|rent|charge|charges|discount|cash|inr)\s*"
    r"(?:is|of|at|to|from|around|approx\.?|[:=\-\u2013])?\s+$",
    re.IGNORECASE,
)

_FORMATTED_CURRENCY_RE = re.compile(
    rf"(?<![\w{_PLACEHOLDER_CHARS}])"
    rf"[{_PLACEHOLDER_CHARS}]"
    rf"(?=(?:\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d{{1,2}})?|\d+\.\d{{1,2}}|\d+(?:,\d{{2,3}})*(?=/-))"
    rf"(?![\w{_PLACEHOLDER_CHARS}%°]|\.\d))"
)

_CONTEXT_INTEGER_RE = re.compile(
    rf"(?<![\w{_PLACEHOLDER_CHARS}])"
    rf"([{_PLACEHOLDER_CHARS}])"
    rf"(\d+(?:[kKlL]|[cC][rR])?)"
    rf"(?![\w{_PLACEHOLDER_CHARS}%°]|\.\d)"
)

_SPACED_CURRENCY_RE = re.compile(
    rf"(?<![\w{_PLACEHOLDER_CHARS}])"
    rf"([{_PLACEHOLDER_CHARS}])"
    rf"(\s(?:\d{{1,3}}(?:,\d{{2,3}})+|\d+)(?:\.\d{{1,2}})?(?:/-)?)"
    rf"(?![\w{_PLACEHOLDER_CHARS}%°]|\.\d)"
)


def _deref(obj: Any) -> Any:
    """Resolve PyPDF IndirectObject references safely."""
    return obj.get_object() if hasattr(obj, "get_object") else obj


def _find_ttf_glyph_id(ttf_data: bytes, codepoint: int = 0x20B9) -> int | None:
    """Look up a Unicode codepoint's glyph ID in an embedded TrueType cmap table."""
    if len(ttf_data) < 12:
        return None
    try:
        num_tables = struct.unpack_from(">H", ttf_data, 4)[0]
        cmap_offset = None
        for i in range(num_tables):
            off = 12 + i * 16
            if off + 16 > len(ttf_data):
                break
            tag, _, tbl_off, _ = struct.unpack_from(">4sIII", ttf_data, off)
            if tag == b"cmap":
                cmap_offset = tbl_off
                break
        if cmap_offset is None or cmap_offset + 4 > len(ttf_data):
            return None

        num_subtables = struct.unpack_from(">H", ttf_data, cmap_offset + 2)[0]
        for i in range(num_subtables):
            rec_off = cmap_offset + 4 + i * 8
            if rec_off + 8 > len(ttf_data):
                break
            platform_id, encoding_id, sub_rel = struct.unpack_from(">HHI", ttf_data, rec_off)
            if not (platform_id == 0 or (platform_id == 3 and encoding_id in (1, 10))):
                continue
            sub_off = cmap_offset + sub_rel
            if sub_off + 4 > len(ttf_data):
                continue
            fmt = struct.unpack_from(">H", ttf_data, sub_off)[0]
            if fmt == 4 and codepoint <= 0xFFFF and sub_off + 14 <= len(ttf_data):
                seg_count_x2 = struct.unpack_from(">H", ttf_data, sub_off + 6)[0]
                seg_count = seg_count_x2 // 2
                end_codes_off = sub_off + 14
                start_codes_off = end_codes_off + seg_count_x2 + 2
                id_delta_off = start_codes_off + seg_count_x2
                id_range_off_off = id_delta_off + seg_count_x2
                if id_range_off_off + seg_count_x2 > len(ttf_data):
                    continue
                for s in range(seg_count):
                    end_code = struct.unpack_from(">H", ttf_data, end_codes_off + s * 2)[0]
                    start_code = struct.unpack_from(">H", ttf_data, start_codes_off + s * 2)[0]
                    if start_code <= codepoint <= end_code:
                        id_delta = struct.unpack_from(">h", ttf_data, id_delta_off + s * 2)[0]
                        id_range_offset = struct.unpack_from(">H", ttf_data, id_range_off_off + s * 2)[0]
                        if id_range_offset == 0:
                            return (codepoint + id_delta) & 0xFFFF
                        glyph_idx_off = (
                            id_range_off_off + s * 2 + id_range_offset + (codepoint - start_code) * 2
                        )
                        if glyph_idx_off + 2 > len(ttf_data):
                            return None
                        gid = struct.unpack_from(">H", ttf_data, glyph_idx_off)[0]
                        return ((gid + id_delta) & 0xFFFF) if gid != 0 else 0
            elif fmt == 12 and sub_off + 16 <= len(ttf_data):
                num_groups = struct.unpack_from(">I", ttf_data, sub_off + 12)[0]
                for g in range(num_groups):
                    g_off = sub_off + 16 + g * 12
                    if g_off + 12 > len(ttf_data):
                        break
                    start_c, end_c, start_gid = struct.unpack_from(">III", ttf_data, g_off)
                    if start_c <= codepoint <= end_c:
                        return start_gid + (codepoint - start_c)
    except Exception:
        return None
    return None


def _patch_font_rupee_mapping(font_dict: DictionaryObject) -> None:
    """Fix non-standard Rupee glyph names and broken ToUnicode mappings in memory."""
    enc = _deref(font_dict.get("/Encoding"))
    if isinstance(enc, DictionaryObject) and "/Differences" in enc:
        differences = _deref(enc["/Differences"])
        if isinstance(differences, ArrayObject):
            for idx, entry in enumerate(differences):
                resolved = _deref(entry)
                if (
                    isinstance(resolved, str)
                    and resolved != "/indianrupee"
                    and resolved.lower() in _RUPEE_GLYPH_ALIASES
                ):
                    differences[idx] = NameObject("/indianrupee")

    to_unicode = _deref(font_dict.get("/ToUnicode"))
    if not isinstance(to_unicode, StreamObject):
        return

    try:
        cmap_data = to_unicode.get_data()
    except Exception:
        return
    if not isinstance(cmap_data, bytes):
        return

    lower_cmap = cmap_data.lower()
    if not any(token in lower_cmap for token in _PLACEHOLDER_CMAP_HEX):
        return

    target_font = font_dict
    if "/DescendantFonts" in font_dict:
        descendants = _deref(font_dict["/DescendantFonts"])
        if isinstance(descendants, ArrayObject) and descendants:
            first_desc = _deref(descendants[0])
            if isinstance(first_desc, DictionaryObject):
                cid_to_gid = _deref(first_desc.get("/CIDToGIDMap"))
                if cid_to_gid is not None and cid_to_gid != "/Identity":
                    return
                target_font = first_desc

    descriptor = _deref(target_font.get("/FontDescriptor"))
    if not isinstance(descriptor, DictionaryObject):
        return

    font_file2 = _deref(descriptor.get("/FontFile2"))
    if not isinstance(font_file2, StreamObject):
        return

    try:
        ttf_data = font_file2.get_data()
    except Exception:
        return

    rupee_gid = _find_ttf_glyph_id(ttf_data, 0x20B9)
    if not rupee_gid:
        return

    gid_hex_patterns = [f"{rupee_gid:04X}".encode("ascii")]
    if rupee_gid <= 0xFF:
        gid_hex_patterns.append(f"{rupee_gid:02X}".encode("ascii"))

    def _patch_bfchar_block(block_match: re.Match[bytes]) -> bytes:
        block = block_match.group(0)
        for gid_hex in gid_hex_patterns:
            entry_pattern = re.compile(
                rb"<" + gid_hex + rb">\s*<(?:25A0|25A1|FFFD|0000)>",
                re.IGNORECASE,
            )
            block = entry_pattern.sub(b"<" + gid_hex + b"> <20B9>", block)
        return block

    patched = re.sub(
        rb"beginbfchar\b.*?\bendbfchar",
        _patch_bfchar_block,
        cmap_data,
        flags=re.DOTALL,
    )

    if patched != cmap_data:
        new_stream = DecodedStreamObject()
        new_stream.set_data(patched)
        font_dict[NameObject("/ToUnicode")] = new_stream


def _normalize_page_rupee_encodings(page: Any) -> None:
    """Walk page and Form XObject font resources to normalize Rupee glyph mappings."""
    visited: set[int] = set()

    def _walk_resources(resources_obj: Any) -> None:
        resources = _deref(resources_obj)
        if not isinstance(resources, DictionaryObject):
            return
        res_id = id(resources)
        if res_id in visited:
            return
        visited.add(res_id)

        fonts = _deref(resources.get("/Font"))
        if isinstance(fonts, DictionaryObject):
            for font_ref in fonts.values():
                font_dict = _deref(font_ref)
                if isinstance(font_dict, DictionaryObject):
                    font_id = id(font_dict)
                    if font_id not in visited:
                        visited.add(font_id)
                        _patch_font_rupee_mapping(font_dict)

        xobjects = _deref(resources.get("/XObject"))
        if isinstance(xobjects, DictionaryObject):
            for xobj_ref in xobjects.values():
                xobj = _deref(xobj_ref)
                if isinstance(xobj, DictionaryObject) and xobj.get("/Subtype") == "/Form":
                    if "/Resources" in xobj:
                        _walk_resources(xobj["/Resources"])

    try:
        if "/Resources" in page:
            _walk_resources(page["/Resources"])
    except Exception:
        # Never abort text extraction if a PDF has malformed resource dictionaries.
        return


def normalize_extracted_text(text: str) -> str:
    """Recover the Indian Rupee symbol when PDF font fallbacks emit square/replacement glyphs.

    PDFs built with standard 8-bit encodings (such as WinAnsiEncoding) or broken
    ToUnicode CMaps often substitute '■' (U+25A0), '□' (U+25A1), or '' (U+FFFD)
    for '₹' (U+20B9). This helper only recovers placeholders in unambiguous monetary
    patterns so legitimate square bullets, checkboxes, and other Unicode remain intact.
    """
    if not text or not any(ch in text for ch in _PLACEHOLDER_CHARS):
        return text

    recovered = _FORMATTED_CURRENCY_RE.sub(_RUPEE_SYMBOL, text)

    def _replace_context_integer(match: re.Match[str]) -> str:
        start, end = match.span()
        num_str = match.group(2)
        line_start = recovered.rfind("\n", 0, start) + 1
        prefix_on_line = recovered[line_start:start]
        after_chars = recovered[end : end + 2]
        if (
            not prefix_on_line.strip()
            and len(num_str) <= 2
            and (after_chars.startswith(". ") or after_chars.startswith(")"))
        ):
            return match.group(0)
        window_before = recovered[max(0, start - 80) : start]
        window_after = recovered[end : min(len(recovered), end + 30)]
        if _MONETARY_KEYWORDS_RE.search(window_before) or _MONETARY_KEYWORDS_RE.search(
            window_after
        ):
            return _RUPEE_SYMBOL + num_str
        return match.group(0)

    recovered = _CONTEXT_INTEGER_RE.sub(_replace_context_integer, recovered)

    def _replace_spaced_currency(match: re.Match[str]) -> str:
        start, _ = match.span()
        rest = match.group(2)
        line_start = recovered.rfind("\n", 0, start) + 1
        prefix_on_line = recovered[line_start:start]
        if rest.endswith("/-"):
            return _RUPEE_SYMBOL + rest
        if prefix_on_line.strip() and _LEADING_MONETARY_LABEL_RE.search(prefix_on_line):
            return _RUPEE_SYMBOL + rest
        return match.group(0)

    return _SPACED_CURRENCY_RE.sub(_replace_spaced_currency, recovered)


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be validated, opened, or extracted."""


@dataclass(frozen=True)
class PDFDocumentStats:
    """Summary metrics for a processed PDF file."""

    filename: str
    num_pages: int
    extracted_pages: int
    total_chars: int
    size_bytes: int


@dataclass
class ProcessedPDFResult:
    """Extraction output for a single PDF file."""

    documents: list[Document]
    stats: PDFDocumentStats


@dataclass
class BatchPDFResult:
    """Aggregated extraction output for one or more uploaded PDFs."""

    documents: list[Document]
    stats_list: list[PDFDocumentStats]
    errors: list[tuple[str, str]]

    @property
    def total_pages(self) -> int:
        return sum(stat.num_pages for stat in self.stats_list)

    @property
    def total_chars(self) -> int:
        return sum(stat.total_chars for stat in self.stats_list)


def extract_text_from_pdf(uploaded_file: Any) -> ProcessedPDFResult:
    """Validate and extract page-level text and metadata from a single PDF.

    Args:
        uploaded_file: A Streamlit UploadedFile, file-like object, or file path.

    Returns:
        ProcessedPDFResult containing per-page LangChain Documents and stats.

    Raises:
        PDFProcessingError: If the file is invalid, corrupted, encrypted, or has no text.
    """
    validation = validate_pdf_file(uploaded_file)
    filename = validation.filename
    if not validation.is_valid:
        raise PDFProcessingError(validation.error_message or f"Invalid PDF '{filename}'.")

    file_bytes = get_uploaded_file_bytes(uploaded_file)

    try:
        reader = PdfReader(io.BytesIO(file_bytes), strict=False)
    except (PdfReadError, Exception) as exc:
        raise PDFProcessingError(
            f"Could not parse '{filename}'. The file may be corrupted: {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
        except Exception as exc:
            raise PDFProcessingError(
                f"'{filename}' is encrypted and could not be decrypted: {exc}"
            ) from exc
        if decrypt_status == 0:
            raise PDFProcessingError(
                f"'{filename}' is password-protected and cannot be read."
            )

    try:
        num_pages = len(reader.pages)
    except Exception as exc:
        raise PDFProcessingError(
            f"Could not read page structure of '{filename}': {exc}"
        ) from exc

    if num_pages == 0:
        raise PDFProcessingError(f"'{filename}' contains zero pages.")

    documents: list[Document] = []
    total_chars = 0

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            _normalize_page_rupee_encodings(page)
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise PDFProcessingError(
                f"Error extracting text from page {page_num} of '{filename}': {exc}"
            ) from exc

        cleaned_text = normalize_extracted_text(raw_text).strip()
        if cleaned_text:
            total_chars += len(cleaned_text)
            documents.append(
                Document(
                    page_content=cleaned_text,
                    metadata={
                        "source": filename,
                        "page": page_num,
                        "total_pages": num_pages,
                    },
                )
            )

    if not documents:
        raise PDFProcessingError(
            f"No extractable text found in '{filename}'. "
            "It may be blank or consist solely of scanned images."
        )

    stats = PDFDocumentStats(
        filename=filename,
        num_pages=num_pages,
        extracted_pages=len(documents),
        total_chars=total_chars,
        size_bytes=validation.size_bytes,
    )
    return ProcessedPDFResult(documents=documents, stats=stats)


def extract_text_from_pdfs(uploaded_files: Sequence[Any]) -> BatchPDFResult:
    """Extract text from multiple PDF files, isolating per-file errors.

    Args:
        uploaded_files: Sequence of uploaded files or paths.

    Returns:
        BatchPDFResult with combined documents, per-file stats, and per-file errors.
    """
    all_documents: list[Document] = []
    stats_list: list[PDFDocumentStats] = []
    errors: list[tuple[str, str]] = []

    for uploaded_file in uploaded_files:
        filename = get_uploaded_filename(uploaded_file)
        try:
            result = extract_text_from_pdf(uploaded_file)
            all_documents.extend(result.documents)
            stats_list.append(result.stats)
        except PDFProcessingError as exc:
            errors.append((filename, str(exc)))
        except Exception as exc:
            errors.append((filename, f"Unexpected error processing '{filename}': {exc}"))

    return BatchPDFResult(
        documents=all_documents,
        stats_list=stats_list,
        errors=errors,
    )
