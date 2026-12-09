"""Automated tests for DocuMind PDF processing, embeddings, FAISS, and RAG pipeline."""

from __future__ import annotations

import io
import struct
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)
from reportlab.pdfgen import canvas

from config import INSUFFICIENT_INFO_MESSAGE
from core.vector_store import (
    create_vector_store,
    rebuild_vector_store,
    retrieve_relevant_chunks,
)
from core.embeddings import get_embedding_model
from core.pdf_processor import (
    PDFProcessingError,
    extract_text_from_pdf,
    extract_text_from_pdfs,
    normalize_extracted_text,
)
from core.rag_pipeline import RAGPipelineError, answer_question
from core.text_splitter import split_documents
from utils.helpers import deduplicate_citations, validate_pdf_file


class FakeUploadedFile:
    """Minimal Streamlit UploadedFile stand-in for testing."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory valid PDF with one text block per page."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for page_text in pages:
        text_obj = pdf.beginText(72, 750)
        for line in page_text.splitlines():
            text_obj.textLine(line)
        pdf.drawText(text_obj)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


@pytest.fixture(scope="module")
def embedding_model():
    """Load the cached local Sentence Transformer model once for the test module."""
    return get_embedding_model()


def test_valid_single_pdf_upload_and_extraction() -> None:
    """Scenario 1 & 3: Upload a valid multi-page PDF and extract text with metadata."""
    pdf_bytes = _build_pdf_bytes(
        [
            "DocuMind architecture uses PyPDF for text extraction.",
            "Page two covers FAISS similarity indexing and citations.",
        ]
    )
    uploaded = FakeUploadedFile("architecture.pdf", pdf_bytes)

    validation = validate_pdf_file(uploaded)
    assert validation.is_valid is True

    result = extract_text_from_pdf(uploaded)
    assert result.stats.filename == "architecture.pdf"
    assert result.stats.num_pages == 2
    assert result.stats.extracted_pages == 2
    assert result.stats.total_chars > 40
    assert len(result.documents) == 2
    assert result.documents[0].metadata["source"] == "architecture.pdf"
    assert result.documents[0].metadata["page"] == 1
    assert result.documents[1].metadata["page"] == 2
    assert "PyPDF" in result.documents[0].page_content


def test_multiple_pdfs_upload_and_batch_extraction() -> None:
    """Scenario 2 & 3: Upload multiple PDFs and preserve per-file metadata."""
    pdf_a = FakeUploadedFile(
        "policy.pdf",
        _build_pdf_bytes(["Remote work stipend is 500 USD per year."]),
    )
    pdf_b = FakeUploadedFile(
        "handbook.pdf",
        _build_pdf_bytes(["Annual leave allowance is 20 paid days."]),
    )

    batch = extract_text_from_pdfs([pdf_a, pdf_b])
    assert len(batch.errors) == 0
    assert len(batch.stats_list) == 2
    assert batch.total_pages == 2
    assert {doc.metadata["source"] for doc in batch.documents} == {
        "policy.pdf",
        "handbook.pdf",
    }


def test_invalid_empty_and_corrupted_pdfs() -> None:
    """Scenario 9: Reject non-PDF, empty, corrupted, and no-text PDFs gracefully."""
    non_pdf = FakeUploadedFile("notes.txt", b"hello")
    empty_pdf = FakeUploadedFile("empty.pdf", b"")
    corrupt_pdf = FakeUploadedFile("corrupt.pdf", b"%PDF-1.4\n%%corrupted-garbage-bytes")
    blank_pdf = FakeUploadedFile("blank.pdf", _build_pdf_bytes(["   "]))

    for bad_file in (non_pdf, empty_pdf, corrupt_pdf, blank_pdf):
        with pytest.raises(PDFProcessingError):
            extract_text_from_pdf(bad_file)

    valid_pdf = FakeUploadedFile("valid.pdf", _build_pdf_bytes(["Valid content here."]))
    batch = extract_text_from_pdfs([corrupt_pdf, valid_pdf])
    assert len(batch.stats_list) == 1
    assert len(batch.errors) == 1
    assert batch.errors[0][0] == "corrupt.pdf"


def test_text_chunking_preserves_metadata_and_overlap() -> None:
    """Verify RecursiveCharacterTextSplitter respects size/overlap and metadata."""
    long_text = " ".join(f"Sentence {i} discusses vector search." for i in range(120))
    doc = Document(
        page_content=long_text,
        metadata={"source": "long_doc.pdf", "page": 3, "total_pages": 5},
    )

    chunks = split_documents([doc], chunk_size=1000, chunk_overlap=200)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk.page_content) <= 1000
        assert chunk.metadata["source"] == "long_doc.pdf"
        assert chunk.metadata["page"] == 3


def test_embeddings_and_faiss_retrieval(embedding_model) -> None:
    """Scenario 4 & 5: Generate embeddings, create FAISS index, and retrieve top-k."""
    docs = [
        Document(
            page_content="Solar panels convert sunlight directly into electricity using photovoltaic cells.",
            metadata={"source": "energy.pdf", "page": 1},
        ),
        Document(
            page_content="Python uses indentation to define code blocks instead of curly braces.",
            metadata={"source": "python.pdf", "page": 4},
        ),
        Document(
            page_content="FAISS performs fast similarity search over dense vector embeddings.",
            metadata={"source": "ml.pdf", "page": 2},
        ),
    ]
    chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)

    vector = embedding_model.embed_query("photovoltaic cells")
    assert len(vector) == 384

    index = create_vector_store(chunks, embedding_model)
    results = retrieve_relevant_chunks(index, "How do solar panels generate electricity?", k=2)
    assert len(results) == 2
    top_doc, _score = results[0]
    assert top_doc.metadata["source"] == "energy.pdf"
    assert top_doc.metadata["page"] == 1


def test_rag_pipeline_answer_in_docs_and_citations(embedding_model) -> None:
    """Scenario 6 & 8: Answer grounded in retrieved docs with deduplicated citations."""
    pdf_1 = FakeUploadedFile(
        "manual.pdf",
        _build_pdf_bytes(
            [
                "Project Orion launches on October 15 from Launchpad Beta. "
                "The mission commander is Dr. Elena Vance.",
                "Launchpad Beta is located on the eastern coastal facility. "
                "Orion carries three atmospheric sensors.",
            ]
        ),
    )
    batch = extract_text_from_pdfs([pdf_1])
    chunks = split_documents(batch.documents, chunk_size=150, chunk_overlap=30)
    vector_store = create_vector_store(chunks, embedding_model)

    captured_prompts: list[Any] = []

    def _fake_grounded_llm(prompt_value: Any) -> AIMessage:
        captured_prompts.append(prompt_value)
        text = prompt_value.to_string()
        if "Dr. Elena Vance" in text:
            return AIMessage(
                content="The mission commander for Project Orion is Dr. Elena Vance."
            )
        return AIMessage(content=INSUFFICIENT_INFO_MESSAGE)

    fake_llm = RunnableLambda(_fake_grounded_llm)
    response = answer_question(
        question="Who is the mission commander for Project Orion?",
        vector_store=vector_store,
        k=4,
        llm=fake_llm,
    )

    assert response.has_sufficient_context is True
    assert "Dr. Elena Vance" in response.answer
    assert len(response.source_documents) <= 4
    assert any(c.source == "manual.pdf" and c.page == 1 for c in response.citations)
    # Citations must have no duplicates
    citation_keys = [(c.source, c.page) for c in response.citations]
    assert len(citation_keys) == len(set(citation_keys))
    # Verify retrieved context was actually passed to the LLM prompt
    assert len(captured_prompts) == 1
    assert "Retrieved Document Context:" in captured_prompts[0].to_string()


def test_rag_pipeline_unanswerable_question(embedding_model) -> None:
    """Scenario 7: Return standard fallback when answer is absent from documents."""
    pdf = FakeUploadedFile(
        "finance.pdf",
        _build_pdf_bytes(["Q1 revenue reached 4.2 million dollars due to enterprise sales."]),
    )
    batch = extract_text_from_pdfs([pdf])
    chunks = split_documents(batch.documents)
    vector_store = create_vector_store(chunks, embedding_model)

    fake_llm = RunnableLambda(lambda _pv: AIMessage(content=INSUFFICIENT_INFO_MESSAGE))
    response = answer_question(
        question="What is the capital of Mars?",
        vector_store=vector_store,
        k=4,
        llm=fake_llm,
    )

    assert response.has_sufficient_context is False
    assert response.answer == INSUFFICIENT_INFO_MESSAGE


def test_rebuild_index_and_deduplicate_citations(embedding_model) -> None:
    """Scenario 10: Rebuilding index replaces old documents cleanly."""
    old_doc = FakeUploadedFile("old.pdf", _build_pdf_bytes(["Legacy protocol X99."]))
    new_doc = FakeUploadedFile("new.pdf", _build_pdf_bytes(["Modern protocol Z42."]))

    old_chunks = split_documents(extract_text_from_pdfs([old_doc]).documents)
    index = rebuild_vector_store(old_chunks, embedding_model)
    assert index is not None

    # Replace with new document only
    new_chunks = split_documents(extract_text_from_pdfs([new_doc]).documents)
    rebuilt_index = rebuild_vector_store(new_chunks, embedding_model)
    assert rebuilt_index is not None

    results = retrieve_relevant_chunks(rebuilt_index, "Legacy protocol X99", k=4)
    assert all(doc.metadata["source"] == "new.pdf" for doc, _ in results)

    # Empty rebuild clears index
    assert rebuild_vector_store([], embedding_model) is None

    # Deduplication preserves order
    dups = [
        Document(page_content="a", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="b", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="c", metadata={"source": "b.pdf", "page": 2}),
    ]
    cites = deduplicate_citations(dups)
    assert [(c.source, c.page) for c in cites] == [("a.pdf", 1), ("b.pdf", 2)]


def test_missing_api_key_raises_clear_error(monkeypatch, embedding_model) -> None:
    """Ensure missing GROQ_API_KEY surfaces a clear RAGPipelineError without crashing."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("core.rag_pipeline.get_groq_api_key", lambda: "")

    chunks = [Document(page_content="Sample text.", metadata={"source": "s.pdf", "page": 1})]
    vector_store = create_vector_store(chunks, embedding_model)

    with pytest.raises(RAGPipelineError, match="Groq API key is not configured"):
        answer_question("What is the sample text?", vector_store=vector_store)


def test_streamlit_app_renders_empty_state() -> None:
    """Verify app.py boots cleanly in Streamlit AppTest without runtime exceptions."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception


def _build_minimal_ttf_with_rupee_cmap(rupee_gid: int = 0x0045) -> bytes:
    """Construct a minimal TrueType binary containing a Unicode format-4 cmap for U+20B9."""
    codepoint = 0x20B9
    id_delta = (rupee_gid - codepoint) & 0xFFFF
    # Format 4 subtable with 2 segments: [0x20B9..0x20B9] and sentinel [0xFFFF..0xFFFF]
    seg_count_x2 = 4
    subtable = struct.pack(
        ">7H9H",
        4,  # format
        32,  # length
        0,  # language
        seg_count_x2,
        4,  # searchRange
        1,  # entrySelector
        0,  # rangeShift
        codepoint,
        0xFFFF,  # endCount
        0,  # reservedPad
        codepoint,
        0xFFFF,  # startCount
        id_delta,
        1,  # idDelta (sentinel maps 0xFFFF -> 0)
        0,
        0,  # idRangeOffset
    )
    cmap_header = struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 1, 12)
    cmap_table = cmap_header + subtable

    sfnt_header = struct.pack(">IHHHH", 0x00010000, 1, 16, 0, 0)
    table_offset = 12 + 16
    table_record = struct.pack(">4sIII", b"cmap", 0, table_offset, len(cmap_table))
    return sfnt_header + table_record + cmap_table


def test_rupee_symbol_recovered_from_standard_font_pdf() -> None:
    """Verify ₹25,000 is preserved even when ReportLab standard fonts emit ZapfDingbats ■."""
    pdf_bytes = _build_pdf_bytes(
        [
            "\n".join(
                [
                    "First-place prize: ₹25,000",
                    "■ Eligibility criteria",
                    "■ 2025 Roadmap",
                    "■ 25,000 attendees joined",
                    "Other currencies: €100, £100, ¥100, café",
                ]
            )
        ]
    )
    uploaded = FakeUploadedFile("hackathon.pdf", pdf_bytes)
    result = extract_text_from_pdf(uploaded)
    extracted = result.documents[0].page_content

    assert "First-place prize: ₹25,000" in extracted
    assert "■25,000" not in extracted
    assert "■ Eligibility criteria" in extracted
    assert "■ 2025 Roadmap" in extracted
    assert "■ 25,000 attendees joined" in extracted
    assert "€100, £100, ¥100, café" in extracted


def test_rupee_symbol_preserved_for_glyph_differences_and_ttf_cmap() -> None:
    """Verify font-level /Differences aliases and broken ToUnicode with TTF cmap."""
    # 1. Non-standard /Differences glyph name (/rupeeindian)
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
            NameObject("/Encoding"): DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Encoding"),
                    NameObject("/BaseEncoding"): NameObject("/WinAnsiEncoding"),
                    NameObject("/Differences"): ArrayObject(
                        [NumberObject(128), NameObject("/rupeeindian")]
                    ),
                }
            ),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 72 750 Td (Prize: \x8025,000) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    extracted = extract_text_from_pdf(FakeUploadedFile("diff.pdf", buf.getvalue())).documents[0].page_content
    assert "Prize: ₹25,000" in extracted

    # 2. Broken /ToUnicode mapping (<45> -> <25A0>) recovered via embedded FontFile2 cmap
    writer2 = PdfWriter()
    page2 = writer2.add_blank_page(width=612, height=792)
    ttf_stream = DecodedStreamObject()
    ttf_stream.set_data(_build_minimal_ttf_with_rupee_cmap(0x0045))
    descriptor = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/FontDescriptor"),
            NameObject("/FontName"): NameObject("/MockArial"),
            NameObject("/FontFile2"): writer2._add_object(ttf_stream),
        }
    )
    to_unicode = DecodedStreamObject()
    to_unicode.set_data(
        b"/CIDInit /ProcSet findresource begin\n"
        b"12 dict begin begincmap\n"
        b"1 begincodespacerange <00> <FF> endcodespacerange\n"
        b"8 beginbfchar\n"
        b"<45> <25A0>\n"
        b"<46> <25A0>\n"
        b"<50> <0050>\n"
        b"<72> <0072>\n"
        b"<69> <0069>\n"
        b"<7A> <007A>\n"
        b"<65> <0065>\n"
        b"<3A> <003A>\n"
        b"endbfchar\n"
        b"endcmap\n"
    )
    font2 = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/TrueType"),
            NameObject("/BaseFont"): NameObject("/MockArial"),
            NameObject("/FontDescriptor"): writer2._add_object(descriptor),
            NameObject("/ToUnicode"): writer2._add_object(to_unicode),
        }
    )
    page2[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer2._add_object(font2)})}
    )
    stream2 = DecodedStreamObject()
    stream2.set_data(b"BT /F1 12 Tf 72 750 Td (\x46 Prize:\x4525,000) Tj ET")
    page2[NameObject("/Contents")] = writer2._add_object(stream2)

    buf2 = io.BytesIO()
    writer2.write(buf2)
    extracted2 = extract_text_from_pdf(FakeUploadedFile("ttf_cmap.pdf", buf2.getvalue())).documents[0].page_content
    # Byte 0x45 (U+20B9 in TTF cmap) becomes ₹ while byte 0x46 (not U+20B9) stays ■
    assert "■ Prize:₹25,000" in extracted2


def test_normalize_extracted_text_preserves_legitimate_squares() -> None:
    """Ensure placeholder recovery is currency-specific and never blindly replaces all squares."""
    assert normalize_extracted_text("First-place prize: ■25,000") == "First-place prize: ₹25,000"
    assert normalize_extracted_text("Total grant: ■1,00,000") == "Total grant: ₹1,00,000"
    assert normalize_extracted_text("Fee: □500/- and \ufffd199.50") == "Fee: ₹500/- and ₹199.50"
    assert normalize_extracted_text("First-place prize: ■25000") == "First-place prize: ₹25000"
    assert normalize_extracted_text("First-place prize: ■ 25,000") == "First-place prize: ₹ 25,000"

    unchanged_samples = [
        "■ Eligibility criteria",
        "■ 2025 Annual Report",
        "■ 25,000 prize pool",
        "Bullet ■ 25 items",
        "■1. Prize distribution",
        "■2025 Roadmap",
        "Version ■1.2.3",
        "Redacted: ■■■25,000",
        "Checkbox ■ Yes □ No",
        "■100m and ■25%",
        "€25,000 £25,000 ¥25,000 $25,000",
    ]
    for sample in unchanged_samples:
        assert normalize_extracted_text(sample) == sample


def test_rupee_symbol_end_to_end_rag_and_streamlit_display(embedding_model) -> None:
    """Verify ₹25,000 flows from PDF extraction through FAISS, LLM prompt, answer, and UI."""
    pdf_file = FakeUploadedFile(
        "prizes.pdf",
        _build_pdf_bytes(
            [
                "Annual Coding Challenge\n"
                "The first-place prize is ₹25,000.\n"
                "■ Eligibility: Open to all university students."
            ]
        ),
    )
    batch = extract_text_from_pdfs([pdf_file])
    assert len(batch.errors) == 0
    assert "₹25,000" in batch.documents[0].page_content
    assert "■ Eligibility" in batch.documents[0].page_content

    chunks = split_documents(batch.documents)
    vector_store = create_vector_store(chunks, embedding_model)
    retrieved = retrieve_relevant_chunks(vector_store, "What is the first-place prize?", k=2)
    assert any("₹25,000" in doc.page_content for doc, _ in retrieved)
    assert all("■25,000" not in doc.page_content for doc, _ in retrieved)

    captured_prompts: list[Any] = []

    def _fake_llm(prompt_value: Any) -> AIMessage:
        captured_prompts.append(prompt_value)
        prompt_text = prompt_value.to_string()
        if "₹25,000" in prompt_text:
            return AIMessage(content="The first-place prize is ₹25,000.")
        return AIMessage(content=INSUFFICIENT_INFO_MESSAGE)

    response = answer_question(
        question="What is the first-place prize?",
        vector_store=vector_store,
        k=2,
        llm=RunnableLambda(_fake_llm),
    )

    assert len(captured_prompts) == 1
    llm_prompt = captured_prompts[0].to_string()
    assert "₹25,000" in llm_prompt
    assert "■25,000" not in llm_prompt
    assert response.has_sufficient_context is True
    assert response.answer == "The first-place prize is ₹25,000."
    assert any("₹25,000" in doc.page_content for doc in response.source_documents)

    # Verify Streamlit UI renders ₹25,000 in both the answer and retrieved source excerpts
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.session_state["vector_store"] = vector_store
    at.session_state["messages"] = [
        {"role": "user", "content": "What is the first-place prize?"},
        {
            "role": "assistant",
            "content": response.answer,
            "citations": response.citations,
            "retrieved_chunks": [
                {
                    "source": (doc.metadata or {}).get("source", "Unknown document"),
                    "page": (doc.metadata or {}).get("page", "N/A"),
                    "content": doc.page_content,
                    "score": score,
                }
                for doc, score in zip(response.source_documents, response.scores)
            ],
            "has_sufficient_context": response.has_sufficient_context,
        },
    ]
    at.run()
    assert not at.exception
    assert any("₹25,000" in m.value for m in at.markdown)
    assert any("₹25,000" in t.value for t in at.text)
    assert all("■25,000" not in m.value for m in at.markdown)
    assert all("■25,000" not in t.value for t in at.text)


