"""Unit and smoke tests for document parsing, chunking, crawling, and RAG."""

from __future__ import annotations

import io
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import docx
import fitz  # PyMuPDF
import pytest
import requests

from config import Settings
from crawler import WebCrawler, classify_url, is_same_domain, normalize_url
from document_parser import (
    DocumentRecord,
    parse_docx_bytes,
    parse_html,
    parse_pdf_bytes,
    parse_txt_bytes,
)
from rag_engine import NOT_FOUND_RESPONSE, RAGEngine, _extract_citations, build_grounded_prompt
from vector_store import RetrievedChunk, VectorStore, chunk_text, make_chunk_id


class _DeterministicFakeEmbedder:
    """Lightweight bag-of-characters / keyword embedder for fast offline tests."""

    _KEYWORDS = (
        "attendance",
        "minimum",
        "percent",
        "exam",
        "syllabus",
        "library",
        "scholarship",
        "hostel",
        "python",
        "policy",
        "university",
        "fee",
    )

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [float(lowered.count(kw)) for kw in self._KEYWORDS]
            # Add small fallback signal so non-keyword texts remain non-zero
            vec.append(0.05)
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            if normalize_embeddings:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def _build_sample_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory multi-page PDF using PyMuPDF."""
    pdf = fitz.open()
    for page_text in pages:
        page = pdf.new_page()
        if page_text:
            page.insert_text((72, 72), page_text)
    data = pdf.tobytes()
    pdf.close()
    return data


def _build_sample_docx_bytes(paragraphs: list[str], table_rows: list[list[str]]) -> bytes:
    """Create an in-memory DOCX document with paragraphs and a table."""
    doc = docx.Document()
    for para in paragraphs:
        doc.add_paragraph(para)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_val in enumerate(row):
                table.cell(r_idx, c_idx).text = cell_val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Document Parser Tests
# ---------------------------------------------------------------------------


def test_parse_html_strips_boilerplate_and_extracts_title() -> None:
    html = """
    <html>
      <head>
        <title>Academic Rules - Example University</title>
        <style>.nav { color: red; }</style>
        <script>console.log('ignored');</script>
      </head>
      <body>
        <header>Site Header Banner</header>
        <nav><a href="/home">Home</a></nav>
        <aside>Sidebar Ads</aside>
        <main>
          <h1>Attendance Policy</h1>
          <p>Students must maintain at least 75 percent attendance in each course.</p>
        </main>
        <footer>Copyright 2026</footer>
        <noscript>Enable JS</noscript>
      </body>
    </html>
    """
    records = parse_html("https://example.edu/rules", html)
    assert len(records) == 1
    rec = records[0]
    assert rec.title == "Academic Rules - Example University"
    assert rec.doc_type == "html"
    assert rec.page_number is None
    assert "75 percent attendance" in rec.text
    assert "Site Header Banner" not in rec.text
    assert "Sidebar Ads" not in rec.text
    assert "Copyright 2026" not in rec.text
    assert "console.log" not in rec.text


def test_parse_pdf_bytes_preserves_page_numbers_and_skips_blank_pages() -> None:
    pdf_bytes = _build_sample_pdf_bytes(
        [
            "Page one introduces academic regulations.",
            "",  # Blank/scanned page should be skipped
            "Page three states minimum attendance is 75 percent.",
        ]
    )
    records = parse_pdf_bytes("https://example.edu/docs/handbook.pdf", pdf_bytes)
    assert len(records) == 2
    assert records[0].doc_type == "pdf"
    assert records[0].page_number == 1
    assert "Page one" in records[0].text
    assert records[1].page_number == 3
    assert "75 percent" in records[1].text


def test_parse_docx_bytes_extracts_paragraphs_and_tables() -> None:
    docx_bytes = _build_sample_docx_bytes(
        paragraphs=["Examination Guidelines for B.Tech CSE"],
        table_rows=[["Grade", "Marks"], ["A+", "90-100"]],
    )
    records = parse_docx_bytes("https://example.edu/exam_rules.docx", docx_bytes)
    assert len(records) == 1
    assert records[0].doc_type == "docx"
    assert records[0].page_number is None
    assert "Examination Guidelines" in records[0].text
    assert "A+ | 90-100" in records[0].text


def test_parse_txt_bytes_handles_utf8_and_fallback() -> None:
    raw = "Library hours: 8 AM to 8 PM.\nSpecial note: café.".encode("latin-1")
    records = parse_txt_bytes("https://example.edu/notes.txt", raw)
    assert len(records) == 1
    assert records[0].doc_type == "txt"
    assert "Library hours" in records[0].text


# ---------------------------------------------------------------------------
# Vector Store & Chunker Tests
# ---------------------------------------------------------------------------


def test_chunk_text_respects_size_and_overlap() -> None:
    sentences = [f"Sentence number {i} explains a university attendance rule." for i in range(40)]
    long_text = " ".join(sentences)
    chunks = chunk_text(long_text, chunk_size=300, chunk_overlap=60)

    assert len(chunks) > 2
    assert all(len(c) <= 320 for c in chunks)
    # Check adjacent chunks share overlapping tail/head content
    overlap_tail = chunks[0][-30:].strip()
    assert any(word in chunks[1] for word in overlap_tail.split())


def test_deterministic_chunk_ids_and_chromadb_search(tmp_path: Path) -> None:
    id_a = make_chunk_id("https://example.edu/doc.pdf", 4, 0)
    id_b = make_chunk_id("https://example.edu/doc.pdf", 4, 0)
    id_c = make_chunk_id("https://example.edu/doc.pdf", 5, 0)
    assert id_a == id_b
    assert id_a != id_c

    store = VectorStore(
        persist_dir=str(tmp_path),
        collection_name="test_collection",
        chunk_size=400,
        chunk_overlap=50,
        embedding_model=_DeterministicFakeEmbedder(),
    )
    docs = [
        DocumentRecord(
            text="Minimum attendance required to sit in semester exams is 75 percent.",
            source_url="https://example.edu/handbook.pdf",
            title="Academic Handbook",
            doc_type="pdf",
            page_number=4,
        ),
        DocumentRecord(
            text="The central library provides quiet study rooms and IEEE digital access.",
            source_url="https://example.edu/library",
            title="Central Library",
            doc_type="html",
            page_number=None,
        ),
    ]

    first_summary = store.index_documents(docs)
    assert first_summary["chunks_indexed"] == 2

    # Re-indexing identical documents must not duplicate chunks
    store.index_documents(docs)
    stats = store.get_index_stats()
    assert stats["total_chunks"] == 2
    assert stats["html_pages"] == 1
    assert stats["docs_count"] == 1

    results = store.search("What is the minimum attendance?", top_k=2)
    assert len(results) == 2
    assert results[0].source_url == "https://example.edu/handbook.pdf"
    assert results[0].page_number == 4
    assert 0.0 <= results[0].score <= 1.0

    store.clear_index()
    assert store.get_index_stats()["total_chunks"] == 0


def test_index_documents_deduplicates_identical_records_without_duplicate_id_error(
    tmp_path: Path,
) -> None:
    store = VectorStore(
        persist_dir=str(tmp_path),
        collection_name="dedup_test_collection",
        chunk_size=400,
        chunk_overlap=50,
        embedding_model=_DeterministicFakeEmbedder(),
    )
    duplicate_records = [
        DocumentRecord(
            text="Students must maintain 75 percent attendance in every lab and theory course.",
            source_url="https://example.edu/rules",
            title="Academic Rules",
            doc_type="html",
            page_number=None,
        ),
        DocumentRecord(
            text="Students must maintain 75 percent attendance in every lab and theory course.",
            source_url="https://example.edu/rules",
            title="Academic Rules",
            doc_type="html",
            page_number=None,
        ),
    ]

    summary = store.index_documents(duplicate_records)
    assert summary["records_processed"] == 2
    assert summary["chunks_indexed"] == 1
    assert store.get_index_stats()["total_chunks"] == 1


# ---------------------------------------------------------------------------
# Crawler Tests
# ---------------------------------------------------------------------------


def test_crawler_url_helpers_and_domain_restriction() -> None:
    assert normalize_url("https://Example.EDU/about/#section") == "https://example.edu/about"
    assert is_same_domain("https://example.edu/docs/a.pdf", "example.edu") is True
    assert is_same_domain("https://other.com/a.pdf", "example.edu") is False
    assert classify_url("mailto:info@example.edu") == "skip"
    assert classify_url("https://example.edu/logo.png") == "skip"
    assert classify_url("https://example.edu/syllabus.PDF") == "pdf"
    assert classify_url("https://example.edu/form.docx") == "docx"
    assert classify_url("https://example.edu/readme.txt") == "txt"
    assert classify_url("https://example.edu/admissions") == "html"


def test_bfs_crawler_collects_internal_pages_and_docs() -> None:
    pages_map = {
        "https://example.edu/": (
            200,
            "text/html",
            """
            <html><body>
              <a href="/academics#top">Academics</a>
              <a href="/files/rules.pdf">Rules PDF</a>
              <a href="https://external.org/out">External</a>
              <a href="mailto:dean@example.edu">Email</a>
              <a href="/banner.jpg">Banner</a>
            </body></html>
            """,
        ),
        "https://example.edu/academics": (
            200,
            "text/html",
            """
            <html><body>
              <p>Welcome to Academics</p>
              <a href="/files/calendar.docx">Calendar</a>
            </body></html>
            """,
        ),
    }

    mock_session = MagicMock(spec=requests.Session)
    mock_session.headers = {}

    def fake_get(url: str, timeout: int = 10, allow_redirects: bool = True) -> MagicMock:
        resp = MagicMock()
        if url not in pages_map:
            resp.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
            return resp
        status, ctype, text = pages_map[url]
        resp.status_code = status
        resp.url = url
        resp.headers = {"Content-Type": ctype}
        resp.text = text
        resp.raise_for_status.return_value = None
        return resp

    mock_session.get.side_effect = fake_get

    crawler = WebCrawler(max_pages=10, max_docs=10, max_depth=2, delay=0.0, session=mock_session)
    result = crawler.crawl("https://example.edu/")

    assert result.stats.pages_crawled == 2
    assert result.stats.docs_found == 2
    doc_urls = {d.url: d.doc_type for d in result.document_links}
    assert doc_urls["https://example.edu/files/rules.pdf"] == "pdf"
    assert doc_urls["https://example.edu/files/calendar.docx"] == "docx"


def test_bfs_crawler_deduplicates_redirected_urls() -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.headers = {}

    def fake_get(url: str, timeout: int = 10, allow_redirects: bool = True) -> MagicMock:
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {"Content-Type": "text/html"}
        resp.raise_for_status.return_value = None

        if url == "http://example.edu/":
            resp.url = "https://example.edu/"
            resp.text = (
                '<html><body>'
                '<a href="/about/">About Trailing Slash</a>'
                '<a href="/old-about">Redirected About</a>'
                '<a href="/about">Canonical About</a>'
                '</body></html>'
            )
        elif url in ("https://example.edu/about", "https://example.edu/old-about"):
            # Both resolve to canonical https://example.edu/about/
            resp.url = "https://example.edu/about/"
            resp.text = "<html><body><p>About University</p></body></html>"
        else:
            resp.raise_for_status.side_effect = requests.HTTPError("404")
        return resp

    mock_session.get.side_effect = fake_get

    crawler = WebCrawler(max_pages=10, max_docs=10, max_depth=2, delay=0.0, session=mock_session)
    result = crawler.crawl("HTTP://Example.EDU/")

    assert result.stats.pages_crawled == 2
    crawled_urls = [p.url for p in result.html_pages]
    assert crawled_urls == ["https://example.edu/", "https://example.edu/about"]


# ---------------------------------------------------------------------------
# RAG Engine Tests
# ---------------------------------------------------------------------------


def test_rag_engine_empty_index_and_grounded_citations(tmp_path: Path) -> None:
    tmpdir = str(tmp_path)
    store = VectorStore(
        persist_dir=tmpdir,
        collection_name="rag_test_collection",
        embedding_model=_DeterministicFakeEmbedder(),
    )
    settings = Settings(
        gemini_api_key="test-key-123",
        gemini_model="gemini-4-hydrogen",
        chroma_persist_dir=tmpdir,
        chroma_collection_name="rag_test_collection",
        embedding_model_name="all-MiniLM-L6-v2",
        chunk_size=800,
        chunk_overlap=150,
        default_max_pages=25,
        default_max_docs=15,
        default_max_depth=2,
        request_timeout=10,
        max_doc_size_bytes=15 * 1024 * 1024,
        default_top_k=5,
    )

    mock_client = MagicMock()
    mock_gen_resp = MagicMock()
    mock_gen_resp.text = "The minimum attendance required is 75 percent [1]."
    mock_client.models.generate_content.return_value = mock_gen_resp

    engine = RAGEngine(vector_store=store, settings=settings, genai_client=mock_client)

    # Empty index returns anti-hallucination guardrail without calling LLM
    empty_res = engine.answer_question("What is the minimum attendance?")
    assert empty_res.answer == NOT_FOUND_RESPONSE
    assert empty_res.retrieved_count == 0
    mock_client.models.generate_content.assert_not_called()

    # Index a PDF record and verify grounded answer + citation metadata
    store.index_documents(
        [
            DocumentRecord(
                text="Minimum attendance required is 75 percent per semester.",
                source_url="https://example.edu/Academic_Regulations.pdf",
                title="Academic Regulations",
                doc_type="pdf",
                page_number=4,
            )
        ]
    )

    grounded_res = engine.answer_question("What is the minimum attendance?", top_k=3)
    assert "75 percent" in grounded_res.answer
    assert grounded_res.model_used == "Gemini (gemini-4-hydrogen)"
    assert grounded_res.to_dict()["model_used"] == "Gemini (gemini-4-hydrogen)"
    assert len(grounded_res.citations) == 1
    assert grounded_res.citations[0].page_number == 4
    assert grounded_res.citations[0].source_url == "https://example.edu/Academic_Regulations.pdf"

    # Rate limit (429) handling returns friendly message when no OpenRouter key
    mock_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
    rate_res = engine.answer_question("What is the minimum attendance?", top_k=3)
    assert rate_res.error == "rate_limit"
    assert "429" in rate_res.answer

    # Missing API key handling returns friendly message when neither key is set
    no_key_settings = Settings(
        gemini_api_key="your_api_key_here",
        gemini_model="gemini-4-hydrogen",
        chroma_persist_dir=tmpdir,
        chroma_collection_name="rag_test_collection",
        embedding_model_name="all-MiniLM-L6-v2",
        chunk_size=800,
        chunk_overlap=150,
        default_max_pages=25,
        default_max_docs=15,
        default_max_depth=2,
        request_timeout=10,
        max_doc_size_bytes=15 * 1024 * 1024,
        default_top_k=5,
    )
    no_key_engine = RAGEngine(vector_store=store, settings=no_key_settings)
    key_res = no_key_engine.answer_question("What is the minimum attendance?", top_k=3)
    assert key_res.error == "missing_api_key"


def test_rag_engine_gemini_model_fallback_and_openrouter_fallback(tmp_path: Path) -> None:
    tmpdir = str(tmp_path)
    store = VectorStore(
        persist_dir=tmpdir,
        collection_name="fallback_test_collection",
        embedding_model=_DeterministicFakeEmbedder(),
    )
    store.index_documents(
        [
            DocumentRecord(
                text="Minimum attendance required is 75 percent per semester.",
                source_url="https://example.edu/Academic_Regulations.pdf",
                title="Academic Regulations",
                doc_type="pdf",
                page_number=4,
            )
        ]
    )

    # 1. Primary Gemini model returns 503 -> falls back to gemini-3.8-flash
    settings = Settings(
        gemini_api_key="test-key-123",
        gemini_model="gemini-4-hydrogen",
        chroma_persist_dir=tmpdir,
        chroma_collection_name="fallback_test_collection",
        embedding_model_name="all-MiniLM-L6-v2",
        chunk_size=800,
        chunk_overlap=150,
        default_max_pages=25,
        default_max_docs=15,
        default_max_depth=2,
        request_timeout=10,
        max_doc_size_bytes=15 * 1024 * 1024,
        default_top_k=5,
        openrouter_api_key="or-test-key",
        openrouter_model="openrouter/free",
    )

    mock_client = MagicMock()
    fallback_ok = MagicMock()
    fallback_ok.text = "Minimum attendance is 75 percent [1]."
    mock_client.models.generate_content.side_effect = [
        RuntimeError("503 UNAVAILABLE"),
        fallback_ok,
    ]
    engine = RAGEngine(vector_store=store, settings=settings, genai_client=mock_client)
    res_gemini_fb = engine.answer_question("What is the minimum attendance?")
    assert res_gemini_fb.error is None
    assert res_gemini_fb.model_used == "Gemini (gemini-3.8-flash)"
    assert "75 percent" in res_gemini_fb.answer

    # 2. All Gemini models fail with 503/429 -> falls back to OpenRouter
    mock_client.models.generate_content.side_effect = RuntimeError("503 Service Unavailable")
    mock_or_resp = MagicMock()
    mock_or_resp.raise_for_status.return_value = None
    mock_or_resp.json.return_value = {
        "model": "openrouter/free",
        "choices": [{"message": {"content": "Attendance must be at least 75 percent [1]."}}],
    }

    with patch("rag_engine.requests.post", return_value=mock_or_resp) as mock_post:
        res_or = engine.answer_question("What is the minimum attendance?")
        assert res_or.error is None
        assert res_or.model_used == "OpenRouter (openrouter/free)"
        assert "75 percent" in res_or.answer
        assert len(res_or.citations) == 1
        assert res_or.citations[0].page_number == 4
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer or-test-key"

    # 3. Missing Gemini key + valid OpenRouter key -> uses OpenRouter directly
    only_or_settings = Settings(
        gemini_api_key="",
        gemini_model="gemini-4-hydrogen",
        chroma_persist_dir=tmpdir,
        chroma_collection_name="fallback_test_collection",
        embedding_model_name="all-MiniLM-L6-v2",
        chunk_size=800,
        chunk_overlap=150,
        default_max_pages=25,
        default_max_docs=15,
        default_max_depth=2,
        request_timeout=10,
        max_doc_size_bytes=15 * 1024 * 1024,
        default_top_k=5,
        openrouter_api_key="or-test-key",
        openrouter_model="openrouter/free",
    )
    only_or_engine = RAGEngine(vector_store=store, settings=only_or_settings)
    with patch("rag_engine.requests.post", return_value=mock_or_resp) as mock_post_direct:
        res_direct = only_or_engine.answer_question("What is the minimum attendance?")
        assert res_direct.error is None
        assert res_direct.model_used == "OpenRouter (openrouter/free)"
        assert mock_post_direct.called


def test_rag_engine_deduplicates_citations_by_url_and_page() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="id1",
            text="Students must maintain 75% attendance.",
            source_url="https://example.edu/handbook.pdf",
            title="Handbook",
            doc_type="pdf",
            page_number=4,
            chunk_index=0,
            score=0.92,
        ),
        RetrievedChunk(
            chunk_id="id2",
            text="Medical leave requires Dean approval.",
            source_url="https://example.edu/handbook.pdf",
            title="Handbook",
            doc_type="pdf",
            page_number=4,
            chunk_index=1,
            score=0.87,
        ),
        RetrievedChunk(
            chunk_id="id3",
            text="Lab attendance is counted separately.",
            source_url="https://example.edu/handbook.pdf",
            title="Handbook",
            doc_type="pdf",
            page_number=5,
            chunk_index=0,
            score=0.81,
        ),
    ]

    prompt = build_grounded_prompt("What are the attendance rules?", chunks)
    # Page 4 chunks merge into [1], Page 5 becomes [2] (no [3] source block)
    assert "[1] Title: Handbook" in prompt
    assert "[2] Title: Handbook" in prompt
    assert "[3] Title:" not in prompt
    assert "Students must maintain 75% attendance." in prompt
    assert "Medical leave requires Dean approval." in prompt

    citations = _extract_citations("75% attendance [1] and separate lab tracking [2].", chunks)
    assert len(citations) == 2
    assert [(c.index, c.page_number) for c in citations] == [(1, 4), (2, 5)]
