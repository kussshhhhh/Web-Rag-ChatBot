"""Document extraction utilities for HTML, PDF, DOCX, and TXT sources.

Each extractor normalizes text and returns standardized `DocumentRecord`
objects carrying complete source metadata (including 1-indexed `page_number`
for PDF documents).
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

import docx
import fitz  # PyMuPDF
import requests
from bs4 import BeautifulSoup

from config import MAX_DOC_SIZE_BYTES, REQUEST_TIMEOUT, USER_AGENT

logger = logging.getLogger(__name__)

# HTML tags that typically contain boilerplate navigation or non-content code
_BOILERPLATE_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "nav",
    "footer",
    "header",
    "aside",
    "noscript",
)


@dataclass
class DocumentRecord:
    """Standardized unit of extracted text with provenance metadata."""

    text: str
    source_url: str
    title: str
    doc_type: str  # "html", "pdf", "docx", or "txt"
    page_number: Optional[int] = None

    def to_dict(self) -> dict[str, object]:
        """Serialize the record to a plain dictionary."""
        return asdict(self)


def _clean_whitespace(text: str) -> str:
    """Collapse excessive whitespace while preserving paragraph structure."""
    if not text:
        return ""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1 and cleaned_lines:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _title_from_url(url: str) -> str:
    """Derive a human-readable fallback title from a URL's path or domain."""
    parsed = urlparse(url)
    path_name = unquote(Path(parsed.path).name)
    if path_name:
        return path_name
    return parsed.netloc or url


def parse_html(url: str, html_content: str) -> list[DocumentRecord]:
    """Extract clean readable text and `<title>` from raw HTML content.

    Strips navigation, scripts, styles, headers, footers, asides, and
    noscript blocks before text extraction.
    """
    if not html_content or not html_content.strip():
        return []

    soup = BeautifulSoup(html_content, "lxml")

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""
    if not title:
        title = _title_from_url(url)

    for tag_name in _BOILERPLATE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    raw_text = soup.get_text(separator="\n")
    cleaned_text = _clean_whitespace(raw_text)
    if not cleaned_text:
        logger.info("No readable text extracted from HTML page: %s", url)
        return []

    return [
        DocumentRecord(
            text=cleaned_text,
            source_url=url,
            title=title,
            doc_type="html",
            page_number=None,
        )
    ]


def parse_pdf_bytes(
    url: str,
    data: bytes,
    title: Optional[str] = None,
) -> list[DocumentRecord]:
    """Extract text page-by-page from PDF bytes with 1-indexed page numbers.

    Empty or scanned image-only pages are skipped cleanly and logged.
    """
    if not data:
        return []

    records: list[DocumentRecord] = []
    fallback_title = title or _title_from_url(url)

    try:
        pdf_doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        logger.warning("Failed to open PDF %s: %s", url, exc)
        return []

    try:
        meta_title = (pdf_doc.metadata or {}).get("title", "").strip()
        resolved_title = meta_title or fallback_title

        for page_index, page in enumerate(pdf_doc, start=1):
            page_text = _clean_whitespace(page.get_text("text"))
            if not page_text:
                logger.info(
                    "Skipping empty or scanned PDF page %d for %s",
                    page_index,
                    url,
                )
                continue

            records.append(
                DocumentRecord(
                    text=page_text,
                    source_url=url,
                    title=resolved_title,
                    doc_type="pdf",
                    page_number=page_index,
                )
            )
    finally:
        pdf_doc.close()

    return records


def parse_docx_bytes(
    url: str,
    data: bytes,
    title: Optional[str] = None,
) -> list[DocumentRecord]:
    """Extract paragraphs and tables cleanly from DOCX bytes."""
    if not data:
        return []

    resolved_title = title or _title_from_url(url)
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        logger.warning("Failed to open DOCX %s: %s", url, exc)
        return []

    parts: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))

    cleaned_text = _clean_whitespace("\n\n".join(parts))
    if not cleaned_text:
        logger.info("No readable text extracted from DOCX: %s", url)
        return []

    return [
        DocumentRecord(
            text=cleaned_text,
            source_url=url,
            title=resolved_title,
            doc_type="docx",
            page_number=None,
        )
    ]


def parse_txt_bytes(
    url: str,
    data: bytes,
    title: Optional[str] = None,
) -> list[DocumentRecord]:
    """Decode plain-text document bytes with UTF-8 and fallback encodings."""
    if not data:
        return []

    resolved_title = title or _title_from_url(url)
    decoded: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        decoded = data.decode("utf-8", errors="replace")

    cleaned_text = _clean_whitespace(decoded)
    if not cleaned_text:
        return []

    return [
        DocumentRecord(
            text=cleaned_text,
            source_url=url,
            title=resolved_title,
            doc_type="txt",
            page_number=None,
        )
    ]


def download_bytes(
    url: str,
    timeout: int = REQUEST_TIMEOUT,
    max_size_bytes: int = MAX_DOC_SIZE_BYTES,
    session: Optional[requests.Session] = None,
) -> Optional[bytes]:
    """Stream-download a document into memory with a strict byte-size cap."""
    client = session or requests.Session()
    headers = {"User-Agent": USER_AGENT}

    try:
        with client.get(url, headers=headers, timeout=timeout, stream=True) as resp:
            resp.raise_for_status()
            content_length = resp.headers.get("Content-Length")
            if content_length and content_length.isdigit():
                if int(content_length) > max_size_bytes:
                    logger.warning(
                        "Skipping %s: Content-Length (%s) exceeds %d byte cap",
                        url,
                        content_length,
                        max_size_bytes,
                    )
                    return None

            buffer = io.BytesIO()
            total_bytes = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > max_size_bytes:
                    logger.warning(
                        "Aborting download of %s: exceeded %d byte cap",
                        url,
                        max_size_bytes,
                    )
                    return None
                buffer.write(chunk)
            return buffer.getvalue()
    except requests.RequestException as exc:
        logger.warning("Failed to download document %s: %s", url, exc)
        return None


def parse_document_url(
    url: str,
    doc_type: str,
    timeout: int = REQUEST_TIMEOUT,
    max_size_bytes: int = MAX_DOC_SIZE_BYTES,
    session: Optional[requests.Session] = None,
) -> list[DocumentRecord]:
    """Download and parse a remote `.pdf`, `.docx`, or `.txt` document."""
    normalized_type = doc_type.lower().lstrip(".")
    raw_bytes = download_bytes(
        url=url,
        timeout=timeout,
        max_size_bytes=max_size_bytes,
        session=session,
    )
    if raw_bytes is None:
        return []

    if normalized_type == "pdf":
        return parse_pdf_bytes(url, raw_bytes)
    if normalized_type == "docx":
        return parse_docx_bytes(url, raw_bytes)
    if normalized_type == "txt":
        return parse_txt_bytes(url, raw_bytes)

    logger.warning("Unsupported document type '%s' for URL %s", doc_type, url)
    return []
