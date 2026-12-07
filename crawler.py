"""Domain-restricted Breadth-First Search (BFS) web crawler.

Discovers internal HTML pages and linked downloadable documents (`.pdf`,
`.docx`, `.txt`) while honoring crawl depth, page/document caps, polite delays,
and graceful error handling.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

from config import (
    CRAWL_DELAY_SECONDS,
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_DOCS,
    DEFAULT_MAX_PAGES,
    REQUEST_TIMEOUT,
    SKIPPED_EXTENSIONS,
    SKIPPED_SCHEMES,
    SUPPORTED_DOC_EXTENSIONS,
    USER_AGENT,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int, int, int], None]


@dataclass
class CrawledPage:
    """Represents a successfully fetched internal HTML page."""

    url: str
    html: str
    depth: int


@dataclass
class DiscoveredDoc:
    """Represents a discovered downloadable document link."""

    url: str
    doc_type: str  # "pdf", "docx", or "txt"


@dataclass
class CrawlStats:
    """Summary counters produced by a crawl session."""

    pages_crawled: int = 0
    docs_found: int = 0
    skipped_count: int = 0
    failed_count: int = 0


@dataclass
class CrawlResult:
    """Structured output returned by `WebCrawler.crawl`."""

    root_url: str
    base_domain: str
    html_pages: list[CrawledPage] = field(default_factory=list)
    document_links: list[DiscoveredDoc] = field(default_factory=list)
    failed_urls: list[tuple[str, str]] = field(default_factory=list)
    skipped_urls: list[str] = field(default_factory=list)
    stats: CrawlStats = field(default_factory=CrawlStats)


def normalize_url(url: str) -> str:
    """Normalize a URL by stripping fragments and standardizing path/host."""
    raw = url.strip()
    if not raw:
        return ""

    parsed = urlparse(raw)
    if not parsed.scheme:
        parsed = urlparse(f"https://{raw}")

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"

    # Drop `#fragment` completely to prevent duplicate visits to anchors
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


def is_same_domain(url: str, base_domain: str) -> bool:
    """Return True if `url` uses HTTP(S) and matches `base_domain`."""
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and parsed.netloc.lower() == base_domain.lower()


def classify_url(url: str) -> str:
    """Classify a URL as 'skip', 'pdf', 'docx', 'txt', or 'html'."""
    lowered = url.lower().strip()
    if not lowered or lowered.startswith(SKIPPED_SCHEMES):
        return "skip"

    parsed = urlparse(lowered)
    if parsed.scheme not in ("http", "https"):
        return "skip"

    ext = Path(parsed.path).suffix.lower()
    if ext in SUPPORTED_DOC_EXTENSIONS:
        return ext.lstrip(".")
    if ext in SKIPPED_EXTENSIONS:
        return "skip"
    return "html"


class WebCrawler:
    """Polite, domain-restricted BFS web crawler."""

    def __init__(
        self,
        max_pages: int = DEFAULT_MAX_PAGES,
        max_docs: int = DEFAULT_MAX_DOCS,
        max_depth: int = DEFAULT_MAX_DEPTH,
        timeout: int = REQUEST_TIMEOUT,
        delay: float = CRAWL_DELAY_SECONDS,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.max_pages = max(1, max_pages)
        self.max_docs = max(0, max_docs)
        self.max_depth = max(0, max_depth)
        self.timeout = timeout
        self.delay = max(0.0, delay)
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def crawl(
        self,
        start_url: str,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> CrawlResult:
        """Perform BFS crawling starting from `start_url` within its domain.

        Args:
            start_url: Root URL to begin crawling from.
            progress_callback: Optional callable `(message, pages_crawled,
                docs_found, max_pages)` invoked as progress updates.
        """
        root_url = normalize_url(start_url)
        parsed_root = urlparse(root_url)
        base_domain = parsed_root.netloc.lower()

        result = CrawlResult(root_url=root_url, base_domain=base_domain)
        if not root_url or not base_domain:
            result.failed_urls.append((start_url, "Invalid starting URL"))
            result.stats.failed_count = 1
            return result

        queue: deque[tuple[str, int]] = deque([(root_url, 0)])
        queued_or_visited_pages: set[str] = {root_url}
        crawled_urls: set[str] = set()
        seen_docs: set[str] = set()
        seen_skipped: set[str] = set()

        def _notify(message: str) -> None:
            if progress_callback is not None:
                progress_callback(
                    message,
                    len(result.html_pages),
                    len(result.document_links),
                    self.max_pages,
                )

        def _record_skip(target_url: str) -> None:
            if target_url not in seen_skipped:
                seen_skipped.add(target_url)
                result.skipped_urls.append(target_url)

        while queue and len(result.html_pages) < self.max_pages:
            current_url, depth = queue.popleft()
            if current_url in crawled_urls:
                continue

            url_kind = classify_url(current_url)
            if url_kind in ("pdf", "docx", "txt"):
                if current_url not in seen_docs and len(result.document_links) < self.max_docs:
                    seen_docs.add(current_url)
                    result.document_links.append(
                        DiscoveredDoc(url=current_url, doc_type=url_kind)
                    )
                continue
            if url_kind == "skip":
                _record_skip(current_url)
                continue

            _notify(f"Crawling ({depth}/{self.max_depth}): {current_url}")
            if self.delay > 0 and result.html_pages:
                time.sleep(self.delay)

            try:
                response = self.session.get(
                    current_url,
                    timeout=self.timeout,
                    allow_redirects=True,
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                logger.warning("Crawl request failed for %s: %s", current_url, exc)
                result.failed_urls.append((current_url, str(exc)))
                continue

            # Resolve redirected URL and ensure it stays within target domain
            final_url = normalize_url(response.url or current_url)
            if not is_same_domain(final_url, base_domain):
                _record_skip(final_url)
                continue
            if final_url in crawled_urls:
                continue
            queued_or_visited_pages.add(final_url)

            content_type = response.headers.get("Content-Type", "").lower()

            # Handle links without file extensions that serve PDF/DOCX/TXT directly
            if "application/pdf" in content_type:
                if final_url not in seen_docs and len(result.document_links) < self.max_docs:
                    seen_docs.add(final_url)
                    result.document_links.append(DiscoveredDoc(url=final_url, doc_type="pdf"))
                continue
            if "wordprocessingml.document" in content_type:
                if final_url not in seen_docs and len(result.document_links) < self.max_docs:
                    seen_docs.add(final_url)
                    result.document_links.append(DiscoveredDoc(url=final_url, doc_type="docx"))
                continue
            if "text/plain" in content_type:
                if final_url not in seen_docs and len(result.document_links) < self.max_docs:
                    seen_docs.add(final_url)
                    result.document_links.append(DiscoveredDoc(url=final_url, doc_type="txt"))
                continue
            if "text/html" not in content_type and "application/xhtml" not in content_type:
                _record_skip(final_url)
                continue

            crawled_urls.add(final_url)
            html_text = response.text
            result.html_pages.append(CrawledPage(url=final_url, html=html_text, depth=depth))
            _notify(f"Crawled: {final_url}")

            if depth >= self.max_depth:
                continue

            # Discover child links within the same domain
            soup = BeautifulSoup(html_text, "lxml")
            for anchor in soup.find_all("a", href=True):
                href = anchor["href"].strip()
                if not href or href.startswith("#") or href.lower().startswith(SKIPPED_SCHEMES):
                    continue

                absolute_url = normalize_url(urljoin(final_url, href))
                if not absolute_url or not is_same_domain(absolute_url, base_domain):
                    _record_skip(absolute_url or href)
                    continue

                kind = classify_url(absolute_url)
                if kind == "skip":
                    _record_skip(absolute_url)
                elif kind in ("pdf", "docx", "txt"):
                    if absolute_url not in seen_docs and len(result.document_links) < self.max_docs:
                        seen_docs.add(absolute_url)
                        result.document_links.append(
                            DiscoveredDoc(url=absolute_url, doc_type=kind)
                        )
                        _notify(f"Found {kind.upper()}: {absolute_url}")
                elif kind == "html":
                    if (
                        absolute_url not in queued_or_visited_pages
                        and len(result.html_pages) + len(queue) < self.max_pages * 2
                    ):
                        queued_or_visited_pages.add(absolute_url)
                        queue.append((absolute_url, depth + 1))

        result.stats = CrawlStats(
            pages_crawled=len(result.html_pages),
            docs_found=len(result.document_links),
            skipped_count=len(result.skipped_urls),
            failed_count=len(result.failed_urls),
        )
        _notify("Crawling complete.")
        return result
