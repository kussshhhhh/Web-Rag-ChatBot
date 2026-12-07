"""Streamlit web interface for the Web-to-RAG AI Chatbot.

Provides a minimal sidebar to crawl and index any public website
(HTML + PDF/DOCX/TXT), a compact knowledge-base status summary, and a
focused chat interface with clickable citations and retrieved-context inspection.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import streamlit as st

from config import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_DOCS,
    DEFAULT_MAX_PAGES,
    DEFAULT_TOP_K,
    get_settings,
)
from crawler import WebCrawler
from document_parser import DocumentRecord, parse_document_url, parse_html
from rag_engine import RAGEngine
from vector_store import VectorStore


st.set_page_config(
    page_title="Web-to-RAG Assistant",
    layout="centered",
)


def _apply_minimal_layout_css() -> None:
    """Apply subtle width constraint and hide top-right Deploy toolbar noise."""
    st.html(
        """
        <style>
        .stMainBlockContainer {
            max-width: 780px;
            padding-top: 2.25rem;
        }
        [data-testid="stDeployButton"],
        .stAppDeployButton {
            display: none;
        }
        </style>
        """
    )


@st.cache_resource(show_spinner="Loading local embedding model and ChromaDB...")
def get_vector_store() -> VectorStore:
    """Create and cache a singleton `VectorStore` across Streamlit reruns."""
    return VectorStore()


def _init_session_state() -> None:
    """Initialize chat history and UI state keys."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_crawl_report" not in st.session_state:
        st.session_state.last_crawl_report = None


def _format_citation_inline(citation: dict[str, Any]) -> str:
    """Format a compact clickable citation link with optional PDF page number."""
    title = citation.get("title") or citation.get("source_url") or "Source"
    url = citation.get("source_url", "")
    page_number = citation.get("page_number")
    index = citation.get("index", 1)

    link_part = f"[{title}]({url})" if url else title
    if page_number:
        return f"[{index}] {link_part} (p. {page_number})"
    return f"[{index}] {link_part}"


def _render_assistant_extras(message: dict[str, Any]) -> None:
    """Render compact clickable Sources and collapsed Retrieved Context expander."""
    citations = message.get("citations") or []
    retrieved = message.get("retrieved_chunks") or []

    if citations:
        formatted = "  \n".join(_format_citation_inline(cit) for cit in citations)
        st.caption(f"Sources:  \n{formatted}")

    if retrieved:
        with st.expander("Retrieved Context", expanded=False):
            for idx, chunk in enumerate(retrieved, start=1):
                page_info = (
                    f" (p. {chunk['page_number']})"
                    if chunk.get("page_number")
                    else ""
                )
                score_val = f"{chunk['score']:.4f}"
                st.caption(
                    f"[{idx}] [{chunk['title']}]({chunk['source_url']}){page_info} · "
                    f"{chunk['doc_type'].upper()} · Similarity {score_val}"
                )
                st.code(chunk["text"], language=None)


def _run_indexing_pipeline(
    target_url: str,
    max_pages: int,
    max_docs: int,
    max_depth: int,
    vector_store: VectorStore,
) -> None:
    """Execute crawling, document extraction, chunking, and ChromaDB indexing."""
    progress_bar = st.sidebar.progress(0.0)
    status_box = st.sidebar.empty()

    def on_crawl_progress(
        message: str,
        pages_crawled: int,
        docs_found: int,
        page_budget: int,
    ) -> None:
        fraction = min(0.45, 0.05 + 0.40 * (pages_crawled / max(1, page_budget)))
        progress_bar.progress(fraction)
        status_box.caption(
            f"{message} · Pages: {pages_crawled}/{page_budget}, Docs: {docs_found}"
        )

    status_box.caption("Starting domain-restricted BFS crawl...")
    crawler = WebCrawler(
        max_pages=max_pages,
        max_docs=max_docs,
        max_depth=max_depth,
    )
    crawl_result = crawler.crawl(target_url, progress_callback=on_crawl_progress)

    records: list[DocumentRecord] = []

    total_html = len(crawl_result.html_pages)
    for idx, page in enumerate(crawl_result.html_pages, start=1):
        status_box.caption(f"Parsing HTML ({idx}/{total_html}): {page.url}")
        records.extend(parse_html(page.url, page.html))
    progress_bar.progress(0.55)

    total_docs = len(crawl_result.document_links)
    for idx, doc_link in enumerate(crawl_result.document_links, start=1):
        status_box.caption(
            f"Extracting {doc_link.doc_type.upper()} ({idx}/{total_docs}): {doc_link.url}"
        )
        records.extend(parse_document_url(doc_link.url, doc_link.doc_type))
        frac = 0.55 + 0.20 * (idx / max(1, total_docs))
        progress_bar.progress(min(0.75, frac))

    if not records:
        progress_bar.empty()
        status_box.empty()
        st.sidebar.error(
            "No readable text could be extracted from the target website. "
            "Check the URL or verify the site does not require JavaScript rendering."
        )
        st.session_state.last_crawl_report = {
            "domain": crawl_result.base_domain,
            "pages_crawled": crawl_result.stats.pages_crawled,
            "docs_found": crawl_result.stats.docs_found,
            "chunks_indexed": 0,
            "failed_count": crawl_result.stats.failed_count,
        }
        return

    def on_index_progress(message: str, frac: float) -> None:
        mapped = 0.75 + 0.25 * max(0.0, min(1.0, (frac - 0.6) / 0.4))
        progress_bar.progress(min(1.0, mapped))
        status_box.caption(message)

    index_summary = vector_store.index_documents(
        records,
        progress_callback=on_index_progress,
    )
    progress_bar.progress(1.0)
    status_box.success(
        f"Indexed {index_summary['chunks_indexed']} chunks from "
        f"{crawl_result.stats.pages_crawled} pages and {crawl_result.stats.docs_found} docs."
    )

    st.session_state.last_crawl_report = {
        "domain": crawl_result.base_domain,
        "pages_crawled": crawl_result.stats.pages_crawled,
        "docs_found": crawl_result.stats.docs_found,
        "chunks_indexed": index_summary["chunks_indexed"],
        "failed_count": crawl_result.stats.failed_count,
    }


def _handle_user_query(
    question: str,
    top_k: int,
    rag_engine: RAGEngine,
) -> None:
    """Append user message, execute RAG pipeline, and store assistant reply."""
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching indexed content..."):
            rag_engine.reload_settings()
            result = rag_engine.answer_question(question, top_k=top_k)

        st.markdown(result.answer)

        serialized_citations = [c.to_dict() for c in result.citations]
        serialized_chunks = [
            {
                "text": chunk.text,
                "source_url": chunk.source_url,
                "title": chunk.title,
                "doc_type": chunk.doc_type,
                "page_number": chunk.page_number,
                "score": chunk.score,
            }
            for chunk in result.retrieved_chunks
        ]

        assistant_msg = {
            "role": "assistant",
            "content": result.answer,
            "model_used": result.model_used,
            "citations": serialized_citations,
            "retrieved_chunks": serialized_chunks,
        }
        _render_assistant_extras(assistant_msg)
        st.session_state.messages.append(assistant_msg)


def main() -> None:
    """Render the minimal Web-to-RAG Assistant interface."""
    _apply_minimal_layout_css()
    _init_session_state()

    vector_store = get_vector_store()
    settings = get_settings()
    rag_engine = RAGEngine(vector_store=vector_store, settings=settings)

    # -----------------------------------------------------------------------
    # Sidebar: Focused URL Input, Primary Action & Collapsed Settings/Manage
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.subheader("Website Indexing")
        url_input = st.text_input(
            "Website URL",
            placeholder="https://example.edu",
            help="Enter any public HTTP/HTTPS URL. Crawling stays strictly on this domain.",
        )

        index_clicked = st.button(
            "Index Website",
            type="primary",
            width="stretch",
        )

        with st.expander("Crawl & Retrieval Settings", expanded=False):
            max_pages = st.slider(
                "Max Web Pages",
                min_value=5,
                max_value=50,
                value=DEFAULT_MAX_PAGES,
                step=5,
                key="max_pages_slider",
            )
            max_docs = st.slider(
                "Max Documents / PDFs",
                min_value=5,
                max_value=30,
                value=DEFAULT_MAX_DOCS,
                step=5,
                key="max_docs_slider",
            )
            max_depth = st.slider(
                "Crawl Depth",
                min_value=1,
                max_value=3,
                value=DEFAULT_MAX_DEPTH,
                step=1,
                key="max_depth_slider",
            )
            top_k = st.slider(
                "Top-K Retrieval",
                min_value=3,
                max_value=8,
                value=DEFAULT_TOP_K,
                step=1,
                key="top_k_slider",
            )

        if index_clicked:
            cleaned_url = url_input.strip()
            if not cleaned_url:
                st.warning("Please enter a valid website URL first.")
            else:
                parsed = urlparse(
                    cleaned_url if "://" in cleaned_url else f"https://{cleaned_url}"
                )
                if not parsed.netloc:
                    st.error("Invalid URL format. Example: https://university.edu")
                else:
                    _run_indexing_pipeline(
                        target_url=cleaned_url,
                        max_pages=max_pages,
                        max_docs=max_docs,
                        max_depth=max_depth,
                        vector_store=vector_store,
                    )

        st.divider()
        st.caption("Indexed Knowledge Base")
        stats = vector_store.get_index_stats()
        if stats["total_chunks"] > 0:
            domains_label = ", ".join(stats["domains"])
            st.caption(
                f"Domain: `{domains_label}` · {stats['html_pages']} pages · "
                f"{stats['docs_count']} docs · {stats['total_chunks']} chunks"
            )
        else:
            st.caption("No content indexed yet.")

        with st.expander("Manage Knowledge Base", expanded=False):
            if stats["sources"]:
                for src in stats["sources"]:
                    doc_badge = src["doc_type"].upper()
                    page_note = (
                        f" ({len(src['pages'])} p.)"
                        if src["pages"]
                        else ""
                    )
                    st.caption(
                        f"- [{src['title']}]({src['source_url']}) · "
                        f"`{doc_badge}`{page_note} · {src['chunk_count']} chunks"
                    )
            else:
                st.caption("Indexed sources will appear here after crawling.")

            if st.button("Clear Knowledge Base", width="stretch"):
                vector_store.clear_index()
                st.session_state.messages = []
                st.session_state.last_crawl_report = None
                st.success("Knowledge base cleared.")
                st.rerun()

            st.caption(
                f"Embeddings: `{settings.embedding_model_name}` · "
                f"LLM: `{settings.gemini_model}`"
            )

    # -----------------------------------------------------------------------
    # Main Area: Minimal Header, Empty-State Suggestions & Chat Stream
    # -----------------------------------------------------------------------
    st.title("Web-to-RAG Assistant")
    st.caption(
        "Ask grounded questions across any public website and its linked PDF, DOCX, and TXT documents."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_assistant_extras(message)

    user_input = st.chat_input("Ask a question about the indexed website...")

    suggestions_slot = st.empty()
    clicked_suggestion: str | None = None
    if not st.session_state.messages and not user_input:
        example_questions = [
            "What is the minimum attendance required?",
            "Summarize the key rules or policies found on this site",
            "What documents, programs, or deadlines are mentioned on this site?",
        ]
        with suggestions_slot.container():
            st.caption("Try an example question")
            btn_cols = st.columns(len(example_questions))
            for idx, (col, q_text) in enumerate(zip(btn_cols, example_questions)):
                if col.button(q_text, key=f"example_q_{idx}", width="stretch"):
                    clicked_suggestion = q_text

    active_question = user_input or clicked_suggestion
    if active_question:
        suggestions_slot.empty()
        _handle_user_query(active_question, top_k=top_k, rag_engine=rag_engine)


if __name__ == "__main__":
    main()
