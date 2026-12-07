"""Centralized configuration for the Web-to-RAG AI Chatbot.

Loads environment variables from `.env` and exposes typed constants and
runtime settings used across the crawler, parser, vector store, RAG engine,
and Streamlit application.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Base project directory
BASE_DIR: Path = Path(__file__).resolve().parent

# Load environment variables from .env if present
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)


# ---------------------------------------------------------------------------
# Crawling & Parsing Settings
# ---------------------------------------------------------------------------
DEFAULT_MAX_PAGES: int = 25
DEFAULT_MAX_DOCS: int = 15
DEFAULT_MAX_DEPTH: int = 2
REQUEST_TIMEOUT: int = 10
MAX_DOC_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB cap per downloadable file
CRAWL_DELAY_SECONDS: float = 0.25  # Polite delay between requests

USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36 WebRAGBot/1.0"
)

SUPPORTED_DOC_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt")

SKIPPED_EXTENSIONS: tuple[str, ...] = (
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".bmp", ".tiff",
    ".mp4", ".mp3", ".wav", ".avi", ".mov", ".mkv", ".webm",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".css", ".js", ".mjs", ".map",
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".xml", ".rss", ".atom",
)

SKIPPED_SCHEMES: tuple[str, ...] = ("mailto:", "tel:", "javascript:", "data:", "ftp:")


# ---------------------------------------------------------------------------
# Chunking & Embedding Settings
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Vector Database (ChromaDB) Settings
# ---------------------------------------------------------------------------
CHROMA_PERSIST_DIR: str = str(BASE_DIR / "chroma_db")
CHROMA_COLLECTION_NAME: str = "web_rag_chunks"
DEFAULT_TOP_K: int = 5


# ---------------------------------------------------------------------------
# Gemini & OpenRouter LLM Settings
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_MODEL: str = "gemini-4-hydrogen"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
DEFAULT_OPENROUTER_MODEL: str = "openrouter/free"
OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1/chat/completions"


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of application configuration loaded from environment."""

    gemini_api_key: str
    gemini_model: str
    chroma_persist_dir: str
    chroma_collection_name: str
    embedding_model_name: str
    chunk_size: int
    chunk_overlap: int
    default_max_pages: int
    default_max_docs: int
    default_max_depth: int
    request_timeout: int
    max_doc_size_bytes: int
    default_top_k: int
    openrouter_api_key: str = ""
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL


def get_settings() -> Settings:
    """Load current settings from `.env` / environment variables."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    openrouter_model = (
        os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip()
        or DEFAULT_OPENROUTER_MODEL
    )

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model_name,
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", CHROMA_PERSIST_DIR),
        chroma_collection_name=CHROMA_COLLECTION_NAME,
        embedding_model_name=EMBEDDING_MODEL_NAME,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        default_max_pages=DEFAULT_MAX_PAGES,
        default_max_docs=DEFAULT_MAX_DOCS,
        default_max_depth=DEFAULT_MAX_DEPTH,
        request_timeout=REQUEST_TIMEOUT,
        max_doc_size_bytes=MAX_DOC_SIZE_BYTES,
        default_top_k=DEFAULT_TOP_K,
        openrouter_api_key=openrouter_key,
        openrouter_model=openrouter_model,
    )
