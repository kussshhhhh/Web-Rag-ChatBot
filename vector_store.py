"""Text chunking, local embedding generation, and persistent ChromaDB storage."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
)
from document_parser import DocumentRecord

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A semantic search result returned from ChromaDB."""

    chunk_id: str
    text: str
    source_url: str
    title: str
    doc_type: str
    page_number: Optional[int]
    chunk_index: int
    score: float


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks preferring paragraph/sentence boundaries.

    Args:
        text: Cleaned document text to split.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Number of overlapping characters between adjacent chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    text_len = len(cleaned)
    start = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            # Prefer splitting on paragraph, newline, sentence end, or space
            search_floor = start + max(1, int(chunk_size * 0.5))
            window = cleaned[search_floor:end]

            split_offset = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                pos = window.rfind(sep)
                if pos != -1:
                    split_offset = search_floor + pos + len(sep)
                    break

            if split_offset > start:
                end = split_offset

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Avoid starting inside the middle of a word when possible
        if next_start < text_len and not cleaned[next_start - 1].isspace():
            next_space = cleaned.find(" ", next_start, min(next_start + 25, end))
            if next_space != -1:
                next_start = next_space + 1

        start = next_start

    return chunks


def make_chunk_id(
    source_url: str,
    page_number: Optional[int],
    chunk_index: int,
) -> str:
    """Generate a deterministic SHA-256 ID so re-indexing avoids duplicates."""
    page_key = str(page_number) if page_number is not None else "none"
    raw_key = f"{source_url}::{page_key}::{chunk_index}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class VectorStore:
    """Manages SentenceTransformer embeddings and persistent ChromaDB storage."""

    def __init__(
        self,
        persist_dir: str = CHROMA_PERSIST_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        embedding_model: Optional[Any] = None,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._embedder = embedding_model

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> chromadb.Collection:
        """Open or create the Chroma collection configured for cosine similarity."""
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _get_embedder(self) -> Any:
        """Lazily load the local SentenceTransformer embedding model."""
        if self._embedder is None:
            logger.info("Loading SentenceTransformer model: %s", self.embedding_model_name)
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Compute L2-normalized dense embeddings for a list of strings."""
        embedder = self._get_embedder()
        vectors = embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]

    def index_documents(
        self,
        records: list[DocumentRecord],
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> dict[str, int]:
        """Chunk, embed, and upsert `DocumentRecord` items into ChromaDB."""
        if not records:
            return {"records_processed": 0, "chunks_indexed": 0}

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for record in records:
            text_chunks = chunk_text(
                record.text,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            domain = urlparse(record.source_url).netloc.lower()
            page_meta = int(record.page_number) if record.page_number is not None else 0

            for chunk_idx, chunk in enumerate(text_chunks):
                chunk_id = make_chunk_id(record.source_url, record.page_number, chunk_idx)
                if chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk_id)
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source_url": record.source_url,
                        "title": record.title,
                        "doc_type": record.doc_type,
                        "page_number": page_meta,
                        "chunk_index": chunk_idx,
                        "domain": domain,
                    }
                )

        if not documents:
            return {"records_processed": len(records), "chunks_indexed": 0}

        if progress_callback is not None:
            progress_callback(f"Generating embeddings for {len(documents)} chunks...", 0.6)

        batch_size = 64
        total = len(documents)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_docs = documents[start:end]
            batch_ids = ids[start:end]
            batch_meta = metadatas[start:end]
            batch_embeddings = self._embed_texts(batch_docs)

            self.collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                embeddings=batch_embeddings,
                metadatas=batch_meta,
            )

            if progress_callback is not None:
                frac = 0.6 + 0.4 * (end / total)
                progress_callback(f"Indexed {end}/{total} chunks into ChromaDB", frac)

        return {"records_processed": len(records), "chunks_indexed": total}

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """Retrieve top-k semantically similar chunks with cosine similarity scores."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        count = self.collection.count()
        if count == 0:
            return []

        n_results = min(max(1, top_k), count)
        query_embedding = self._embed_texts([cleaned_query])[0]

        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = raw.get("ids", [[]])[0]
        docs_list = raw.get("documents", [[]])[0]
        metas_list = raw.get("metadatas", [[]])[0]
        dists_list = raw.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, dist in zip(
            ids_list, docs_list, metas_list, dists_list
        ):
            # Chroma cosine distance = 1 - cosine_similarity
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            raw_page = meta.get("page_number", 0)
            page_number = int(raw_page) if raw_page and int(raw_page) > 0 else None

            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=doc_text,
                    source_url=str(meta.get("source_url", "")),
                    title=str(meta.get("title", "Untitled")),
                    doc_type=str(meta.get("doc_type", "html")),
                    page_number=page_number,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=round(similarity, 4),
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results

    def get_index_stats(self) -> dict[str, Any]:
        """Return summary statistics and source inventory for the current index."""
        total_chunks = self.collection.count()
        if total_chunks == 0:
            return {
                "total_chunks": 0,
                "html_pages": 0,
                "docs_count": 0,
                "domains": [],
                "sources": [],
            }

        data = self.collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []

        html_urls: set[str] = set()
        doc_urls: set[str] = set()
        domains: set[str] = set()
        source_map: dict[str, dict[str, Any]] = {}

        for meta in metadatas:
            url = str(meta.get("source_url", ""))
            doc_type = str(meta.get("doc_type", "html"))
            title = str(meta.get("title", "Untitled"))
            domain = str(meta.get("domain", "")) or urlparse(url).netloc.lower()
            raw_page = meta.get("page_number", 0)
            page_num = int(raw_page) if raw_page and int(raw_page) > 0 else None

            if domain:
                domains.add(domain)
            if doc_type == "html":
                html_urls.add(url)
            else:
                doc_urls.add(url)

            if url not in source_map:
                source_map[url] = {
                    "title": title,
                    "source_url": url,
                    "doc_type": doc_type,
                    "chunk_count": 0,
                    "pages": set(),
                }
            source_map[url]["chunk_count"] += 1
            if page_num is not None:
                source_map[url]["pages"].add(page_num)

        sources_list: list[dict[str, Any]] = []
        for entry in source_map.values():
            sources_list.append(
                {
                    "title": entry["title"],
                    "source_url": entry["source_url"],
                    "doc_type": entry["doc_type"],
                    "chunk_count": entry["chunk_count"],
                    "pages": sorted(entry["pages"]),
                }
            )

        sources_list.sort(key=lambda s: (s["doc_type"] == "html", s["title"].lower()))

        return {
            "total_chunks": total_chunks,
            "html_pages": len(html_urls),
            "docs_count": len(doc_urls),
            "domains": sorted(domains),
            "sources": sources_list,
        }

    def clear_index(self) -> None:
        """Delete all indexed chunks and recreate an empty Chroma collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception as exc:
            logger.warning("Failed deleting collection %s: %s", self.collection_name, exc)
        self.collection = self._get_or_create_collection()
