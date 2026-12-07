"""Retrieval-Augmented Generation (RAG) engine with Gemini & OpenRouter fallback.

Retrieves relevant context chunks from `VectorStore`, constructs a strict
anti-hallucination prompt requiring inline citations `[1]`, `[2]`, and calls
Google Gemini via `google-genai` with automatic model fallbacks and optional
OpenRouter fallback on 503/429 errors or missing Gemini credentials.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import requests
from google import genai

from config import (
    DEFAULT_TOP_K,
    GEMINI_FALLBACK_MODELS,
    OPENROUTER_API_URL,
    Settings,
    get_settings,
)
from vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)

NOT_FOUND_RESPONSE: str = (
    "I could not find this information in the indexed website content."
)

SYSTEM_INSTRUCTION: str = (
    "You are a strict, helpful Retrieval-Augmented Generation (RAG) assistant.\n"
    "Answer the user's question using ONLY the context excerpts provided below.\n\n"
    "STRICT RULES:\n"
    "1. Rely exclusively on the provided context excerpts. Do NOT use outside knowledge.\n"
    "2. Cite every factual claim inline using the matching source number in square brackets, "
    "such as [1], [2], or [1][3].\n"
    "3. Keep your answer concise, accurate, and directly focused on the question.\n"
    "4. If the provided context does not contain sufficient information to answer the question, "
    f'respond with this exact sentence and nothing else:\n"{NOT_FOUND_RESPONSE}"'
)


@dataclass
class Citation:
    """A unique source citation referenced in a generated answer."""

    index: int
    title: str
    source_url: str
    doc_type: str
    page_number: Optional[int]
    snippet: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the citation to a dictionary."""
        return asdict(self)


@dataclass
class RAGResponse:
    """Structured output returned by `RAGEngine.answer_question`."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    retrieved_count: int = 0
    model_used: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the response to a plain dictionary."""
        return {
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved_chunks": [asdict(chunk) for chunk in self.retrieved_chunks],
            "retrieved_count": self.retrieved_count,
            "model_used": self.model_used,
            "error": self.error,
        }


def _group_chunks_by_source(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Merge multiple chunks from the same `(source_url, page_number)` into one source.

    Preserves first-appearance order (highest similarity first) and combines
    distinct chunk excerpts so Gemini/OpenRouter cites a single `[n]` per page.
    """
    grouped: dict[tuple[str, Optional[int]], RetrievedChunk] = {}
    for chunk in chunks:
        norm_page = chunk.page_number if chunk.page_number and chunk.page_number > 0 else None
        key = (chunk.source_url, norm_page)
        if key not in grouped:
            grouped[key] = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                source_url=chunk.source_url,
                title=chunk.title,
                doc_type=chunk.doc_type,
                page_number=norm_page,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
            )
        else:
            existing = grouped[key]
            if chunk.text and chunk.text not in existing.text:
                existing.text = f"{existing.text}\n...\n{chunk.text}"
            if chunk.score > existing.score:
                existing.score = chunk.score
    return list(grouped.values())


def build_context_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Format deduplicated source excerpts and user question for the LLM."""
    grouped_sources = _group_chunks_by_source(chunks)
    context_blocks: list[str] = []
    for idx, chunk in enumerate(grouped_sources, start=1):
        page_label = f" | Page: {chunk.page_number}" if chunk.page_number else ""
        header = (
            f"[{idx}] Title: {chunk.title} | "
            f"Type: {chunk.doc_type.upper()}{page_label} | "
            f"URL: {chunk.source_url}"
        )
        context_blocks.append(f"{header}\nExcerpt:\n{chunk.text}")

    joined_context = "\n\n---\n\n".join(context_blocks)
    return (
        f"CONTEXT EXCERPTS:\n{joined_context}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "ANSWER:"
    )


def build_grounded_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Format system grounding rules, retrieved chunks, and user question."""
    return f"{SYSTEM_INSTRUCTION}\n\n{build_context_user_prompt(question, chunks)}"


def _is_transient_capacity_error(err_msg: str) -> bool:
    """Return True if an exception message indicates HTTP 503 or 429 throttling."""
    lowered = err_msg.lower()
    markers = (
        "503",
        "429",
        "unavailable",
        "overloaded",
        "resource_exhausted",
        "quota",
        "rate",
    )
    return any(marker in lowered for marker in markers)


def _is_auth_error(err_msg: str) -> bool:
    """Return True if an exception message indicates invalid/unauthorized key."""
    lowered = err_msg.lower()
    return any(
        marker in lowered
        for marker in ("401", "403", "api_key_invalid", "permission")
    )


def _extract_citations(
    answer: str,
    chunks: list[RetrievedChunk],
) -> list[Citation]:
    """Extract unique cited sources matching `[n]` markers in the answer."""
    grouped_sources = _group_chunks_by_source(chunks)
    if not grouped_sources or NOT_FOUND_RESPONSE.lower() in answer.lower():
        return []

    raw_groups = re.findall(r"\[([\d,\s]+)\]", answer)
    ordered_indices: list[int] = []
    for group in raw_groups:
        for raw_idx in re.findall(r"\d+", group):
            idx = int(raw_idx)
            if 1 <= idx <= len(grouped_sources) and idx not in ordered_indices:
                ordered_indices.append(idx)

    # Fallback: if model answered using context but omitted brackets, cite unique sources
    if not ordered_indices:
        ordered_indices = list(range(1, len(grouped_sources) + 1))

    citations: list[Citation] = []
    seen_sources: set[tuple[str, Optional[int]]] = set()

    for idx in ordered_indices:
        chunk = grouped_sources[idx - 1]
        source_key = (chunk.source_url, chunk.page_number)
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)

        snippet = chunk.text[:260].strip()
        if len(chunk.text) > 260:
            snippet += "..."

        citations.append(
            Citation(
                index=idx,
                title=chunk.title,
                source_url=chunk.source_url,
                doc_type=chunk.doc_type,
                page_number=chunk.page_number,
                snippet=snippet,
                score=chunk.score,
            )
        )

    return citations


class RAGEngine:
    """Coordinates vector retrieval and grounded Gemini/OpenRouter generation."""

    def __init__(
        self,
        vector_store: VectorStore,
        settings: Optional[Settings] = None,
        genai_client: Optional[Any] = None,
    ) -> None:
        self.vector_store = vector_store
        self.settings = settings or get_settings()
        self._client = genai_client

    def _get_client(self) -> genai.Client:
        """Create or reuse the official `google.genai.Client`."""
        if self._client is not None:
            return self._client
        self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def reload_settings(self) -> None:
        """Refresh settings from `.env` and reset cached client."""
        self.settings = get_settings()
        self._client = None

    def _gemini_candidate_models(self) -> list[str]:
        """Return ordered Gemini model names starting with configured model."""
        candidates = [self.settings.gemini_model]
        for fallback in GEMINI_FALLBACK_MODELS:
            if fallback not in candidates:
                candidates.append(fallback)
        return candidates

    def _call_openrouter(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
    ) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """Call OpenRouter Chat Completions API as a resilient fallback.

        Returns:
            Tuple of `(answer_text, model_used, error_message)`.
        """
        api_key = self.settings.openrouter_api_key
        model_name = self.settings.openrouter_model
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {
                    "role": "user",
                    "content": build_context_user_prompt(question, retrieved),
                },
            ],
        }

        try:
            resp = requests.post(
                OPENROUTER_API_URL,
                headers=headers,
                json=payload,
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return None, None, "OpenRouter returned an empty choices list."
            message = choices[0].get("message") or {}
            content = (message.get("content") or "").strip()
            used_model = str(data.get("model") or model_name)
            return content or NOT_FOUND_RESPONSE, f"OpenRouter ({used_model})", None
        except requests.RequestException as exc:
            logger.warning("OpenRouter fallback failed: %s", exc)
            return None, None, f"OpenRouter fallback failed: {exc}"
        except Exception as exc:
            logger.warning("Unexpected OpenRouter error: %s", exc)
            return None, None, f"OpenRouter fallback error: {exc}"

    def answer_question(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> RAGResponse:
        """Retrieve relevant context and generate a grounded, cited answer."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            return RAGResponse(
                answer="Please enter a question to search the indexed website.",
                retrieved_count=0,
            )

        retrieved = self.vector_store.search(cleaned_question, top_k=top_k)
        if not retrieved:
            return RAGResponse(
                answer=NOT_FOUND_RESPONSE,
                citations=[],
                retrieved_chunks=[],
                retrieved_count=0,
                model_used="None (no matching context)",
            )

        gemini_key = self.settings.gemini_api_key
        has_gemini_key = bool(gemini_key and gemini_key != "your_api_key_here")
        openrouter_key = self.settings.openrouter_api_key
        has_openrouter_key = bool(
            openrouter_key and openrouter_key != "your_openrouter_api_key_here"
        )

        if not has_gemini_key and not has_openrouter_key:
            return RAGResponse(
                answer=(
                    "⚠️ **No LLM API key is configured.** "
                    "Please open `.env`, set `GEMINI_API_KEY` (or `OPENROUTER_API_KEY`), "
                    "and ask your question again."
                ),
                citations=[],
                retrieved_chunks=retrieved,
                retrieved_count=len(retrieved),
                model_used="None",
                error="missing_api_key",
            )

        prompt = build_grounded_prompt(cleaned_question, retrieved)
        answer_text: Optional[str] = None
        model_used = ""
        last_gemini_error: Optional[str] = None
        should_fallback_openrouter = not has_gemini_key

        if has_gemini_key:
            client = self._get_client()
            for model_name in self._gemini_candidate_models():
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    answer_text = (getattr(response, "text", None) or "").strip()
                    if not answer_text:
                        answer_text = NOT_FOUND_RESPONSE
                    model_used = f"Gemini ({model_name})"
                    break
                except Exception as exc:
                    err_msg = str(exc)
                    last_gemini_error = err_msg
                    logger.warning("Gemini model '%s' failed: %s", model_name, err_msg)

                    if _is_transient_capacity_error(err_msg):
                        should_fallback_openrouter = True
                        continue

                    if _is_auth_error(err_msg):
                        return RAGResponse(
                            answer=(
                                "⚠️ **Invalid or unauthorized Gemini API key.** "
                                "Please verify your `GEMINI_API_KEY` in `.env`."
                            ),
                            citations=[],
                            retrieved_chunks=retrieved,
                            retrieved_count=len(retrieved),
                            model_used=f"Gemini ({model_name})",
                            error="auth_error",
                        )

                    return RAGResponse(
                        answer=f"⚠️ **Error calling Gemini API:** {err_msg}",
                        citations=[],
                        retrieved_chunks=retrieved,
                        retrieved_count=len(retrieved),
                        model_used=f"Gemini ({model_name})",
                        error="api_error",
                    )

        if answer_text is None and should_fallback_openrouter and has_openrouter_key:
            or_answer, or_model, or_error = self._call_openrouter(
                cleaned_question,
                retrieved,
            )
            if or_answer is not None and or_model is not None:
                answer_text = or_answer
                model_used = or_model
            else:
                return RAGResponse(
                    answer=(
                        "⚠️ **Both Gemini and OpenRouter fallback failed.** "
                        f"{or_error or last_gemini_error or ''}"
                    ).strip(),
                    citations=[],
                    retrieved_chunks=retrieved,
                    retrieved_count=len(retrieved),
                    model_used=f"OpenRouter ({self.settings.openrouter_model})",
                    error="api_error",
                )

        if answer_text is None:
            err_detail = last_gemini_error or "HTTP 429/503"
            return RAGResponse(
                answer=(
                    "⚠️ **Gemini API temporarily unavailable or rate-limited (429/503).** "
                    "Please wait a few seconds and retry, or add an `OPENROUTER_API_KEY` "
                    f"in `.env` for automatic fallback. (Details: {err_detail})"
                ),
                citations=[],
                retrieved_chunks=retrieved,
                retrieved_count=len(retrieved),
                model_used=f"Gemini ({self.settings.gemini_model})",
                error="rate_limit",
            )

        citations = _extract_citations(answer_text, retrieved)
        return RAGResponse(
            answer=answer_text,
            citations=citations,
            retrieved_chunks=retrieved,
            retrieved_count=len(retrieved),
            model_used=model_used,
        )
