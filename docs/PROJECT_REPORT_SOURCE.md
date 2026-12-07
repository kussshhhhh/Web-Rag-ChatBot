# Web-to-RAG AI Chatbot: Automated Website & Document Question-Answering with Grounded Citations

**Academic Project Report Source Document (B.Tech CSE — 7th Semester Major Project)**

---

## Title Page Details

- **Project Title:** Web-to-RAG AI Chatbot: Domain-Restricted Web Crawling and Retrieval-Augmented Generation with Page-Level Citations
- **Degree & Branch:** Bachelor of Technology (B.Tech) in Computer Science & Engineering
- **Semester:** 7th Semester (Major Project — Phase I / Final Report)
- **Domain:** Natural Language Processing (NLP), Information Retrieval, Large Language Models (LLMs), Web Engineering
- **Submitted By:** `[Student Name(s) & Roll Number(s)]`
- **Under the Guidance of:** `[Faculty Guide Name & Designation]`
- **Department & Institution:** Department of Computer Science & Engineering, `[College / University Name]`
- **Academic Year:** `2026–2027`

---

## Abstract

Public institutional websites—such as university portals, municipal portals, and technical documentation hubs—host critical information scattered across dozens of interconnected HTML pages and downloadable documents (`.pdf`, `.docx`, `.txt`). Conventional keyword search bars fail to synthesize direct answers across multi-format files, whereas standalone Large Language Models (LLMs) suffer from knowledge cutoffs, domain blindness, and factual hallucinations. This project presents a **Web-to-RAG (Retrieval-Augmented Generation) AI Chatbot** that bridges live web acquisition with grounded LLM synthesis using an entirely local, zero-cost embedding and vector-storage pipeline.

Given any public root URL, a domain-restricted Breadth-First Search (BFS) crawler (`WebCrawler` in `crawler.py`) discovers internal HTML pages and linked documents within configurable depth and volume bounds. Specialized extractors (`document_parser.py`) strip HTML boilerplate and parse PDFs page-by-page using PyMuPDF (`fitz`) to preserve exact 1-indexed page numbers alongside DOCX tables and plain-text files. Extracted `DocumentRecord` items are split into overlapping boundary-aware chunks (`chunk_text` in `vector_store.py`), assigned deterministic SHA-256 identifiers (`make_chunk_id`) for idempotent re-indexing, embedded locally via `all-MiniLM-L6-v2`, and persisted in ChromaDB using cosine similarity. During inference (`rag_engine.py`), top-$k$ retrieved chunks are injected into a strict grounding prompt executed through the official Google Gen AI SDK (`google-genai`), enforcing inline `[1]`, `[2]` citations, clickable source URLs, exact PDF page references, and an explicit anti-hallucination fallback when evidence is absent.

*(Word count: ~225 words)*

---

## 1. Introduction

### 1.1 Background
Organizations publish regulations, academic calendars, admission criteria, syllabi, and operational policies across sprawling web hierarchies. While HTML pages summarize announcements, authoritative rules frequently reside inside linked PDF handbooks, DOCX circulars, and TXT notices. Users seeking specific answers—such as minimum attendance thresholds or examination guidelines—must manually navigate nested menus, download multiple attachments, and scan scores of pages.

### 1.2 Problem Statement
Existing website search experiences suffer from three core limitations:
1. **Fragmented Multi-Format Content:** Standard site search often ignores text inside linked PDF or Word documents, or returns a list of raw file links rather than a direct answer.
2. **Lexical Mismatch:** Keyword search fails when user phrasing (e.g., *"minimum attendance to sit in exams"*) differs from document wording (e.g., *"75% mandatory class participation"*).
3. **LLM Hallucination & Staleness:** Asking a general-purpose LLM about a specific institution produces outdated, generic, or fabricated policies with no verifiable source attribution.

### 1.3 Objectives
The project aims to design, implement, and verify an end-to-end Web-to-RAG system that:
- Crawls any public website strictly within its root domain using a polite BFS strategy.
- Extracts clean text from HTML, PDF, DOCX, and TXT sources while preserving URL, document type, title, and PDF page-number metadata.
- Chunks and embeds text locally using `sentence-transformers` (`all-MiniLM-L6-v2`) and stores vectors persistently in `ChromaDB` without paid embedding APIs.
- Answers user queries via Google Gemini (`google-genai`) grounded strictly in retrieved context, displaying inline citations, clickable links, PDF page numbers, and raw similarity scores.

### 1.4 Scope & Real-World Motivation
The system is designed for single-domain public websites and static document repositories (e.g., university portals, government notices, open-source documentation). By combining local vector indexing with free-tier Gemini generation and an interactive Streamlit UI, students, administrators, and researchers gain an auditable, domain-specific assistant deployable on standard laptop hardware.

---

## 2. Literature Review: Existing vs. Proposed System

Traditional information access relies on manual browsing, inverted-index keyword search, or ungrounded LLM prompting. Lewis et al. (2020) introduced Retrieval-Augmented Generation (RAG) to condition sequence-to-sequence language models on dense non-parametric memory retrieved from a corpus, significantly reducing factual fabrication. Building on Sentence-BERT bi-encoders (Reimers & Gurevych, 2019), semantic vector retrieval maps queries and document passages into a shared metric space where cosine similarity captures conceptual relevance rather than exact lexical overlap.

### Comparison Matrix

| Evaluation Criterion | (a) Manual Website Search | (b) Standard Keyword Search | (c) Generic LLM (No RAG) | (d) Proposed Web-to-RAG System |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-format Coverage (HTML + PDF/DOCX/TXT)** | Manual download & reading required | Usually indexes HTML only; weak on PDFs | Cannot read live private/niche site attachments | Unified extraction across HTML, PDF, DOCX, TXT |
| **Semantic Understanding** | Human effort only | Lexical/exact term matching only | High fluency, but lacks target site data | Dense `all-MiniLM-L6-v2` semantic embeddings |
| **Hallucination Risk** | None (direct reading) | Low (returns matching links) | High (fabricates plausible-sounding policies) | Mitigated via strict context-only prompt & refusal guardrail |
| **Source & Page Citation** | Manual tracking | Page-level link only; no PDF page pinpointing | Usually absent or fabricated URLs | Clickable URL + exact 1-indexed PDF page number (`[1]`) |
| **Freshness / Adaptability** | Always live | Requires server-side re-crawl | Frozen at pre-training cutoff | On-demand URL re-indexing in seconds |
| **Cost & Privacy** | Free | Infrastructure-dependent | API-dependent; no local index | 100% local embeddings & ChromaDB storage; free-tier LLM |

---

## 3. System Architecture & Design

The system follows a modular five-layer architecture separating configuration (`config.py`), acquisition (`crawler.py`), extraction (`document_parser.py`), vector indexing (`vector_store.py`), grounded synthesis (`rag_engine.py`), and presentation (`app.py`).

### 3.1 End-to-End Pipeline Flowchart

```mermaid
flowchart TD
    U["User Enters Website URL"] --> C["WebCrawler (crawler.py)<br/>Domain-Restricted BFS"]
    C -->|"Internal HTML Pages"| HP["parse_html()<br/>Strip boilerplate &lt;nav&gt;, &lt;script&gt;, &lt;footer&gt;"]
    C -->|"Linked .pdf / .docx / .txt"| DP["parse_document_url()<br/>PyMuPDF (page #), python-docx, UTF-8"]
    HP --> DR["Standardized DocumentRecord List"]
    DP --> DR
    DR --> CH["chunk_text() (vector_store.py)<br/>800 chars, 150 overlap + SHA-256 IDs"]
    CH --> EM["SentenceTransformer<br/>all-MiniLM-L6-v2 (Local)"]
    EM --> DB[("ChromaDB Persistent Store<br/>./chroma_db (Cosine Space)")]

    Q["User Natural-Language Query"] --> QE["Embed Query (all-MiniLM-L6-v2)"]
    QE --> DB
    DB -->|"Top-K Chunks + Similarity Scores"| PR["build_grounded_prompt()<br/>Strict Context & Citation Rules"]
    PR --> LLM["Google Gemini API<br/>google-genai Client"]
    LLM --> OUT["Answer + Clickable Citations<br/>+ PDF Page Numbers + Context Inspector"]
```

### 3.2 Data Flow Diagrams (DFD)

#### DFD Level 0 (Context Diagram)

```mermaid
flowchart LR
    User(("User")) -->|"Target URL & Questions"| Sys["Web-to-RAG AI Chatbot System"]
    Web(("Public Website & Docs")) -->|"HTML, PDF, DOCX, TXT"| Sys
    Sys -->|"Grounded Prompt"| Gemini(("Google Gemini API"))
    Gemini -->|"Cited Answer"| Sys
    Sys -->|"Answer, Citations & Context Scores"| User
```

#### DFD Level 1 (Process Decomposition)

```mermaid
flowchart TD
    User(("User")) -->|"1. Submit URL & Crawl Limits"| P1["1.0 BFS Crawl & Link Discovery"]
    Web(("Target Domain")) -->|"HTTP Responses"| P1
    P1 -->|"HTML & Doc URLs"| P2["2.0 Multi-Format Document Extraction"]
    P2 -->|"DocumentRecords"| P3["3.0 Chunking & Local Vector Indexing"]
    P3 -->|"Embeddings + Metadata"| D1[("D1: ChromaDB ./chroma_db")]

    User -->|"2. Submit Query & Top-K"| P4["4.0 Semantic Retrieval"]
    D1 -->|"Top-K Chunks & Cosine Scores"| P4
    P4 -->|"Ranked Contexts"| P5["5.0 Grounded LLM Synthesis"]
    P5 <-->|"Prompt / Response"| Gemini(("Google Gemini API"))
    P5 -->|"Answer + Citations + Excerpts"| User
```

### 3.3 Sequence Diagrams

#### Flow A: Crawl & Index Pipeline

```mermaid
sequenceDiagram
    actor User
    participant UI as app.py (Streamlit)
    participant Crawler as WebCrawler
    participant Parser as document_parser
    participant Store as VectorStore (ChromaDB)

    User->>UI: Enter URL + Click "Index Website"
    UI->>Crawler: crawl(url, progress_callback)
    loop BFS Queue (depth <= max_depth, pages < max_pages)
        Crawler->>Crawler: HTTP GET & same-domain link extraction
        Crawler-->>UI: progress_callback(message, pages, docs)
    end
    Crawler-->>UI: CrawlResult(html_pages, document_links, stats)
    loop Each HTML Page
        UI->>Parser: parse_html(url, html)
        Parser-->>UI: [DocumentRecord(doc_type="html")]
    end
    loop Each PDF / DOCX / TXT Link
        UI->>Parser: parse_document_url(url, doc_type)
        Parser-->>UI: [DocumentRecord(page_number=1..N)]
    end
    UI->>Store: index_documents(records)
    Store->>Store: chunk_text() + SHA-256 IDs + MiniLM embeddings
    Store->>Store: collection.upsert()
    Store-->>UI: {records_processed, chunks_indexed}
    UI-->>User: Updated Knowledge Base Summary Card
```

#### Flow B: Query, Retrieve & Generate Pipeline

```mermaid
sequenceDiagram
    actor User
    participant UI as app.py (Streamlit)
    participant RAG as RAGEngine
    participant Store as VectorStore (ChromaDB)
    participant Gemini as google.genai.Client

    User->>UI: Submit question (chat_input / example button)
    UI->>RAG: answer_question(question, top_k)
    RAG->>Store: search(question, top_k)
    Store->>Store: Embed query + Cosine HNSW query
    Store-->>RAG: list[RetrievedChunk] with scores
    alt Empty index or no chunks
        RAG-->>UI: "I could not find this information in the indexed website content."
    else Chunks retrieved
        RAG->>RAG: build_grounded_prompt(question, chunks)
        RAG->>Gemini: models.generate_content(model, contents)
        Gemini-->>RAG: Grounded answer with [1], [2] markers
        RAG->>RAG: _extract_citations(answer, chunks)
        RAG-->>UI: RAGResponse(answer, citations, retrieved_chunks)
    end
    UI-->>User: Render answer + Sources Cited + Context & Scores Accordion
```

---

## 4. Methodology & Core Algorithms

### 4.1 Domain-Restricted BFS Crawling (`crawler.py`)
Starting from `normalize_url(start_url)`, the crawler initializes a FIFO queue (`collections.deque`) and a `visited` set. URLs are stripped of `#fragment` anchors, checked against `is_same_domain(url, base_domain)`, and classified (`classify_url`) to skip media/assets (`.jpg`, `.png`, `.mp4`, `.css`, `.js`, `mailto:`, `tel:`) while separating `.pdf`, `.docx`, and `.txt` links from HTML pages.

```text
ALGORITHM DomainRestrictedBFS(start_url, max_pages, max_docs, max_depth):
  root <- normalize_url(start_url)
  base_domain <- urlparse(root).netloc
  queue <- [(root, 0)]
  visited <- {root}
  html_pages <- []
  doc_links <- []

  WHILE queue is not empty AND |html_pages| < max_pages:
    (url, depth) <- queue.popleft()
    IF classify_url(url) IN {pdf, docx, txt}:
      IF |doc_links| < max_docs: add url to doc_links
      CONTINUE
    response <- HTTP_GET(url)
    IF error OR NOT is_same_domain(response.final_url, base_domain): CONTINUE
    IF Content-Type is PDF/DOCX/TXT: add to doc_links; CONTINUE
    IF Content-Type is HTML:
      append CrawledPage(url, response.text, depth) to html_pages
      IF depth < max_depth:
        FOR each <a href> in response.text:
          child <- normalize_url(urljoin(url, href))
          IF is_same_domain(child, base_domain) AND child NOT IN visited:
            visited.add(child)
            queue.append((child, depth + 1))
  RETURN CrawlResult(html_pages, doc_links)
```

### 4.2 Overlapping Boundary-Aware Text Chunking (`vector_store.py`)
Long texts are partitioned by `chunk_text(text, chunk_size=800, chunk_overlap=150)`. Rather than slicing mid-sentence, the algorithm scans the trailing 35% of the window for paragraph (`\n\n`), line (`\n`), sentence (`. `, `? `, `! `), or word (` `) boundaries, then rewinds the next start offset by `chunk_overlap` characters to preserve cross-boundary context. Deterministic chunk IDs are computed via `make_chunk_id`:

$$\text{chunk\_id} = \text{SHA-256}\big(\text{source\_url} \;\|\; \text{"::"} \;\|\; \text{page\_number} \;\|\; \text{"::"} \;\|\; \text{chunk\_index}\big)$$

### 4.3 Vector Embedding & Cosine Similarity Search (`vector_store.py`)
Each chunk is mapped to a 384-dimensional dense vector $\mathbf{v} \in \mathbb{R}^{384}$ using `SentenceTransformer("all-MiniLM-L6-v2")` with L2 normalization (`normalize_embeddings=True`). ChromaDB indexes vectors in an HNSW graph configured with `hnsw:space = "cosine"`. Given a query vector $\mathbf{q}$ and document vector $\mathbf{d}$, cosine similarity is:

$$\text{CosineSimilarity}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\| \, \|\mathbf{d}\|}$$

ChromaDB returns cosine distance $D_{\text{cos}} = 1 - \text{CosineSimilarity}(\mathbf{q}, \mathbf{d})$, which `VectorStore.search()` converts back to a bounded similarity score $S = \max(0.0, \min(1.0, 1.0 - D_{\text{cos}}))$.

### 4.4 Grounded Prompting & Citation Mapping (`rag_engine.py`)
`build_grounded_prompt()` formats retrieved chunks as numbered excerpts `[1]`, `[2]`, ..., `[k]` with title, document type, page number, and URL. The LLM is instructed to rely solely on those excerpts, cite claims inline with `[n]`, and output the exact guardrail string `"I could not find this information in the indexed website content."` if evidence is insufficient. `_extract_citations()` parses inline `[n]` references via regex and deduplicates `(source_url, page_number)` pairs into structured `Citation` objects.

---

## 5. Technology Stack & Component Justification

| Component | Selected Tool / Library | Justification Over Alternatives |
| :--- | :--- | :--- |
| **Web Crawling & Parsing** | `requests` + `BeautifulSoup4` + `lxml` | Lightweight, deterministic, fast C-backed `lxml` HTML parsing without the heavy browser runtime of Selenium/Playwright for static/SSR sites. |
| **PDF Extraction** | `PyMuPDF` (`fitz`) | High-speed C-backed extraction with reliable page-by-page iteration (`page_number`) and cleaner layout text than `PyPDF2` / `pypdf`. |
| **DOCX Extraction** | `python-docx` | Official Python library capable of extracting both paragraphs and structured table cells cleanly. |
| **Local Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | 100% free, offline 384-dim embeddings (~80 MB model), zero API quota consumption, strong semantic benchmark performance. |
| **Vector Database** | `ChromaDB` (`PersistentClient`) | Embedded file-backed persistence (`./chroma_db`), native cosine HNSW indexing, zero external server/Docker setup compared to Pinecone or Weaviate. |
| **LLM SDK & Model** | `google-genai` (`gemini-4-hydrogen`) | Official modern Google Gen AI SDK (`from google import genai`), replacing the deprecated `google-generativeai` library, with free-tier alternatives (`gemini-3.8-flash`, `gemini-3.5-flash-lite`). |
| **Frontend UI** | `Streamlit` | Rapid Python-native interactive chat UI (`st.chat_message`, `st.session_state`, live progress bars) ideal for ML/RAG demos. |
| **Testing** | `pytest` | Industry-standard Python testing framework supporting clean fixtures (`tmp_path`) and mocking (`unittest.mock`). |

---

## 6. Implementation Details

| File | Key Classes / Functions | Responsibility |
| :--- | :--- | :--- |
| `config.py` | `Settings`, `get_settings()`, constants | Loads `.env` (`GEMINI_API_KEY`, `GEMINI_MODEL`), centralizes chunking, crawl caps, timeouts, and ChromaDB paths. |
| `crawler.py` | `WebCrawler`, `CrawlResult`, `CrawledPage`, `DiscoveredDoc`, `CrawlStats`, `normalize_url()`, `is_same_domain()`, `classify_url()` | Domain-restricted BFS traversal, URL normalization, asset filtering, MIME-type checks, and progress callbacks. |
| `document_parser.py` | `DocumentRecord`, `parse_html()`, `parse_pdf_bytes()`, `parse_docx_bytes()`, `parse_txt_bytes()`, `download_bytes()`, `parse_document_url()` | Multi-format text extraction, HTML boilerplate removal, 15 MB download cap, and 1-indexed PDF page tracking. |
| `vector_store.py` | `VectorStore`, `RetrievedChunk`, `chunk_text()`, `make_chunk_id()` | Boundary-aware overlapping chunking, deterministic SHA-256 IDs, local MiniLM embedding, ChromaDB upsert/search/stats/clear. |
| `rag_engine.py` | `RAGEngine`, `RAGResponse`, `Citation`, `build_grounded_prompt()`, `_extract_citations()` | Semantic retrieval, strict anti-hallucination prompt construction, `google.genai.Client` invocation, citation parsing, and error handling. |
| `app.py` | `main()`, `get_vector_store()`, `_run_indexing_pipeline()`, `_handle_user_query()`, `_render_assistant_extras()` | Streamlit sidebar controls, live indexing progress bar, knowledge-base summary card, persistent chat, clickable citations, and context/score accordion. |
| `tests/test_pipeline.py` | 9 unit & smoke test functions, `_DeterministicFakeEmbedder` | Automated verification of HTML/PDF/DOCX/TXT parsing, chunk overlap, deterministic re-indexing, ChromaDB cosine search, BFS crawler, and RAG guardrails. |

---

## 7. Testing & Evaluation Plan

### 7.1 Automated `pytest` Suite Summary
All 9 automated unit and smoke tests in `tests/test_pipeline.py` were executed inside `venv` and passed (`9 passed` in `10.96s`):
- `test_parse_html_strips_boilerplate_and_extracts_title` — Verified `<script>`, `<style>`, `<nav>`, `<header>`, `<footer>`, `<aside>`, and `<noscript>` removal and `<title>` extraction.
- `test_parse_pdf_bytes_preserves_page_numbers_and_skips_blank_pages` — Verified 1-indexed page numbers and skipping of empty/scanned pages using in-memory PyMuPDF documents.
- `test_parse_docx_bytes_extracts_paragraphs_and_tables` — Verified paragraph and table cell extraction.
- `test_parse_txt_bytes_handles_utf8_and_fallback` — Verified UTF-8 and Latin-1 fallback decoding.
- `test_chunk_text_respects_size_and_overlap` — Verified chunk lengths and overlapping boundary continuity.
- `test_deterministic_chunk_ids_and_chromadb_search` — Verified SHA-256 deduplication on re-indexing, ChromaDB persistence, cosine similarity search, metadata retrieval, and `clear_index()`.
- `test_crawler_url_helpers_and_domain_restriction` — Verified fragment stripping, same-domain checks, and extension classification.
- `test_bfs_crawler_collects_internal_pages_and_docs` — Verified mocked multi-page BFS crawling, external link rejection, and `.pdf`/`.docx` discovery.
- `test_rag_engine_empty_index_and_grounded_citations` — Verified empty-index refusal guardrail, grounded PDF citation with page number, HTTP 429 rate-limit handling, and missing-API-key handling.

Additionally, Streamlit headless startup (`streamlit run app.py --server.headless true`) was verified via HTTP `200 ok` on `/_stcore/health`.

### 7.2 Functional Test Cases

| Test ID | Scenario | Input / Action | Expected Output | Status |
| :--- | :--- | :--- | :--- | :--- |
| **TC-01** | HTML Page Q&A | Index site HTML page & ask factual question from page body | Concise answer citing HTML page URL with `[1]` | `[INSERT AFTER LIVE DEMO]` |
| **TC-02** | PDF Exact Page Citation | Index multi-page PDF & ask rule located on Page 4 | Answer cites `Document.pdf — Page 4` with clickable URL | Verified in unit test (`test_rag_engine_empty_index_and_grounded_citations`) + `[INSERT AFTER LIVE DEMO]` |
| **TC-03** | DOCX Table & Text Parsing | Index `.docx` with regulations table & query a table row | Answer accurately reflects extracted table values | Verified in parser test (`test_parse_docx_bytes_extracts_paragraphs_and_tables`) |
| **TC-04** | Out-of-Scope Anti-Hallucination | Ask `"Who won the 2022 World Cup?"` against university index | Exact response: `"I could not find this information in the indexed website content."` | Verified for empty index; `[INSERT AFTER LIVE DEMO]` for populated index |
| **TC-05** | Invalid / Unreachable URL | Enter `not-a-valid-url` or unreachable host in sidebar | Graceful error/warning without crashing Streamlit | `[INSERT AFTER LIVE DEMO]` |
| **TC-06** | Duplicate Re-Indexing | Click **Index Website** twice on the same URL | Total chunk count remains identical (SHA-256 upsert) | Verified (`test_deterministic_chunk_ids_and_chromadb_search`) |
| **TC-07** | Missing API Key / HTTP 429 | Query with placeholder key or mocked 429 quota error | Clear user-friendly error message without traceback | Verified (`test_rag_engine_empty_index_and_grounded_citations`) |
| **TC-08** | Clear Knowledge Base | Click **Clear Knowledge Base** in sidebar | Chunk/page/doc metrics reset to `0` and chat clears | Verified (`store.clear_index()`) + `[INSERT AFTER LIVE DEMO]` |

### 7.3 Live Performance Metrics (To Be Recorded During Demo)

| Metric | Target Website | Measured Value |
| :--- | :--- | :--- |
| **Total Crawl & Parse Time** | `[INSERT AFTER LIVE DEMO]` | `[INSERT AFTER LIVE DEMO]` seconds |
| **HTML Pages / Docs Indexed** | `[INSERT AFTER LIVE DEMO]` | `[INSERT AFTER LIVE DEMO]` pages / `[INSERT AFTER LIVE DEMO]` docs |
| **Total Vector Chunks Stored** | `[INSERT AFTER LIVE DEMO]` | `[INSERT AFTER LIVE DEMO]` chunks |
| **Average End-to-End Query Latency** | `[INSERT AFTER LIVE DEMO]` | `[INSERT AFTER LIVE DEMO]` seconds |

---

## 8. Challenges, Limitations & Future Scope

### Current Limitations
- **Scanned Image-Only PDFs:** PyMuPDF extracts embedded text layers; image-only scans yield empty strings and are skipped.
- **JavaScript-Rendered SPAs:** Client-side React/Angular portals that populate DOM content dynamically after initial HTTP GET require a headless browser rather than `requests`.
- **Single-Query Dense Retrieval:** Pure dense vector similarity can occasionally miss exact rare identifiers (e.g., course codes like `CS701`).

### Future Enhancements
1. **OCR Integration:** Integrate `pytesseract` / Tesseract OCR fallback when `page.get_text("text")` returns empty on scanned PDFs.
2. **Headless Browser Support:** Add optional Playwright rendering for JavaScript-heavy single-page applications.
3. **Hybrid Search & Reranking:** Combine BM25 lexical scoring with dense cosine retrieval (Reciprocal Rank Fusion) and cross-encoder reranking (`ms-marco-MiniLM`).
4. **Multi-User Workspace Isolation:** Add user authentication and per-session ChromaDB collections for multi-tenant deployment.

---

## 9. Conclusion & References

This project demonstrates a practical, transparent, and cost-effective Web-to-RAG AI Chatbot tailored for institutional knowledge discovery. By uniting domain-restricted BFS crawling, page-aware multi-format parsing, deterministic chunk indexing with local `all-MiniLM-L6-v2` embeddings in ChromaDB, and strict citation-enforced Gemini synthesis, the system delivers verifiable answers with exact source URLs and PDF page numbers while eliminating ungrounded hallucinations.

### References (IEEE Format)
1. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 9459–9474, 2020.
2. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, pp. 3982–3992, 2019.
3. ChromaDB Team, "Chroma: The AI-Native Open-Source Embedding Database," Documentation, 2025. [Online]. Available: https://docs.trychroma.com/
4. Artifex Software, "PyMuPDF (`fitz`) Documentation — High Performance Python Bindings for MuPDF," 2025. [Online]. Available: https://pymupdf.readthedocs.io/
5. Google DeepMind / Google AI, "Google Gen AI Python SDK (`google-genai`) & Gemini API Documentation," 2026. [Online]. Available: https://ai.google.dev/
