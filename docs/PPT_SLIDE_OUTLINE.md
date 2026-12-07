# Web-to-RAG AI Chatbot — 15-Slide Presentation Outline

A ready-to-build 15-slide deck outline for your 7th-Semester B.Tech CSE Major Project presentation.

---

### Slide 1: Title Slide
- **Slide Title:** Web-to-RAG AI Chatbot: Domain-Restricted Crawling & Grounded Document Q&A
- **Bullet Points:**
  - 7th-Semester B.Tech Computer Science & Engineering Major Project
  - Live Website + Multi-Format Document Indexing (HTML, PDF, DOCX, TXT)
  - Zero-Cost Local Embeddings (`all-MiniLM-L6-v2` + ChromaDB) & Google Gemini (`google-genai`)
  - Presented by: `[Your Name & Roll No.]` | Guide: `[Guide Name]`
- **Visual / Diagram Suggestion:** Clean title banner with project architecture icons (Globe → PDF/DOCX → Vector DB → Chatbot).
- **Speaker Notes:** Good morning, respected panel members. Today I will present our 7th-semester major project, the Web-to-RAG AI Chatbot, which transforms any public website and its linked documents into an accurate, citation-backed conversational assistant.

---

### Slide 2: Problem Statement
- **Slide Title:** The Problem with Institutional Information Discovery
- **Bullet Points:**
  - Important policies live inside nested HTML pages and dozens of linked PDF/DOCX attachments
  - Traditional site search relies on exact keywords and rarely indexes inside downloadable PDFs
  - Generic LLMs have no access to private/niche institutional portals and hallucinate outdated rules
  - Users need direct answers with verifiable links and exact PDF page numbers
- **Visual / Diagram Suggestion:** Split graphic showing a frustrated user digging through nested folders/PDFs vs. a clean cited chat answer.
- **Speaker Notes:** Anyone searching a university website for something simple like minimum attendance rules often ends up downloading multiple PDF handbooks and reading dozens of pages manually. Keyword search misses synonyms, and generic chatbots guess or hallucinate policies without citing real sources.

---

### Slide 3: Motivation
- **Slide Title:** Real-World Motivation & Impact
- **Bullet Points:**
  - **Students & Applicants:** Instant answers on attendance, exam rules, fees, and syllabi
  - **Developers & Researchers:** Rapid Q&A across public technical docs and whitepapers
  - **Trust & Auditability:** Every claim is traceable to an exact URL and page number
  - **Zero Embedding Cost:** Runs completely locally using open-source SentenceTransformers and ChromaDB
- **Visual / Diagram Suggestion:** Four icon cards highlighting Students, Researchers, Auditability, and Zero-Cost Local Vector Storage.
- **Speaker Notes:** Our motivation was to build an assistant that is both trustworthy and practical for real institutional portals. By running embeddings and vector storage locally, the system stays free to index and easy to audit.

---

### Slide 4: Existing vs. Proposed System
- **Slide Title:** Existing Approaches vs. Proposed Web-to-RAG System
- **Bullet Points:**
  - **Manual Browsing:** Accurate but slow across multi-page PDFs and nested links
  - **Keyword Search:** Lexical matching only; misses semantic phrasing and PDF page precision
  - **Generic LLM (No RAG):** Fluent text, but prone to hallucinations and stale knowledge
  - **Proposed Web-to-RAG:** Live domain crawl + multi-format parsing + grounded citations
- **Visual / Diagram Suggestion:** Compact 4-column comparison table (Manual, Keyword, Generic LLM, Web-to-RAG) using checkmarks and crosses.
- **Speaker Notes:** Unlike keyword search or ungrounded LLMs, our Web-to-RAG pipeline combines semantic vector retrieval with strict prompt grounding. This gives us natural-language understanding without sacrificing factual traceability.

---

### Slide 5: Project Objectives
- **Slide Title:** Key Objectives
- **Bullet Points:**
  - Crawl any public URL strictly within its root domain using polite Breadth-First Search
  - Extract clean text from HTML, PDF (with 1-indexed page numbers), DOCX, and TXT
  - Store deduplicated overlapping chunks locally in ChromaDB with cosine similarity
  - Enforce inline `[1]`, `[2]` citations and an explicit anti-hallucination refusal fallback
- **Visual / Diagram Suggestion:** Numbered 4-step objective roadmap (Crawl → Parse → Embed/Store → Grounded Answer).
- **Speaker Notes:** We defined four concrete engineering objectives: controlled same-domain crawling, page-aware multi-format parsing, persistent idempotent vector indexing, and strict citation-grounded generation.

---

### Slide 6: High-Level System Architecture
- **Slide Title:** End-to-End System Architecture
- **Bullet Points:**
  - **Acquisition (`crawler.py`):** Domain-restricted BFS crawler with configurable caps
  - **Extraction (`document_parser.py`):** HTML cleaner + PyMuPDF, python-docx, UTF-8 decoders
  - **Vector Store (`vector_store.py`):** Boundary-aware chunker + `all-MiniLM-L6-v2` + ChromaDB
  - **RAG & UI (`rag_engine.py`, `app.py`):** Grounded Gemini synthesis + Streamlit chat UI
- **Visual / Diagram Suggestion:** Full Mermaid architecture diagram from `docs/PROJECT_REPORT_SOURCE.md` Section 3.1.
- **Speaker Notes:** The codebase follows a clean modular separation across six Python files. Data flows from the BFS crawler into standardized `DocumentRecord` objects, gets chunked and embedded locally into ChromaDB, and is finally queried by the RAG engine for Streamlit display.

---

### Slide 7: Crawling & Multi-Format Parsing Pipeline
- **Slide Title:** Domain-Restricted Crawling & Document Parsing
- **Bullet Points:**
  - **BFS Crawler (`WebCrawler`):** Respects `max_pages`, `max_docs`, `max_depth`, and 10s timeout
  - **URL Hygiene:** Strips `#fragments`, enforces same domain, skips images/CSS/JS/`mailto:`
  - **HTML Cleaner (`parse_html`):** Removes `<script>`, `<style>`, `<nav>`, `<footer>`, `<header>`, `<aside>`
  - **PDF/DOCX/TXT (`fitz`, `python-docx`):** Tracks 1-indexed PDF `page_number`; skips blank/scanned pages
- **Visual / Diagram Suggestion:** Two-column flow: Left = BFS Queue & URL Filter; Right = 4 format extractors converging into `DocumentRecord`.
- **Speaker Notes:** In `crawler.py`, Breadth-First Search ensures broad coverage within depth bounds while filtering out non-content assets. For PDFs, `document_parser.py` uses PyMuPDF to extract each page individually so exact page numbers survive all the way to the final citation.

---

### Slide 8: Overlapping Chunking & Vector Database
- **Slide Title:** Smart Chunking, Embeddings & ChromaDB Storage
- **Bullet Points:**
  - **Boundary-Aware Chunker (`chunk_text`):** 800-character chunks with 150-character overlap
  - **Idempotent IDs (`make_chunk_id`):** SHA-256 of `url + page_number + chunk_index` prevents duplicates
  - **Local Embeddings:** 384-dimensional vectors from `all-MiniLM-L6-v2`
  - **Cosine HNSW Search:** Persistent `./chroma_db` returns top-$k$ chunks with similarity scores
- **Visual / Diagram Suggestion:** Visual diagram showing two overlapping text windows (150-char overlap) + cosine similarity formula $\frac{\mathbf{q}\cdot\mathbf{d}}{\|\mathbf{q}\|\|\mathbf{d}\|}$.
- **Speaker Notes:** Splitting documents at arbitrary character limits can sever sentences in half, so `chunk_text` snaps to paragraph or sentence boundaries and keeps a 150-character overlap. Deterministic SHA-256 IDs guarantee that re-indexing the same site updates cleanly without duplicate chunks.

---

### Slide 9: Grounded RAG Engine & Citation Mapping
- **Slide Title:** Grounded Prompting & Anti-Hallucination Guardrail
- **Bullet Points:**
  - Retrieves top-$k$ chunks (`3–8` configurable) with normalized cosine similarity scores
  - Injects numbered excerpts `[1]..[k]` into `build_grounded_prompt()`
  - Instructs Gemini (`google-genai`) to cite every claim inline using `[1]`, `[2]`
  - Returns *"I could not find this information in the indexed website content."* when unsupported
- **Visual / Diagram Suggestion:** Prompt-to-Response box showing `[1] Academic_Regulations.pdf (Page 4)` mapped directly to inline `[1]` in the answer.
- **Speaker Notes:** To eliminate hallucinations, `rag_engine.py` forbids the model from using external knowledge. If the ChromaDB search returns empty or the context lacks the answer, the system outputs a fixed refusal message instead of guessing.

---

### Slide 10: Technology Stack
- **Slide Title:** Technology Stack & Tooling Choices
- **Bullet Points:**
  - **Backend & Scraping:** Python 3.10+, `requests`, `BeautifulSoup4`, `lxml`
  - **Document Parsing:** `PyMuPDF` (`fitz`), `python-docx`
  - **Embeddings & Vector DB:** `sentence-transformers` (`all-MiniLM-L6-v2`), `ChromaDB`
  - **LLM, UI & Testing:** `google-genai` (`gemini-4-hydrogen`), `Streamlit`, `pytest`
- **Visual / Diagram Suggestion:** Clean 2×2 technology grid with logos/names and one-line rationale per box.
- **Speaker Notes:** Every library was chosen for reliability and zero infrastructure overhead. We used the official `google-genai` SDK rather than deprecated packages, PyMuPDF for fast page-level PDF extraction, and ChromaDB for embedded disk persistence.

---

### Slide 11: Live Application UI Walkthrough
- **Slide Title:** Interactive Streamlit User Interface
- **Bullet Points:**
  - **Sidebar Controls:** URL input, sliders for Max Pages, Max Docs, Depth, and Top-K
  - **Live Progress & Inventory:** Real-time indexing bar and Knowledge Base summary card
  - **Chat & Example Prompts:** Persistent session history with one-click demo questions
  - **Transparency Accordion:** Clickable **Sources Cited** + **Retrieved Context & Similarity Scores**
- **Visual / Diagram Suggestion:** `[INSERT SCREENSHOT OF STREAMLIT UI SHOWING SIDEBAR + CITED CHAT RESPONSE + EXPANDED CONTEXT ACCORDION]`.
- **Speaker Notes:** In our Streamlit interface, the user can adjust crawl depth and top-$k$ retrieval live in the sidebar. Beneath every answer, we display clickable source links with PDF page numbers plus an expandable inspector showing the exact retrieved chunks and cosine scores.

---

### Slide 12: Testing & Verification Results
- **Slide Title:** Automated Testing & Functional Evaluation
- **Bullet Points:**
  - **Automated `pytest` Suite:** `9/9` unit and smoke tests passing in `tests/test_pipeline.py`
  - **Verified Parsers:** HTML boilerplate stripping, multi-page PDF tracking, DOCX tables, TXT fallback
  - **Verified Vector & RAG Logic:** Deterministic re-indexing, cosine retrieval, 429 & missing-key handling
  - **Live Demo Metrics:** `[INSERT LIVE CRAWL TIME, CHUNK COUNT & QUERY LATENCY]`
- **Visual / Diagram Suggestion:** Summary badge (`pytest: 9 passed`) alongside a compact Functional Test Case table (`TC-01` to `TC-08`).
- **Speaker Notes:** We validated every pipeline stage using an automated `pytest` suite covering document parsing, overlapping chunking, deterministic ChromaDB upserts, mocked BFS crawling, and RAG anti-hallucination guardrails. All 9 tests pass cleanly, and the Streamlit server boots without errors.

---

### Slide 13: Limitations & Future Scope
- **Slide Title:** Current Limitations & Future Enhancements
- **Bullet Points:**
  - **OCR for Scanned PDFs:** Add Tesseract OCR fallback for image-only scanned documents
  - **JavaScript SPAs:** Integrate Playwright headless rendering for dynamic React/Angular portals
  - **Hybrid Search & Reranking:** Combine BM25 keyword scores with dense vectors + cross-encoder reranker
  - **Multi-User Isolation:** Per-user authentication and isolated ChromaDB collections
- **Visual / Diagram Suggestion:** Two-column layout: Left = Current Boundaries; Right = Future Roadmap arrows.
- **Speaker Notes:** Currently, image-only PDFs without an embedded text layer are skipped, and purely client-side JavaScript portals require headless rendering. Adding Tesseract OCR, Playwright, and hybrid BM25-plus-dense reranking are clear next steps.

---

### Slide 14: Conclusion
- **Slide Title:** Conclusion
- **Bullet Points:**
  - Delivered a modular, end-to-end **Web-to-RAG AI Chatbot** with clean Python architecture
  - Successfully bridges live website crawling, PDF/DOCX extraction, local vector search, and Gemini
  - Achieves verifiable, page-cited answers while preventing ungrounded hallucinations
  - Ready for institutional deployment on university portals and documentation sites
- **Visual / Diagram Suggestion:** Key achievement summary metrics (`4` file formats supported, `384`-dim local embeddings, `9/9` automated tests passed).
- **Speaker Notes:** In summary, our Web-to-RAG AI Chatbot solves the gap between static institutional documents and reliable conversational AI. It is modular, verifiable through exact page citations, and completely reproducible in a local Python environment.

---

### Slide 15: Thank You & Q&A
- **Slide Title:** Thank You — Questions & Live Demo
- **Bullet Points:**
  - Thank you for your time and feedback
  - Ready for live demonstration & viva questions
  - Repository Modules: `crawler.py`, `document_parser.py`, `vector_store.py`, `rag_engine.py`, `app.py`
- **Visual / Diagram Suggestion:** Minimal closing slide with project title and "Questions?" prompt.
- **Speaker Notes:** Thank you for your attention. I am happy to walk through a live crawl-and-query demonstration or answer any questions about the architecture and implementation.
