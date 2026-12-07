# Web-to-RAG AI Chatbot

A modular **Retrieval-Augmented Generation (RAG)** chatbot built for a 7th-Semester B.Tech CSE Major Project. Given any public website URL, the application crawls internal pages and discovers linked documents (`.pdf`, `.docx`, `.txt`), extracts clean text with page-level metadata, generates local vector embeddings (`all-MiniLM-L6-v2`), stores them persistently in **ChromaDB**, and answers user questions using **Google Gemini** (`google-genai`) with clickable citations and exact PDF page numbers.

---

## Features

- **Domain-Restricted BFS Crawler (`crawler.py`)**: Crawls internal HTML pages within the target domain with configurable page, document, and depth caps while skipping media/binary assets and handling HTTP/SSL errors gracefully.
- **Multi-Format Document Extraction (`document_parser.py`)**:
  - **HTML**: Strips boilerplate tags (`<script>`, `<style>`, `<nav>`, `<footer>`, `<header>`, `<aside>`, `<noscript>`) and extracts `<title>` + clean text.
  - **PDF (`PyMuPDF` / `fitz`)**: Extracts text page-by-page with 1-indexed `page_number` metadata and skips empty/scanned pages.
  - **DOCX (`python-docx`)**: Extracts paragraphs and tables cleanly.
  - **TXT**: Decodes UTF-8 with safe fallback encodings.
- **Local Vector Store (`vector_store.py`)**: Overlapping boundary-aware text chunker (`800` chars, `150` overlap), deterministic SHA-256 chunk IDs (idempotent re-indexing), local `SentenceTransformer("all-MiniLM-L6-v2")` embeddings, and persistent `ChromaDB` cosine similarity search.
- **Grounded RAG Engine (`rag_engine.py`)**: Uses the official `google-genai` SDK (`from google import genai`) with strict anti-hallucination prompting, inline `[1]`, `[2]` citations, and graceful handling of missing API keys or HTTP 429 rate limits.
- **Interactive Streamlit UI (`app.py`)**: Live indexing progress bar, knowledge-base summary card, clickable example queries, persistent chat history, clickable **Sources Cited**, and an expandable **Retrieved Context & Similarity Scores** inspector.

---

## Project Structure

```text
WEB-RAG-ChatBot/
├── venv/
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── config.py
├── crawler.py
├── document_parser.py
├── vector_store.py
├── rag_engine.py
├── app.py
├── tests/
│   └── test_pipeline.py
├── README.md
└── docs/
    ├── PROJECT_REPORT_SOURCE.md
    ├── PPT_SLIDE_OUTLINE.md
    └── VIVA_PREP_GUIDE.md
```

---

## Quick Start

### 1. Create and Activate Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API Key

Copy `.env.example` to `.env` (or edit `.env` directly) and add your API key from [Google AI Studio](https://aistudio.google.com/):

```env
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-4-hydrogen
```

> **Free-tier alternatives:** If you hit rate limits or prefer a lighter model, you can set `GEMINI_MODEL=gemini-3.8-flash` or `GEMINI_MODEL=gemini-3.5-flash-lite`.

### 4. Run Tests

```bash
pytest -v
```

### 5. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`), paste a public website URL in the sidebar, click **Index Website**, and start asking questions!
