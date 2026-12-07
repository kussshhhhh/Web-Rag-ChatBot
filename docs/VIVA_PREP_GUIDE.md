# B.Tech CSE Major Project — Viva Voce Preparation Guide

20 realistic examiner questions mapped directly to the implementation in this repository (`config.py`, `crawler.py`, `document_parser.py`, `vector_store.py`, `rag_engine.py`, `app.py`, and `tests/test_pipeline.py`).

---

### 1. Why did you choose Retrieval-Augmented Generation (RAG) instead of fine-tuning an LLM?
**Answer:** Fine-tuning updates model weights, which is expensive, slow to refresh when a university updates a circular, and does not guarantee exact source citations. RAG keeps the LLM frozen and retrieves up-to-date facts dynamically from ChromaDB (`vector_store.py`) at query time, giving us instant website re-indexing, zero training cost, and verifiable URL + page citations (`rag_engine.py`).

### 2. Walk me through the complete lifecycle of a user query in your system.
**Answer:** In `app.py`, the user submits a question via `st.chat_input` or an example button. `_handle_user_query()` calls `RAGEngine.answer_question()` in `rag_engine.py`, which calls `VectorStore.search()` (`vector_store.py`) to embed the query with `all-MiniLM-L6-v2` and retrieve the top-$k$ chunks from ChromaDB. `build_grounded_prompt()` injects those numbered excerpts `[1]..[k]` into a strict prompt sent to Gemini via `google.genai.Client`, and `_extract_citations()` maps inline `[n]` references to clickable URLs and PDF page numbers.

### 3. How does your crawler prevent infinite loops and stay on the target website?
**Answer:** In `crawler.py`, `WebCrawler.crawl()` uses a `collections.deque` BFS queue paired with a `queued_or_visited_pages` set of normalized URLs (`normalize_url()` strips `#fragments` and normalizes scheme/host/trailing slashes). Every discovered link—including HTTP redirects—is verified with `is_same_domain(url, base_domain)` using `urllib.parse.urlparse`, and traversal stops once `max_pages` or `max_depth` is reached.

### 4. What is the time and space complexity of your BFS web crawler?
**Answer:** If $V$ is the number of unique internal URLs visited (bounded by `max_pages`) and $E$ is the number of `<a>` hyperlinks inspected across those pages, BFS runs in $O(V + E)$ time. Space complexity is $O(V)$ for storing the `queued_or_visited_pages` set, BFS `deque`, and `CrawledPage` HTML strings in memory.

### 5. Why did you use Breadth-First Search (BFS) instead of Depth-First Search (DFS) for crawling?
**Answer:** University and organizational websites place their most important navigation hubs, policies, and document links near the root (depth 0–2). BFS explores level-by-level, ensuring broad coverage of key sections within `max_pages` rather than getting trapped deep inside a single sub-branch like an old news archive.

### 6. How do you distinguish HTML pages from downloadable documents like PDFs when URLs lack file extensions?
**Answer:** `classify_url()` in `crawler.py` first inspects the URL path extension (`.pdf`, `.docx`, `.txt`, or media extensions to skip). Additionally, after `session.get()` returns, `WebCrawler.crawl()` inspects the HTTP `Content-Type` response header—if a link without `.pdf` serves `application/pdf`, `wordprocessingml.document`, or `text/plain`, it routes it into `document_links` instead of parsing it as HTML.

### 7. Why did you choose PyMuPDF (`fitz`) over `PyPDF2` / `pypdf`, and how do you track PDF page numbers?
**Answer:** PyMuPDF (`fitz`) is C-backed, significantly faster, and preserves reading-order text much better on multi-column academic PDFs. In `document_parser.py`, `parse_pdf_bytes()` iterates `for page_index, page in enumerate(pdf_doc, start=1)` and stores `page_number=page_index` on each `DocumentRecord`, so every downstream chunk retains its exact 1-indexed PDF page.

### 8. What happens if a website links to a scanned image-only PDF or a corrupted file?
**Answer:** In `parse_pdf_bytes()` (`document_parser.py`), empty or scanned pages return blank text after `_clean_whitespace(page.get_text("text"))`. We log and skip those pages cleanly without crashing. Corrupted PDFs or oversized files (exceeding `MAX_DOC_SIZE_BYTES = 15 MB` in `download_bytes()`) are caught cleanly and return an empty record list.

### 9. Why do you strip `<nav>`, `<footer>`, `<script>`, and `<aside>` tags during HTML parsing?
**Answer:** Navigation bars, footers, sidebars, and inline scripts repeat identical boilerplate text across every page of a website. Leaving them in pollutes embeddings, wastes vector space, and causes unrelated pages to match common navigation keywords. `parse_html()` in `document_parser.py` decomposes `_BOILERPLATE_TAGS` via BeautifulSoup before calling `get_text()`.

### 10. Why do you split text into chunks, and why is chunk overlap (`150` characters) important?
**Answer:** Embedding models like `all-MiniLM-L6-v2` have finite token limits (256 word-pieces), and injecting entire 20-page PDFs into an LLM prompt wastes context and dilutes focus. In `vector_store.py`, `chunk_text()` creates 800-character chunks split at paragraph/sentence boundaries with a 150-character overlap so a rule or sentence spanning a boundary isn't severed from its surrounding context.

### 11. How do you avoid duplicate chunks if the user clicks "Index Website" twice on the same URL?
**Answer:** `make_chunk_id()` in `vector_store.py` computes a deterministic SHA-256 hash of `f"{source_url}::{page_key}::{chunk_index}"`. Because `VectorStore.index_documents()` uses `collection.upsert()` with these deterministic IDs, re-indexing the same page overwrites existing vectors in place rather than duplicating them—verified in `tests/test_pipeline.py`.

### 12. Why did you use local `all-MiniLM-L6-v2` embeddings instead of a cloud embedding API?
**Answer:** `all-MiniLM-L6-v2` runs locally on CPU inside `SentenceTransformer` (`vector_store.py`), produces compact 384-dimensional embeddings, costs zero money, never hits embedding rate limits during large crawls, and keeps crawled text local until retrieval.

### 13. Explain Cosine Similarity and how ChromaDB computes your similarity score.
**Answer:** Cosine similarity measures the cosine of the angle between two L2-normalized embedding vectors $\mathbf{q}$ and $\mathbf{d}$: $\frac{\mathbf{q}\cdot\mathbf{d}}{\|\mathbf{q}\|\|\mathbf{d}\|}$, focusing on semantic direction rather than vector magnitude. Our Chroma collection is created with `metadata={"hnsw:space": "cosine"}`, which returns cosine distance $D = 1 - \text{similarity}$. In `VectorStore.search()`, we convert it back via `1.0 - float(dist)` clamped to `[0.0, 1.0]`.

### 14. What is HNSW in ChromaDB?
**Answer:** HNSW stands for **Hierarchical Navigable Small World** graphs—an approximate nearest neighbor (ANN) graph index used by ChromaDB to perform sub-linear $O(\log N)$ vector similarity search without scanning every single chunk vector linearly.

### 15. How did you handle ChromaDB metadata constraints when storing `page_number`?
**Answer:** ChromaDB metadata values only allow primitive types (`str`, `int`, `float`, `bool`) and reject `None`. In `VectorStore.index_documents()` (`vector_store.py`), we store `0` when `page_number is None` (for HTML/DOCX/TXT), and in `VectorStore.search()` and `get_index_stats()` we convert `0` back to `None` so non-PDF sources never display bogus page numbers.

### 16. How do you prevent the LLM from hallucinating answers when the website lacks the information?
**Answer:** We apply a two-layer defense in `rag_engine.py`. First, if `VectorStore.search()` returns zero chunks, `answer_question()` immediately returns `NOT_FOUND_RESPONSE` (`"I could not find this information in the indexed website content."`) without calling Gemini. Second, `build_grounded_prompt()` explicitly instructs Gemini to use ONLY the provided excerpts, cite `[1]`, `[2]` inline, and reply with that exact fallback sentence if the answer is absent.

### 17. Which Gemini SDK did you use and why not `google-generativeai`?
**Answer:** We used the official `google-genai` SDK (`from google import genai` and `genai.Client()` in `rag_engine.py`), because `google-generativeai` is deprecated. The model name is loaded dynamically from `.env` via `config.py` (defaulting to `gemini-4-hydrogen`, with `gemini-3.8-flash` and `gemini-3.5-flash-lite` documented as free-tier alternatives).

### 18. How does your application handle missing API keys or HTTP 429 rate-limit errors?
**Answer:** `RAGEngine.answer_question()` checks for missing or placeholder keys (`"your_api_key_here"`) before calling the API and returns a clear instruction card. During generation, it catches exceptions and checks for `429`, `RESOURCE_EXHAUSTED`, or quota keywords—returning a user-friendly message advising the user to retry or switch `GEMINI_MODEL` in `.env` rather than crashing Streamlit with a Python traceback.

### 19. How does Streamlit avoid reloading the embedding model on every chat message?
**Answer:** In `app.py`, `get_vector_store()` is decorated with `@st.cache_resource`, which caches the `VectorStore` singleton (including the loaded `SentenceTransformer` model and `PersistentClient`) across Streamlit script reruns, while chat messages persist in `st.session_state.messages`.

### 20. How did you test this project, and what happens if you test offline?
**Answer:** `tests/test_pipeline.py` contains 9 unit and smoke tests run via `pytest`. We test HTML/PDF/DOCX/TXT extraction using real in-memory PyMuPDF and `python-docx` bytes, verify chunk overlap and ChromaDB persistence/deduplication using a deterministic offline embedder (`_DeterministicFakeEmbedder`) with `tmp_path`, mock `requests.Session` for BFS crawler validation, and mock `genai.Client` to test citation extraction and HTTP 429 handling deterministically.
