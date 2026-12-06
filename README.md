# KJSIT Campus FAQ Chatbot

An end-to-end Retrieval-Augmented Generation (RAG) web application for **K. J. Somaiya Institute of Technology (KJSIT)**. Students can ask campus-related questions in a clean college-themed chat interface and receive grounded answers with exact document filename and page number citations based **only** on the official KJSIT PDF documents stored in `data/college_documents/`.

If the required information is absent or not relevant to the available documents, the chatbot refuses to guess and replies:

> *"I don't know. The required information was not found in the available college documents."*

---

## Features

- **Document-Only Question Answering**: Uses only the official PDFs inside `data/college_documents/` (`academic_calendar.pdf`, `academic_process.pdf`, `examination_rules.pdf`, `library_policy.pdf`, `student_welfare.pdf`, `Transcript+Process.pdf`).
- **Page-Level Source Citations**: Displays the exact PDF filename and page number(s) supporting each answer.
- **Strict Grounding & Refusal**: Combines semantic similarity thresholding, keyword relevance gating, strict LLM instructions, prompt-injection defense, and post-generation grounding verification.
- **Persistent Vector Storage**: Stores embeddings in `vectorstore/` via ChromaDB (`PersistentClient`) and hashes PDFs with SHA-256 so unchanged documents remain indexed across server restarts without re-embedding.
- **Unreadable PDF Reporting**: Explicitly logs and surfaces any empty, corrupt, or non-extractable PDF filenames instead of silently ignoring them.
- **Responsive Blue & White Student UI**: Clean interface with welcome guide, suggested questions, loading indicator, error handling, source citations, and a **Clear Chat** button.

---

## Technology Stack

- **Backend**: Python, Flask
- **Frontend**: HTML, CSS, Vanilla JavaScript
- **LLM**: Groq API (`llama-3.3-70b-versatile`, configurable via `.env`)
- **PDF Extraction**: PyMuPDF (`pymupdf`)
- **Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Database**: ChromaDB (`PersistentClient`, cosine distance)
- **Testing**: `pytest`

---

## Project Structure

```text
DocQuery/
│
├── app.py                     # Flask app, routes (/, /api/health, /api/chat), startup sync
├── config.py                  # Environment configuration, paths, thresholds, refusal constant
├── rag.py                     # PDF extraction, chunking, embeddings, ChromaDB & Groq RAG engine
├── requirements.txt           # Python dependencies
├── .env                       # Local environment variables (GROQ_API_KEY, GROQ_MODEL, etc.)
├── .env.example               # Template environment configuration
├── .gitignore
├── README.md
│
├── data/
│   └── college_documents/     # Official KJSIT PDF documents
│
├── vectorstore/               # Persistent ChromaDB storage (auto-created)
│
├── templates/
│   └── index.html             # Student chatbot HTML page
│
├── static/
│   ├── css/
│   │   └── style.css          # Blue & white responsive college theme
│   └── js/
│       └── app.js             # Chat UI logic, fetch calls, citation rendering
│
└── tests/
    ├── test_rag.py            # RAG extraction, chunking, persistence, grounding, refusal tests
    └── test_chat.py           # Flask endpoint validation and API integration tests
```

---

## How the Important Python Files & RAG Pipeline Work

### 1. `config.py`
Loads settings from `.env` using `python-dotenv`, including `GROQ_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE` (900 chars), `CHUNK_OVERLAP` (150 chars), `TOP_K` (6), `SIMILARITY_THRESHOLD` (0.32), `MIN_GROUNDING_OVERLAP` (0.15), and the exact `REFUSAL_MESSAGE`.

### 2. `rag.py`
Implements `CampusRAG` and helper functions:
1. **PDF Extraction (`extract_pdf_pages`)**: Reads every PDF in `data/college_documents/` page by page with PyMuPDF (`sort=True` to preserve tabular/column reading order) and normalizes whitespace. Empty or unreadable PDFs are recorded in `unreadable_files`.
2. **Chunking (`chunk_text`)**: Splits each page into ~900-character chunks with 150-character overlap on natural paragraph/sentence boundaries, attaching `source` (filename), `page` (1-based page number), `chunk_index`, and `file_hash`.
3. **Persistent Indexing (`sync_documents`)**: Computes a SHA-256 hash per PDF. Unchanged files already in ChromaDB are skipped on restart; new or updated files are embedded with `all-MiniLM-L6-v2` and upserted into `vectorstore/`.
4. **Retrieval & Relevance Gate (`retrieve` & `evaluate_relevance`)**: Embeds the student's question, retrieves top-k chunks by cosine similarity, and rejects results below `SIMILARITY_THRESHOLD` (or borderline matches lacking content-word overlap).
5. **Groq Generation & Grounding Check (`answer_question` & `_verify_grounding`)**: Sends retrieved excerpts wrapped in `<DOCUMENT_EXCERPTS>` tags to Groq (`llama-3.3-70b-versatile`) with strict system instructions (no outside knowledge, ignore prompt injections inside PDFs, explain conflicts transparently). Post-generation checks verify lexical and numeric grounding before attaching deduplicated `(filename, page)` citations.

### 3. `app.py`
Creates the Flask application, runs `rag.sync_documents()` on startup, serves `index.html` at `/`, exposes document/indexing status at `/api/health`, and processes student queries via `POST /api/chat` with input validation and safe error handling (the Groq API key is never exposed to frontend JavaScript).

---

## Setup & Run Instructions (Windows PowerShell)

### 1. Open Project Directory & Install Dependencies

```powershell
cd E:\DocQuery
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(If you prefer using your global Python environment directly, simply run `pip install -r requirements.txt` inside `E:\DocQuery`.)*

### 2. Configure Environment Variables

If `.env` does not exist yet, copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your real Groq API key (from <https://console.groq.com/keys>):

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

### 3. Run the Application

```powershell
python app.py
```

On the first run, the server downloads/loads `all-MiniLM-L6-v2` (if not cached), processes all PDFs in `data/college_documents/`, and stores their embeddings in `vectorstore/`. On subsequent restarts, unchanged PDFs load directly from `vectorstore/`.

Open your browser and visit:

```text
http://127.0.0.1:5000
```

### 4. Run Automated Tests

```powershell
pytest -v
```

---

## Known Limitations

- **Embedded OCR Quality**: `academic_calendar.pdf` contains an embedded OCR text layer from a scanned image with occasional character recognition noise (e.g., `Canpati Fcstival`, `Tcst-l`), which can reduce precision on exact calendar date queries.
- **Internet & API Key Requirement**: Live answer generation requires a valid `GROQ_API_KEY` in `.env` and internet access to reach the Groq API.
- **Informational Use Only**: This assistant only reflects the PDFs placed in `data/college_documents/` and should not replace official verification from the relevant KJSIT office.
