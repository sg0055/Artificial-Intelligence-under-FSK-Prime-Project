# Local Terminal RAG

A hallucination-resistant, terminal-first Retrieval-Augmented Generation (RAG) system built for Central Government rules and operational manuals (such as **GFR 2017** and **eOffice User Manuals**). It runs **100% locally** using **Ollama** for both embeddings and generation, **FAISS + BM25** for hybrid retrieval, a **HuggingFace Cross-Encoder** for reranking runs locally after downloading weights, and strict confidence gating to refuse unsupported queries.

---

## 1. Environment Setup (Step-by-Step)

### 1.1 System Prerequisites (Windows)

1. **Python 3.11 (64-bit)** *(Python 3.10–3.13 supported; 3.11 recommended)*
   Install via the Windows Python Install Manager:
   ```powershell
   py install 3.11
   ```
2. **Microsoft Visual C++ Redistributable (x64)** *(required by PyTorch `c10.dll` on Windows)*
   Install via `winget` or the official Microsoft installer:
   ```powershell
   winget install Microsoft.VCRedist.2015+.x64
   ```
   Or download directly: https://aka.ms/vs/17/release/vc_redist.x64.exe
   *(Open a new PowerShell window after installing.)*
3. **Ollama** *(local runtime for embeddings & LLM generation)*
   - Download and install from https://ollama.com
   - Ensure the `ollama` CLI is on your `PATH` and the Ollama service is running on `http://localhost:11434`.

---

### 1.2 Create Virtual Environment & Install Dependencies

From the project root:

```powershell
# 1. Create the virtual environment with Python 3.11
py -3.11 -m venv .venv

# 2. Allow activation in this PowerShell window and activate
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
for cmd
.\.venv\Scripts\activate.bat

# 3. Upgrade pip and install Python packages
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

### 1.3 Pull Local Models

Pull the Ollama embedding and chat models before running ingestion or queries:

```powershell
# Embedding model (1024-dim, served via Ollama /api/embed)
ollama pull qllama/bge-large-en-v1.5

# Generation LLM (default; configurable via OLLAMA_MODEL)
ollama pull qwen2.5:1.5b-instruct

# Verify installed models
ollama list
```

*(Optional)* To use a different Ollama generation model without editing code, set `OLLAMA_MODEL` in a `.env` file or PowerShell session:
```powershell
$env:OLLAMA_MODEL = "qwen2.5:3b"
```

---

### 1.4 Models Used by Component

All model names and thresholds are centralized in [`src/config.py`](src/config.py):

| Stage | Purpose | Default Model | Runtime / Source | Config Class |
| :--- | :--- | :--- | :--- | :--- |
| **PDF Layout Conversion** | PDF → structured Markdown | IBM `docling` (`2.98.0`) + PyMuPDF (`fitz`) | Local Python | [`converto_md.py`](converto_md.py) |
| **Embeddings** | Dense vector indexing & query encoding | `qllama/bge-large-en-v1.5` (`1024`-dim, L2-normalized) | Local Ollama (`/api/embed`) | `EmbeddingConfig` |
| **Lexical Search** | Exact keyword / rule-number matching | `BM25Okapi` (`rank_bm25`) | Local Python | `RetrievalConfig` |
| **Cross-Encoder Reranker** | Deep query-passage relevance scoring | `cross-encoder/ms-marco-MiniLM-L-6-v2` *(auto-downloaded from HuggingFace on first run)* | Local PyTorch (CPU/CUDA) | `RerankerConfig` |
| **Answer Generation** | Grounded answer & inline `[ID]` citations | `qwen2.5:1.5b-instruct` (`temperature=0.0`) | Local Ollama (`/api/generate`) | `LLMConfig` |

---

## 2. Preparing Documents for Ingestion (Converting to Markdown)

The ingestion pipeline natively accepts `.md`, `.markdown`, `.txt`, and `.pdf`, but **converting large PDFs to Markdown first** is strongly recommended for clean table extraction and low RAM usage.

### 2.1 Convert a PDF to Markdown with `converto_md.py`

[`converto_md.py`](converto_md.py) uses **Docling** with memory-safe settings (`do_ocr=False`, `layout_batch_size=1`, `table_batch_size=1`, `queue_max_size=4`) and processes PDFs in **15-page batches** using PyMuPDF (`fitz`).

1. Open [`converto_md.py`](converto_md.py) and set your input/output paths:
   ```python
   pdf_path = r"C:\your_manual.pdf"
   out_path = r"C:\md files\your_manual.md"
   ```
2. Run the converter:
   ```powershell
   python converto_md.py
   ```
3. Place the resulting `.md` (or `.txt`) files inside a folder such as `md files\`.

## 3. Running Ingestion & Terminal CLI Commands

Ensure your `.venv` is activated and **Ollama is running** before executing these commands from the project root.

### 3.1 Ingestion Commands

```powershell
# 1. Ingest a single Markdown or text file (then start query prompt)
python -m src.main "md files/rules.txt"

# 2. Ingest multiple specific files
python -m src.main "md files/GFR Rules.md" "md files/eOffice_User_Manual.md"

# 3. Ingest all .md / .markdown / .txt files in a folder
python -m src.main "md files"

# 4. Ingest a folder including subfolders
python -m src.main "md files" --recursive

# 5. Ingest only (exit when finished without opening the query prompt)
python -m src.main "md files" --ingest-only
```

### 3.2 Start Querying (Without Re-Ingesting)

Once documents are indexed in `data/`, launch the interactive terminal Q&A directly:

```powershell
python -m src.main
```

View all CLI flags anytime:
```powershell
python -m src.main --help
```

### 3.3 Full Reset & Re-Ingestion

Delete `data/` and re-ingest **only when** you change chunking, text normalization, the embedding model (`EmbeddingConfig.model_name`), or edit an already-ingested file:

```powershell
Remove-Item -Recurse -Force data
python -m src.main "md files"
```

> Changing `RerankerConfig.model_name` or `LLMConfig.model_name` (`OLLAMA_MODEL`) does **not** require re-ingesting—just restart `python -m src.main`.

---

## 4. How the RAG Pipeline Works

### 4.1 Architecture Flow

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion Flow"]
        A["Input Files (.md / .txt / folder)"] --> B["DocumentParser (SHA-256 doc_id)"]
        B --> C{"DocumentDeduplicator (Duplicate hash?)"}
        C -- Yes --> D["Skip Ingestion"]
        C -- No --> E["TextNormalizer (Clean artifacts & TOC)"]
        E --> F["SemanticChunker (Header tree, 512/64 splits, Context breadcrumb)"]
        F --> G["ChunkDeduplicator (Exact & near-duplicate removal)"]
        G --> H["Persist Chunks (data/chunks & data/versions)"]
        H --> I["EmbeddingManager (Ollama qllama/bge-large-en-v1.5)"]
        I --> J["Build / Update Indexes (FAISS data/ann + BM25 data/bm25)"]
    end

    subgraph Query ["2. Query & Grounded Generation Flow"]
        Q["User Query (Terminal CLI)"] --> K["HybridRetriever (FAISS 0.7 + BM25 0.3 via RRF, top 10)"]
        K --> L["CrossEncoderReranker (ms-marco-MiniLM-L-6-v2, top 5)"]
        L --> M["SourceConfidenceScorer (0.5 consistency + 0.5 retrieval)"]
        M --> N{"ContextBuilder (_assess_sufficiency: overall >= 0.65 & retrieval >= 0.30)"}
        N -- Insufficient --> FB["FallbackHandler (Refuse safely, 0 citations)"]
        N -- Sufficient --> O["Filter & Cap Top 2 Sources + Build SOURCE DIRECTORY"]
        O --> P["ConstrainedGenerator (Ollama LLM via stdin + _clean_answer)"]
        P --> R["CitationValidator + FallbackHandler"]
        R -- Passed --> S["Print Answer + Deduplicated Sources"]
        R -- Failed --> FB
    end
```

### 4.2 Stage-by-Stage Breakdown

1. **Parsing & Document Deduplication ([`src/ingestion/parser.py`](src/ingestion/parser.py), [`src/ingestion/deduplicator.py`](src/ingestion/deduplicator.py)):**
   Computes a SHA-256 hash (`doc_id`) for each document so identical files are skipped automatically. Folders are orchestrated by [`BatchProcessor`](src/ingestion/batch_processor.py) with per-file error isolation.
2. **Normalization & Semantic Chunking ([`src/ingestion/normalizer.py`](src/ingestion/normalizer.py), [`src/ingestion/chunker.py`](src/ingestion/chunker.py)):**
   Sanitizes extraction artifacts, restores multi-level Markdown hierarchy (`#` → `##` → `###`), splits by headers first and then recursively (`chunk_size=512`, `chunk_overlap=64`) without breaking table rows mid-pipe, extracts `Rule <N>` tags, and prepends `Context: <hierarchy>` breadcrumbs to every chunk.
3. **Indexing & In-Memory Caching ([`src/retrieval/`](src/retrieval/), [`src/caching/cache_manager.py`](src/caching/cache_manager.py)):**
   Chunks are stored as JSON in `data/chunks/`, embedded in batches via Ollama (`/api/embed`), and indexed in both **FAISS (`IndexFlatIP`)** under `data/ann/` and **BM25 (`BM25Okapi`)** under `data/bm25/`. An in-memory LRU/TTL cache (`CacheManager`) manages runtime caching.
4. **Hybrid Retrieval & Cross-Encoder Reranking ([`src/retrieval/hybrid.py`](src/retrieval/hybrid.py), [`src/reranking/cross_encoder.py`](src/reranking/cross_encoder.py)):**
   Retrieves `initial_candidates=10` results from FAISS (weight `0.7`) and BM25 (weight `0.3`), deduplicates by `chunk_id` using Reciprocal Rank Fusion (RRF), and reranks them with `cross-encoder/ms-marco-MiniLM-L-6-v2` down to `top_k=5`.
5. **Confidence Scoring & Context Guardrails ([`src/reranking/source_confidence.py`](src/reranking/source_confidence.py), [`src/generation/context_builder.py`](src/generation/context_builder.py)):**
   Computes `overall_confidence = 0.5 * consistency + 0.5 * retrieval`. `ContextBuilder` requires `overall_confidence >= 0.65` and `retrieval_score >= 0.30`, filters out low-relevance chunks, and caps the final prompt context to the **top 2** sources (`max_sources=2`).
6. **Constrained Generation & Fallback ([`src/generation/constrained_generator.py`](src/generation/constrained_generator.py), [`src/generation/fallback_handler.py`](src/generation/fallback_handler.py), [`src/main.py`](src/main.py)):**
   Sends the grounded prompt to local Ollama via `stdin`, strips any `<think>` or meta-commentary in `_clean_answer()`, parses inline `[ID]` citations (`[1]`, `[1, 2]`, `[cite: 1]`, `[Source 1]`), checks `FallbackHandler` (`peak_score < 0.65` or insufficient evidence), and prints the answer alongside deduplicated `📚 Sources:` in the terminal.
