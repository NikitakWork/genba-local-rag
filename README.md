# GENBA — Local Hybrid RAG with RBAC & Abstention

Local-first industrial knowledge retrieval and question-answering system. It indexes technical manuals into hybrid keyword (**BM25**) and dense-vector (**FAISS**) stores, enforces role-based access control (**RBAC**) before generation, and synthesizes grounded answers via **Ollama** with clickable citations and automatic abstention when evidence is missing.

![Demo](docs/demo.gif)

[Watch Full HD Demo (1080p MP4)](https://github.com/NikitakWork/genba-local-rag/releases/download/v1.0.0/genba-rag-demo.mp4) · [Architecture](docs/ARCHITECTURE.md)

## Key Capabilities

- **Hybrid Retrieval + Reranking:** Combines `BM25` keyword search and `FAISS` (`IndexFlatIP`) semantic search using `intfloat/multilingual-e5-base` embeddings, fused via weighted Reciprocal Rank Fusion (RRF) and optional `ms-marco-MiniLM-L-6-v2` cross-encoder reranking.
- **Pre-Retrieval RBAC Filtering:** Documents are tagged with `operator`, `technician`, or `administrator` access levels; unauthorized chunks are filtered out before fusion and LLM prompting.
- **Grounded Answers & Abstention Guard:** Local Ollama inference (`qwen2.5:3b` by default) cites exact source chunks and triggers a visual `Abstention · Insufficient Data` state when evidence is absent or restricted.
- **Multi-Format Ingestion:** Extracts and chunks `PDF` (`pypdf`), `CSV`/`XLSX` (`pandas`/`openpyxl`), and `TXT` files with SHA-256 deduplication and persistent disk storage (`vector_index.*`, `bm25_index.json`).
- **Corporate Desktop UI:** Tauri 2 + React + TypeScript interface featuring a global RBAC role switcher, live `Local RAG · Hybrid BM25+FAISS` status telemetry, and expandable citation cards.

## Architecture & Tech Stack

```mermaid
flowchart LR
    U[User / Desktop UI] -->|X-Role + Query| API[FastAPI /api/v1/analyze]
    API --> RBAC[RBAC Doc Pre-Filter]
    RBAC --> BM25[BM25 Keyword Search]
    RBAC --> FAISS[FAISS Vector Search E5-base]
    BM25 --> RRF[Weighted RRF + CrossEncoder]
    FAISS --> RRF
    RRF --> GUARD{Evidence Check}
    GUARD -->|Insufficient| ABS[Abstention Response]
    GUARD -->|Sufficient| LLM[Ollama qwen2.5:3b]
    LLM --> OUT[Grounded Answer + Citations]
```

- **Backend (`backend/`):** Python 3.10–3.13, FastAPI, Uvicorn, FAISS (`faiss-cpu`), Hugging Face `transformers` (`intfloat/multilingual-e5-base`), `sentence-transformers`, `pypdf`, `pandas`, `sudachipy`.
- **Desktop Client (`desktop/`):** Tauri 2, React 18, TypeScript, Vite, Tailwind CSS, `i18next` (`EN` / `RU` / `JA`), `lucide-react`.
- **Local Inference:** Ollama (`qwen2.5:3b` default, runs smoothly within 16 GB RAM).

![Preview](docs/preview.png)

## Quick Start

### 1. Pull the local LLM

```bash
ollama pull qwen2.5:3b
```

### 2. Start the Backend (`backend/`)

```bash
cd backend
uv sync
OFFLINE_MODE=0 GENBA_DEV_MODE=1 .venv/bin/uvicorn genba.api.main:app --host 127.0.0.1 --port 8003
```

Demo documents are included in `backend/data/demo/` (`hydraulic_pump_hp200_manual.txt` and `cnc_spindle_admin_calibration.txt`).

### 3. Start the Desktop UI (`desktop/`)

```bash
cd desktop
npm install
npm run tauri dev   # or `npm run dev` for browser preview at http://localhost:5177/
```

### 4. Run Backend Tests

```bash
cd backend
.venv/bin/pytest -q
```

## Scope & Engineering Notes

- **Dev RBAC Header:** Access control currently reads the client-supplied `X-Role` header when `GENBA_DEV_MODE=1` (requests return `501` when disabled). Production multi-user deployments require replacing this with validated JWT/OAuth2 middleware.
- **Storage & Ingestion:** Index persistence uses local files (`vector_index.faiss`, `vector_index.json`, `bm25_index.json`) intended for single-node/desktop workloads. PDF extraction relies on `pypdf` (text-layer PDFs only, no OCR).
- **Document Lifecycle:** Document deletion (`DELETE /api/v1/documents/{doc_id}`) and document versioning are not implemented yet.

## License

[MIT](LICENSE)
