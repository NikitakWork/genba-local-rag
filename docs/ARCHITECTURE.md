# Architecture Overview

## Repository Layout

```text
genba-local-rag/
├── backend/                  # FastAPI + Hybrid RAG engine
│   ├── genba/
│   │   ├── api/              # FastAPI app, routes (/api/v1/*), RBAC deps
│   │   ├── llm/              # Deterministic offline adapter for tests
│   │   ├── bm25.py           # BM25 keyword index & disk persistence
│   │   ├── vector_store.py   # FAISS IndexFlatIP + E5 embedder wrapper
│   │   ├── hybrid_retriever.py # Weighted RRF + CrossEncoder reranker
│   │   ├── ingestion.py      # PDF, CSV, XLSX, TXT chunking & SHA-256
│   │   ├── rag_pipeline.py   # Retrieval, evidence guard, LLM synthesis
│   │   ├── llm_adapter.py    # Ollama OpenAI-compatible client & prompts
│   │   └── config.py         # Pydantic settings
│   ├── data/demo/            # Sample technical manuals (operator / admin)
│   ├── tests/                # Unit & FastAPI integration tests (26 tests)
│   └── pyproject.toml
├── desktop/                  # Tauri 2 + React + TypeScript client
│   ├── src/
│   │   ├── components/       # Layout, Dashboard, Documents, Retrieval
│   │   ├── services/api.ts   # Typed client for :8003/api/v1/*
│   │   └── locales/          # EN / RU / JA translations
│   ├── src-tauri/            # Tauri 2 Rust shell & icons
│   └── demo/script.json      # Reproducible UI demo script
└── docs/                     # Demo GIF, preview screenshot, architecture
```

## Core API Endpoints (`/api/v1`)

- `GET /health` — Service health, active mode (`local_rag` / `offline`), active model, and index counts.
- `POST /documents` — Ingest, chunk, embed, and persist document under `X-Role`.
- `GET /documents` — List documents visible to the active `X-Role`.
- `POST /search` — Hybrid BM25 + FAISS search with RBAC pre-filtering.
- `POST /analyze` — Full RAG pipeline: RBAC filter → RRF + rerank → abstention check → Ollama synthesis + citations.
- `POST /admin/reindex` — Rebuild FAISS and BM25 indexes (`administrator` only).
