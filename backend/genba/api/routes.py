"""API routes for GENBA - Japanese Industrial RAG system."""

from __future__ import annotations

import logging
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, Query, status

from genba.api.deps import (
    dep_vector_store,
    dep_bm25_index,
    dep_hybrid_retriever,
    dep_rag_pipeline,
    dep_document_pipeline,
    dep_japanese_tokenizer,
    dep_embedder,
    dep_current_role,
    check_role_access,
    VectorStore,
    BM25Index,
    HybridRetriever,
    RAGPipeline,
    JapaneseTokenizer,
    MultilingualEmbedder,
)
from genba.config import get_settings
from genba.ingestion import DocumentIngestionPipeline as IngestionPipeline, ExtractedDocument
from genba.rag_pipeline import PipelineState

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["genba"])


def _get_allowed_doc_ids(vector_store: VectorStore, current_role: str) -> set[str]:
    """Return document IDs accessible to the current user role."""
    return {
        doc_id
        for doc_id, doc in vector_store.document_map.items()
        if check_role_access(current_role, doc.get("role", "operator"))
    }


# --- Health Check ---


@router.get("/health")
async def health_check(
    vector_store: VectorStore = Depends(dep_vector_store),
):
    """Health check endpoint with runtime mode and index summary."""
    settings = get_settings()
    return {
        "status": "ok",
        "service": "genba",
        "version": "0.1.0",
        "mode": "offline" if settings.offline_mode else "local_rag",
        "retrieval": "hybrid_bm25_faiss",
        "llm_model": "offline" if settings.offline_mode else settings.default_model,
        "embedding_model": settings.embedding_model,
        "documents_count": len(vector_store.document_map),
        "chunks_count": vector_store.index.ntotal if vector_store.index else 0,
    }


# --- Document Ingestion ---


@router.post("/documents", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    current_role: str = Depends(dep_current_role),
    vector_store: VectorStore = Depends(dep_vector_store),
    bm25_index: BM25Index = Depends(dep_bm25_index),
    hybrid_retriever: HybridRetriever = Depends(dep_hybrid_retriever),
    document_pipeline: IngestionPipeline = Depends(dep_document_pipeline),
    japanese_tokenizer: JapaneseTokenizer = Depends(dep_japanese_tokenizer),
    embedder: MultilingualEmbedder = Depends(dep_embedder),
) -> dict:
    """Upload and process a document. Requires valid role via X-Role header."""
    settings = get_settings()

    # Validate role - must be one of the allowed roles, not admin override from client
    allowed_roles = ["operator", "technician", "administrator"]
    if current_role not in allowed_roles:
        raise HTTPException(status_code=400, detail=f"Invalid role: {current_role}")

    # Check file size before reading
    if file.size and file.size > settings.max_document_size:
        raise HTTPException(
            status_code=413, detail=f"File too large: {file.size} > {settings.max_document_size}"
        )

    # Validate filename and MIME type
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    import mimetypes

    mime_type, _ = mimetypes.guess_type(file.filename)
    if mime_type is None:
        mime_type = "application/octet-stream"
    if mime_type not in settings.supported_mime_types:
        raise HTTPException(status_code=415, detail=f"Unsupported MIME type: {mime_type}")

    # Secure filename - prevent path traversal
    safe_filename = Path(file.filename).name
    safe_filename = "".join(c for c in safe_filename if c.isalnum() or c in "._- ")
    if not safe_filename:
        safe_filename = "upload"

    # Use secure temporary file
    with tempfile.NamedTemporaryFile(
        prefix=f"{uuid.uuid4()}_",
        suffix=f"_{safe_filename}",
        delete=False,
    ) as tmp:
        temp_path = Path(tmp.name)
        try:
            # Stream file in chunks to avoid memory issues
            chunk_size = 1024 * 1024  # 1MB chunks
            total_written = 0
            while chunk := await file.read(chunk_size):
                total_written += len(chunk)
                if total_written > settings.max_document_size:
                    raise HTTPException(status_code=413, detail="File too large")
                tmp.write(chunk)
            tmp.flush()

            logger.info(f"Extracting {safe_filename} as {mime_type} ({total_written} bytes)")
            document: ExtractedDocument = document_pipeline.extract(temp_path, mime_type=mime_type)
            document.filename = safe_filename

            # Tokenize Japanese content and update chunk metadata
            for chunk in document.chunks:
                tokens = japanese_tokenizer.tokenize(chunk.content)
                chunk.metadata["japanese_tokens"] = tokens
                chunk.metadata["token_count"] = len(tokens)

            # Generate embeddings for each chunk
            chunk_contents = [chunk.content for chunk in document.chunks]
            embeddings = embedder.embed(chunk_contents)

            document_id = document.document_id

            for chunk, embedding in zip(document.chunks, embeddings):
                # Add to vector store - pass dict format as expected by VectorStore.add_document
                vector_store.add_document(
                    document_id=document_id,
                    chunks=[
                        {
                            "id": chunk.chunk_id,
                            "index": chunk.chunk_index,
                            "page": chunk.page_number,
                        }
                    ],
                    embeddings=[embedding],
                    chunk_contents=[chunk.content],
                    chunk_metadata=[chunk.metadata],
                    document_info={"filename": document.filename},
                )

                # Add to BM25 index
                bm25_index.add_document(
                    doc_id=document_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    chunk_id=chunk.chunk_id,
                    page=chunk.page_number,
                    metadata=chunk.metadata,
                )

            # Add document metadata with role
            vector_store.document_map[document_id] = {
                "doc_id": document_id,
                "filename": document.filename,
                "mime_type": document.mime_type,
                "sha256": document.sha256,
                "extracted_at": document.extracted_at.isoformat(),
                "page_count": document.page_count,
                "role": current_role,
                "content": document.content,
                "metadata": document.metadata,
            }

            vector_store.save()
            bm25_index.save()

            return {
                "document_id": document.document_id,
                "filename": document.filename,
                "mime_type": document.mime_type,
                "sha256": document.sha256,
                "chunks": len(document.chunks),
                "role": current_role,
                "status": "processed",
            }
        finally:
            # Clean up temp file
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)


# --- Document Listing ---


@router.get("/documents")
async def list_documents(
    current_role: str = Depends(dep_current_role),
    vector_store: VectorStore = Depends(dep_vector_store),
) -> dict:
    """List all ingested documents accessible to current role."""
    docs = list(vector_store.document_map.values())
    accessible = []
    for i, doc in enumerate(docs):
        if check_role_access(current_role, doc.get("role", "operator")):
            accessible.append(
                {
                    "doc_id": doc.get("doc_id", str(i)),
                    "filename": doc.get("filename", "unknown"),
                    "mime_type": doc.get("mime_type", "unknown"),
                    "sha256": doc.get("sha256", ""),
                    "extracted_at": doc.get("extracted_at", ""),
                    "page_count": doc.get("page_count", 0),
                    "role": doc.get("role", "operator"),
                }
            )
    return {"documents": accessible}


@router.get("/documents/{doc_id}")
async def get_document(
    doc_id: str,
    current_role: str = Depends(dep_current_role),
    vector_store: VectorStore = Depends(dep_vector_store),
) -> dict:
    """Get document details."""
    document = vector_store.get_document(doc_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    # Check access
    if not check_role_access(current_role, document.get("role", "operator")):
        raise HTTPException(status_code=403, detail="Access denied")

    # Get chunks from vector store
    chunks_info = []
    for meta in vector_store.chunk_metadata:
        if meta.get("document_id") == doc_id:
            chunks_info.append(
                {
                    "chunk_index": meta.get("chunk_index", 0),
                    "content_preview": meta.get("content", "")[:200],
                    "metadata": meta.get("metadata", {}),
                }
            )

    return {
        "doc_id": document.get("doc_id", doc_id),
        "filename": document.get("filename", "unknown"),
        "mime_type": document.get("mime_type", "unknown"),
        "sha256": document.get("sha256", ""),
        "content_preview": document.get("content", "")[:500],
        "chunks": chunks_info,
        "metadata": document.get("metadata", {}),
        "page_count": document.get("page_count", 0),
    }


# --- Search & Retrieval ---


@router.post("/search")
async def search(
    query: str = Form(...),
    k: int = Form(10, ge=1, le=50),
    language: str = Form("mixed"),
    current_role: str = Depends(dep_current_role),
    rag_pipeline: RAGPipeline = Depends(dep_rag_pipeline),
    vector_store: VectorStore = Depends(dep_vector_store),
) -> dict:
    """Hybrid search across documents with RBAC filtering."""
    allowed_doc_ids = _get_allowed_doc_ids(vector_store, current_role)

    # Perform retrieval with RBAC pre-filtering
    retrieval_result = rag_pipeline.hybrid_retriever.retrieve(
        query=query,
        k=k,
        language=language,
        allowed_doc_ids=allowed_doc_ids,
    )

    filtered_results = retrieval_result.results

    results_list = []
    for result in filtered_results:
        doc_info = vector_store.document_map.get(result.document_id, {})
        results_list.append(
            {
                "rank": result.rank,
                "score": result.score,
                "chunk": {
                    "content": result.content[:300],
                    "chunk_index": result.chunk_index,
                    "metadata": result.metadata,
                },
                "document": {
                    "doc_id": result.document_id,
                    "filename": doc_info.get("filename", result.document_id),
                    "mime_type": doc_info.get("mime_type", "unknown"),
                    "role": doc_info.get("role", "operator"),
                },
            }
        )

    return {
        "query": query,
        "language": language,
        "role": current_role,
        "results": results_list,
        "total_found": len(filtered_results),
        "abstention": len(filtered_results) == 0,
    }


@router.get("/search")
async def search_get(
    q: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=50),
    language: str = Query("mixed"),
    current_role: str = Depends(dep_current_role),
    rag_pipeline: RAGPipeline = Depends(dep_rag_pipeline),
    vector_store: VectorStore = Depends(dep_vector_store),
) -> dict:
    """Search via GET method."""
    return await search(
        query=q,
        k=k,
        language=language,
        current_role=current_role,
        rag_pipeline=rag_pipeline,
        vector_store=vector_store,
    )


# --- RAG Analysis ---


@router.post("/analyze")
async def analyze(
    question: str = Form(...),
    k: int = Form(10, ge=1, le=50),
    language: str = Form("mixed"),
    current_role: str = Depends(dep_current_role),
    rag_pipeline: RAGPipeline = Depends(dep_rag_pipeline),
    vector_store: VectorStore = Depends(dep_vector_store),
) -> dict:
    """Run full RAG pipeline on a research question."""
    allowed_doc_ids = _get_allowed_doc_ids(vector_store, current_role)

    state: PipelineState = rag_pipeline.run(
        question=question,
        k=k,
        language=language,
        allowed_doc_ids=allowed_doc_ids,
    )

    # Format response (chunks are already RBAC-filtered prior to generation)
    results = []
    for chunk in state.retrieved_chunks:
        doc_info = vector_store.document_map.get(chunk.document_id, {})
        if check_role_access(current_role, doc_info.get("role", "operator")):
            results.append(
                {
                    "rank": chunk.rank,
                    "score": chunk.score,
                    "chunk": {
                        "content": chunk.content[:300],
                        "chunk_index": chunk.chunk_index,
                        "metadata": chunk.metadata,
                    },
                    "document": {
                        "doc_id": chunk.document_id,
                        "filename": doc_info.get("filename", chunk.document_id),
                        "role": doc_info.get("role", "operator"),
                    },
                }
            )

    citations = []
    for i, cit in enumerate(state.citations, 1):
        citations.append(
            {
                "rank": i,
                "source": cit.get("source", "unknown"),
                "document_id": cit.get("document_id", ""),
                "page": cit.get("page", 0),
                "chunk_index": cit.get("chunk_index", 0),
                "score": cit.get("score", 0.0),
                "content": cit.get("content", cit.get("content_snippet", "")),
                "content_snippet": cit.get("content_snippet", ""),
            }
        )

    gaps = []
    for gap in state.gaps:
        gaps.append(
            {
                "question": gap.get("question", ""),
                "description": gap.get("description", ""),
                "suggested_sources": gap.get("suggested_sources", []),
            }
        )

    return {
        "question": state.question,
        "language": state.language,
        "abstention": state.abstention,
        "answer": state.answer,
        "citations": citations,
        "retrieved_chunks": len(state.retrieved_chunks),
        "results": results,
        "gaps": gaps,
        "metadata": state.metadata,
    }


@router.get("/analyze")
async def analyze_get(
    q: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=50),
    language: str = Query("mixed"),
    current_role: str = Depends(dep_current_role),
    rag_pipeline: RAGPipeline = Depends(dep_rag_pipeline),
    vector_store: VectorStore = Depends(dep_vector_store),
) -> dict:
    """Analyze via GET method."""
    return await analyze(
        question=q,
        k=k,
        language=language,
        current_role=current_role,
        rag_pipeline=rag_pipeline,
        vector_store=vector_store,
    )


# --- RBAC and Access Control ---


@router.get("/access/role/{role}/docs")
async def list_role_docs(
    role: str,
    current_role: str = Depends(dep_current_role),
    vector_store: VectorStore = Depends(dep_vector_store),
) -> dict:
    """List documents accessible to a specific role (admin only)."""
    if current_role != "administrator":
        raise HTTPException(status_code=403, detail="Admin access required")

    all_docs = list(vector_store.document_map.values())
    role_hierarchy = {
        "operator": ["operator"],
        "technician": ["operator", "technician"],
        "administrator": ["operator", "technician", "administrator"],
    }
    allowed_roles = role_hierarchy.get(role, [])

    accessible = [
        {
            "doc_id": doc.get("doc_id", str(i)),
            "filename": doc.get("filename", "unknown"),
            "role": doc.get("role", "operator"),
        }
        for i, doc in enumerate(all_docs)
        if doc.get("role", "operator") in allowed_roles or role == "administrator"
    ]

    return {
        "role": role,
        "allowed_roles": allowed_roles,
        "accessible_documents": accessible,
        "total": len(accessible),
    }


@router.post("/access/check")
async def check_access(
    document_id: str = Form(...),
    user_role: str = Form(...),
    current_role: str = Depends(dep_current_role),
    vector_store: VectorStore = Depends(dep_vector_store),
) -> dict:
    """Check if a user role has access to a document."""
    if current_role != "administrator" and user_role != current_role:
        raise HTTPException(status_code=403, detail="Can only check own role")

    doc_metadata = vector_store.document_map.get(document_id, {})
    doc_role = doc_metadata.get("role", "operator")

    role_hierarchy = {
        "operator": ["operator"],
        "technician": ["operator", "technician"],
        "administrator": ["operator", "technician", "administrator"],
    }
    allowed = role_hierarchy.get(user_role, [])
    has_access = doc_role in allowed or user_role == "administrator"

    return {
        "document_id": document_id,
        "user_role": user_role,
        "document_role": doc_role,
        "has_access": has_access,
    }


# --- Search Diagnostics ---


@router.get("/diagnostics/bm25")
async def bm25_diagnostics(
    bm25_index: BM25Index = Depends(dep_bm25_index),
) -> dict:
    """BM25 search diagnostics - shows index statistics and sample queries."""
    stats = bm25_index.get_statistics()
    return {"index_type": "BM25", "statistics": stats}


@router.get("/diagnostics/hybrid/{query}")
async def hybrid_diagnostics(
    query: str,
    k: int = 10,
    rag_pipeline: RAGPipeline = Depends(dep_rag_pipeline),
) -> dict:
    """Show hybrid retrieval results for a query - BM25 vs Vector vs RRF."""
    retrieval_result = rag_pipeline.hybrid_retriever.retrieve(query=query, k=k)
    return {
        "query": query,
        "retrieval_config": {
            "semantic_weight": get_settings().semantic_weight,
            "keyword_weight": get_settings().keyword_weight,
            "rrf_k": get_settings().rrf_k,
        },
        "fused_results": [
            {
                "rank": r.rank,
                "score": r.score,
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "content": r.content[:100],
            }
            for r in retrieval_result.results[:5]
        ],
    }


# --- Evaluation ---


@router.get("/evaluation/recall@5")
async def recall_at_5(
    num_questions: int = Query(10, ge=1, le=100),
    rag_pipeline: RAGPipeline = Depends(dep_rag_pipeline),
) -> dict:
    """Calculate Recall@5 metric on benchmark questions."""
    from genba.evaluation import DEFAULT_GROUND_TRUTH_PATH, EvaluationBenchmark

    benchmark = EvaluationBenchmark(str(DEFAULT_GROUND_TRUTH_PATH))
    questions = benchmark.ground_truth[:num_questions]
    if not questions:
        return {
            "metric": "Recall@5",
            "questions_evaluated": 0,
            "recall_at_5": 0.0,
            "citation_accuracy": 0.0,
            "detailed_results": {},
        }

    system_queries = [q.query for q in questions]
    system_responses = []
    for q in questions:
        ret = rag_pipeline.hybrid_retriever.retrieve(query=q.query, k=10, language=q.language)
        system_responses.append(
            {
                "retrieved_documents": [r.document_id for r in ret.results],
                "retrieved_chunks": [r.chunk_id for r in ret.results],
                "citations": [
                    {
                        "source": r.source or r.document_id,
                        "chunk_id": r.chunk_id,
                        "chunk_index": r.chunk_index,
                    }
                    for r in ret.results
                ],
                "abstention": len(ret.results) == 0,
                "answer": "",
            }
        )

    results = benchmark.run(system_queries, system_responses)
    return {
        "metric": "Recall@5",
        "questions_evaluated": len(questions),
        "recall_at_5": results.get("recall_at_5", 0.0),
        "citation_accuracy": results.get("citation_accuracy", 0.0),
        "detailed_results": results.get("detailed_results", {}),
    }


@router.post("/evaluation/run")
async def run_evaluation(
    questions: list = Form(...),
    expected_results: list = Form(...),
) -> dict:
    """Run evaluation benchmark with provided questions and ground truth."""
    from genba.evaluation import BenchmarkQuestion, DEFAULT_GROUND_TRUTH_PATH, EvaluationBenchmark

    benchmark = EvaluationBenchmark(str(DEFAULT_GROUND_TRUTH_PATH))
    if not benchmark.ground_truth:
        for idx, q in enumerate(questions):
            benchmark.add_question(
                BenchmarkQuestion(
                    id=f"q_{idx}",
                    query=str(q),
                    language="mixed",
                )
            )
    results = benchmark.run(questions, expected_results)
    return {
        "metric": "Evaluation Benchmark",
        "questions_total": len(questions),
        "recall_at_5": results.get("recall_at_5", 0.0),
        "citation_accuracy": results.get("citation_accuracy", 0.0),
        "detailed_results": results.get("detailed_results", {}),
    }


# --- Administration ---


@router.post("/admin/reindex")
async def reindex_documents(
    current_role: str = Depends(dep_current_role),
    vector_store: VectorStore = Depends(dep_vector_store),
    bm25_index: BM25Index = Depends(dep_bm25_index),
    embedder: MultilingualEmbedder = Depends(dep_embedder),
) -> dict:
    """Rebuild vector and BM25 indexes from all stored chunks (admin only)."""
    if current_role != "administrator":
        raise HTTPException(status_code=403, detail="Admin access required")

    stored_chunks = list(vector_store.chunk_metadata)
    stored_docs = dict(vector_store.document_map)

    bm25_index.clear()
    vector_store.chunk_metadata = []
    vector_store._init_faiss()

    if stored_chunks:
        contents = [c.get("content", "") for c in stored_chunks]
        embeddings = embedder.embed(contents)
        for chunk_meta, embedding in zip(stored_chunks, embeddings):
            doc_id = chunk_meta.get("document_id", "")
            chunk_id = chunk_meta.get("chunk_id", "")
            chunk_index = int(chunk_meta.get("chunk_index", 0))
            page = int(chunk_meta.get("page", 0))
            meta = chunk_meta.get("metadata", {}) or {}
            content = chunk_meta.get("content", "")

            vector_store.add_document(
                document_id=doc_id,
                chunks=[{"id": chunk_id, "index": chunk_index, "page": page}],
                embeddings=[embedding],
                chunk_contents=[content],
                chunk_metadata=[meta],
            )
            bm25_index.add_document(
                doc_id=doc_id,
                chunk_index=chunk_index,
                content=content,
                chunk_id=chunk_id,
                page=page,
                metadata=meta,
            )

    vector_store.document_map = stored_docs
    vector_store.save()
    bm25_index.save()

    return {
        "status": "ok",
        "documents": len(vector_store.document_map),
        "chunks_reindexed": len(vector_store.chunk_metadata),
    }


@router.get("/admin/stats")
async def admin_stats(
    current_role: str = Depends(dep_current_role),
    vector_store: VectorStore = Depends(dep_vector_store),
    bm25_index: BM25Index = Depends(dep_bm25_index),
) -> dict:
    """Get system statistics (admin only)."""
    if current_role != "administrator":
        raise HTTPException(status_code=403, detail="Admin access required")

    return {
        "documents": len(vector_store.document_map),
        "chunks_indexed": vector_store.index.ntotal if vector_store.index else 0,
        "bm25_docs": bm25_index.total_docs,
        "vector_dimension": vector_store.dimension,
        "settings": {
            "top_k": get_settings().top_k,
            "keyword_weight": get_settings().keyword_weight,
            "rrf_k": get_settings().rrf_k,
        },
    }
