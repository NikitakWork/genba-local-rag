"""Shared dependency injection for GENBA API.

Consolidates global singletons and FastAPI dependencies in one place.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, status

from genba.bm25 import BM25Index
from genba.config import get_settings
from genba.hybrid_retriever import HybridRetriever
from genba.ingestion import DocumentIngestionPipeline
from genba.llm_adapter import BaseLLMAdapter, OllamaAdapter
from genba.rag_pipeline import RAGPipeline
from genba.tokenizer import JapaneseTokenizer
from genba.vector_store import MultilingualEmbedder, VectorStore, get_embedder

logger = logging.getLogger(__name__)


# --- Global singletons (initialized at startup) ---
_vector_store: Optional[VectorStore] = None
_bm25_index: Optional[BM25Index] = None
_hybrid_retriever: Optional[HybridRetriever] = None
_llm_adapter: Optional[BaseLLMAdapter] = None
_rag_pipeline: Optional[RAGPipeline] = None
_document_pipeline: Optional[DocumentIngestionPipeline] = None
_japanese_tokenizer: Optional[JapaneseTokenizer] = None
_embedder: Optional[MultilingualEmbedder] = None


# --- Getters / Setters ---

def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(dimension=768)
    return _vector_store


def set_vector_store(vs: VectorStore) -> None:
    global _vector_store
    _vector_store = vs


def get_bm25_index() -> BM25Index:
    global _bm25_index
    if _bm25_index is None:
        from pathlib import Path

        _bm25_index = BM25Index(index_path=Path("bm25_index.json"))
    return _bm25_index


def set_bm25_index(idx: BM25Index) -> None:
    global _bm25_index
    _bm25_index = idx


def get_hybrid_retriever() -> HybridRetriever:
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = HybridRetriever(
            vector_store=get_vector_store(),
            bm25_index=get_bm25_index(),
            embedder=get_embedder(),
            semantic_weight=get_settings().semantic_weight,
            keyword_weight=get_settings().keyword_weight,
            rrf_k=get_settings().rrf_k,
            use_reranker=True,
        )
    return _hybrid_retriever


def set_hybrid_retriever(hr: HybridRetriever) -> None:
    global _hybrid_retriever
    _hybrid_retriever = hr


def get_llm_adapter() -> BaseLLMAdapter:
    global _llm_adapter
    if _llm_adapter is None:
        settings = get_settings()
        if settings.offline_mode:
            from genba.llm.offline import DeterministicOfflineAdapter
            _llm_adapter = DeterministicOfflineAdapter(
                model="offline",
                fixtures_path=settings.fixtures_path,
            )
        else:
            _llm_adapter = OllamaAdapter(model=settings.default_model)
    return _llm_adapter


def set_llm_adapter(adapter: BaseLLMAdapter) -> None:
    global _llm_adapter
    _llm_adapter = adapter


def get_rag_pipeline() -> RAGPipeline:
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline(
            llm=get_llm_adapter(),
            vector_store=get_vector_store(),
            bm25_index=get_bm25_index(),
            embedder=get_embedder(),
            reranker=True,
            top_k=get_settings().top_k,
        )
    return _rag_pipeline


def set_rag_pipeline(rp: RAGPipeline) -> None:
    global _rag_pipeline
    _rag_pipeline = rp


def get_document_pipeline() -> DocumentIngestionPipeline:
    global _document_pipeline
    if _document_pipeline is None:
        _document_pipeline = DocumentIngestionPipeline()
    return _document_pipeline


def set_document_pipeline(dp: DocumentIngestionPipeline) -> None:
    global _document_pipeline
    _document_pipeline = dp


def get_japanese_tokenizer() -> JapaneseTokenizer:
    global _japanese_tokenizer
    if _japanese_tokenizer is None:
        _japanese_tokenizer = JapaneseTokenizer(use_sudachipy=True)
    return _japanese_tokenizer


def set_japanese_tokenizer(tok: JapaneseTokenizer) -> None:
    global _japanese_tokenizer
    _japanese_tokenizer = tok


def get_embedder_singleton() -> MultilingualEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = get_embedder()
    return _embedder


def set_embedder_singleton(emb: MultilingualEmbedder) -> None:
    global _embedder
    _embedder = emb


# --- Auth / RBAC ---

class UserRole(str):
    OPERATOR = "operator"
    TECHNICIAN = "technician"
    ADMINISTRATOR = "administrator"


ROLE_HIERARCHY = {
    UserRole.OPERATOR: [UserRole.OPERATOR],
    UserRole.TECHNICIAN: [UserRole.OPERATOR, UserRole.TECHNICIAN],
    UserRole.ADMINISTRATOR: [UserRole.OPERATOR, UserRole.TECHNICIAN, UserRole.ADMINISTRATOR],
}


def get_current_role(x_role: str = Header(default=UserRole.OPERATOR, alias="X-Role")) -> str:
    """Extract role from header.

    SECURITY: In production this MUST be replaced with validated JWT authentication.
    The X-Role header is client-supplied and TRUSTED HERE — any client can self-assign
    any role. This is acceptable ONLY in offline/dev mode (GENBA_DEV_MODE=1).
    """
    import os

    if os.getenv("GENBA_DEV_MODE", "0") != "1":
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Role-based access requires JWT authentication. Set GENBA_DEV_MODE=1 for offline/dev mode.",
        )
    role = x_role.lower()
    if role not in ROLE_HIERARCHY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Invalid role: {role}. Must be one of: {list(ROLE_HIERARCHY.keys())}",
        )
    return role


def check_role_access(user_role: str, document_role: str) -> bool:
    """Check if user role has access to document with given role."""
    allowed = ROLE_HIERARCHY.get(user_role, [])
    return document_role in allowed or user_role == UserRole.ADMINISTRATOR


# --- FastAPI Dependencies ---

def dep_vector_store() -> VectorStore:
    return get_vector_store()


def dep_bm25_index() -> BM25Index:
    return get_bm25_index()


def dep_hybrid_retriever() -> HybridRetriever:
    return get_hybrid_retriever()


def dep_llm_adapter() -> BaseLLMAdapter:
    return get_llm_adapter()


def dep_rag_pipeline() -> RAGPipeline:
    return get_rag_pipeline()


def dep_document_pipeline() -> DocumentIngestionPipeline:
    return get_document_pipeline()


def dep_japanese_tokenizer() -> JapaneseTokenizer:
    return get_japanese_tokenizer()


def dep_embedder() -> MultilingualEmbedder:
    return get_embedder_singleton()


def dep_current_role(role: str = Depends(get_current_role)) -> str:
    return role


# --- Lifespan ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    settings = get_settings()
    logger.info(f"Starting GENBA API on {settings.host}:{settings.port}")

    # Initialize components
    from pathlib import Path

    global _document_pipeline, _bm25_index, _vector_store, _hybrid_retriever, _embedder
    _document_pipeline = DocumentIngestionPipeline()
    _bm25_index = BM25Index(index_path=Path("bm25_index.json"))
    _vector_store = VectorStore(dimension=768)
    _embedder = get_embedder()

    # Set BM25 tokenizer
    _bm25_index.set_tokenizer(get_japanese_tokenizer())
    _bm25_index.load()

    # Initialize hybrid retriever
    _hybrid_retriever = HybridRetriever(
        vector_store=_vector_store,
        bm25_index=_bm25_index,
        embedder=_embedder,
        semantic_weight=settings.semantic_weight,
        keyword_weight=settings.keyword_weight,
        rrf_k=settings.rrf_k,
        use_reranker=True,
    )

    logger.info("GENBA API initialized")
    yield
    logger.info("Shutting down GENBA API")

    # Save indexes on shutdown
    try:
        _vector_store.save()
        logger.info("Vector store saved")
    except Exception as e:
        logger.error(f"Failed to save vector store: {e}")

    try:
        _bm25_index.save()
        logger.info("BM25 index saved")
    except Exception as e:
        logger.error(f"Failed to save BM25 index: {e}")