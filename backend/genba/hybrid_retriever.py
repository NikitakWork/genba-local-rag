"""Hybrid retrieval combining BM25 and vector search for GENBA."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .bm25 import BM25Index
from .vector_store import MultilingualEmbedder, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A retrieved chunk with score and source info."""

    chunk_id: str
    document_id: str
    content: str
    score: float
    rank: int
    source: str = ""  # Source filename or identifier
    page: int = 0
    chunk_index: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Result from a retrieval operation."""

    query: str
    language: str  # "ja", "en", or "mixed"
    results: List[RetrievedChunk]
    total_found: int
    search_time: float = 0.0


class HybridRetriever:
    """Hybrid retriever combining BM25 keyword search and vector semantic search."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        embedder: MultilingualEmbedder,
        semantic_weight: float = 0.6,
        keyword_weight: float = 0.4,
        rrf_k: int = 60,
        use_reranker: bool = True,
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        self.rrf_k = rrf_k
        self.use_reranker = use_reranker

        # Initialize reranker if requested
        self.reranker_model = None
        if use_reranker:
            self._init_reranker()

    def _init_reranker(self) -> None:
        """Initialize cross-encoder reranker."""
        try:
            from sentence_transformers import CrossEncoder

            # Use a lightweight cross-encoder model
            self.reranker_model = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2", device=self.embedder.device
            )
            logger.info("Initialized cross-encoder reranker")
        except ImportError:
            logger.warning("sentence-transformers not available, skipping reranker")
            self.reranker_model = None
        except Exception as e:
            logger.error(f"Failed to initialize reranker: {e}")
            self.reranker_model = None

    def retrieve(
        self,
        query: str,
        k: int = 10,
        filters: Optional[dict] = None,
        language: str = "mixed",
        allowed_doc_ids: Optional[Set[str]] = None,
    ) -> RetrievalResult:
        """Perform hybrid retrieval."""
        import time

        start_time = time.time()
        fetch_k = max(k * 4, 20) if allowed_doc_ids is not None else k * 2

        # Step 1: Vector search (only when index has vectors)
        vector_results = []
        if self.vector_store.index is not None and self.vector_store.index.ntotal > 0:
            query_embedding = self.embedder.embed([query])[0]
            vector_results = self.vector_store.search(query_embedding, k=fetch_k)

        # Step 2: BM25 keyword search
        bm25_results = self.bm25_index.search(query, k=fetch_k)

        # Step 2.5: RBAC pre-filtering before fusion and reranking
        if allowed_doc_ids is not None:
            vector_results = [
                (score, meta)
                for score, meta in vector_results
                if meta.get("document_id") in allowed_doc_ids
            ]
            bm25_results = [
                (score, doc)
                for score, doc in bm25_results
                if doc.document_id in allowed_doc_ids
            ]

        # Step 3: Reciprocal Rank Fusion
        fused_results = self._rrf_fuse(vector_results, bm25_results, k=k * 2)

        # Step 4: Reranking (if available and enabled)
        if self.reranker_model is not None and len(fused_results) > 1:
            reranked = self._rerank(query, fused_results)[:k]
        else:
            reranked = fused_results[:k]

        # Step 5: Build result objects
        results = self._build_results(reranked, language)

        elapsed = time.time() - start_time

        return RetrievalResult(
            query=query,
            language=language,
            results=results,
            total_found=len(vector_results) + len(bm25_results),
            search_time=elapsed,
        )

    def _rrf_fuse(self, vector_results: list, bm25_results: list, k: int) -> list:
        """Reciprocal Rank Fusion of vector and BM25 results."""
        rrf_scores: Dict[str, float] = {}
        meta_by_key: Dict[str, dict] = {}

        # Process vector results
        for rank, (_, meta) in enumerate(vector_results):
            key = str(meta.get("chunk_id", f"vec_{rank}"))
            rrf_scores[key] = rrf_scores.get(key, 0.0) + self.semantic_weight / (
                self.rrf_k + rank + 1
            )
            if key not in meta_by_key:
                meta_by_key[key] = meta

        # Process BM25 results
        for rank, (_, doc) in enumerate(bm25_results):
            key = str(doc.chunk_id)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + self.keyword_weight / (
                self.rrf_k + rank + 1
            )
            if key not in meta_by_key:
                meta_by_key[key] = {
                    "chunk_id": key,
                    "content": doc.content,
                    "document_id": doc.document_id,
                    "chunk_index": doc.chunk_index,
                    "page": doc.page,
                    "metadata": doc.metadata,
                }

        # Sort by RRF score descending
        sorted_keys = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        return [(rrf_score, meta_by_key[key]) for key, rrf_score in sorted_keys[:k]]

    def _rerank(self, query: str, results: list) -> list:
        """Rerank results using cross-encoder."""
        if self.reranker_model is None:
            return results

        # Prepare pairs for reranking
        pairs = [(query, self._get_content(result)) for result in results]

        try:
            # Get reranking scores
            scores = self.reranker_model.predict(pairs)

            # Sort by rerank score descending and replace score with cross-encoder score
            scored_results = list(zip(scores, results))
            scored_results.sort(key=lambda x: float(x[0]), reverse=True)

            return [(float(new_score), meta) for new_score, (_, meta) in scored_results]
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return results

    def _get_content(self, result: tuple) -> str:
        """Get content from a reranking result."""
        if isinstance(result, tuple) and len(result) > 1:
            meta = result[1]
            if isinstance(meta, dict):
                return meta.get("content", "")
        return str(result)

    def _build_results(self, fused_results: list, language: str) -> list:
        """Build RetrievedChunk objects from fused results."""
        results = []
        for rank, (score, meta) in enumerate(fused_results):
            content = meta.get("content", "")
            chunk_id = meta.get("chunk_id", f"chunk_{rank}")
            document_id = meta.get("document_id", "")

            # Get source info from document map if available
            source = ""
            if document_id:
                doc_info = self.vector_store.get_document(document_id)
                if doc_info:
                    source = doc_info.get("filename", document_id)

            chunk_index = int(meta.get("chunk_index", 0))
            inner_meta = meta.get("metadata", {}) or {}
            page = int(meta.get("page", inner_meta.get("page", 0)))

            chunk = RetrievedChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                content=content,
                score=float(score),
                rank=rank + 1,
                source=source,
                page=page,
                chunk_index=chunk_index,
                metadata=inner_meta,
            )
            results.append(chunk)

        return results
