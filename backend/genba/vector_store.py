"""Vector store and multilingual embeddings for GENBA."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

from genba.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingResult:
    """Result from embedding generation."""

    embedding: List[float]
    text: str
    metadata: dict = None


@dataclass
class RetrievalResult:
    """Result from a retrieval operation."""

    query: str
    language: str  # "ja", "en", or "mixed"
    results: list
    total_found: int
    search_time: float = 0.0


class MultilingualEmbedder:
    """Multilingual embedding generator using transformers."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "cpu",
        lazy: bool = True,
    ):
        self.model_name = model_name or get_settings().embedding_model
        self.device = device
        self._model = None
        self._tokenizer = None
        self._dimension = 768
        self._load_error: Optional[Exception] = None
        self._load_attempted = False

        if not lazy:
            self._load_model()

    @property
    def is_loaded(self) -> bool:
        """Return True if model and tokenizer are loaded."""
        return self._model is not None and self._tokenizer is not None

    def _load_model(self) -> None:
        """Load the embedding model."""
        self._load_attempted = True
        self._load_error = None
        try:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=False
            )
            self._model = AutoModel.from_pretrained(self.model_name, trust_remote_code=False).to(
                self.device
            )
            self._model.eval()
            # Get dimension from config
            self._dimension = self._model.config.hidden_size
            logger.info(
                f"Loaded multilingual embedding model: {self.model_name} "
                f"(dimension={self._dimension})"
            )
        except Exception as e:
            logger.error(f"Failed to load embedding model {self.model_name}: {e}")
            self._model = None
            self._tokenizer = None
            self._load_error = e

    def embed(self, texts: list) -> list:
        """Generate embeddings for a list of texts."""
        if not texts:
            return []

        if not self.is_loaded and not self._load_attempted:
            self._load_model()

        if not self.is_loaded:
            raise RuntimeError(
                f"Embedding model '{self.model_name}' is not available: {self._load_error}"
            )

        try:
            import torch

            # Tokenize and encode
            self._model.eval()
            with torch.no_grad():
                inputs = self._tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self._model(**inputs)

                # Mean pooling
                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]
                input_mask_expanded = (
                    attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                )
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                embeddings = sum_embeddings / sum_mask

            # Normalize
            embeddings = embeddings.cpu().numpy()
            embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)

            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise RuntimeError(f"Embedding generation failed: {e}") from e


class VectorStore:
    """FAISS-based vector store for semantic search with multilingual support."""

    def __init__(self, dimension: int = 768, index_path: Optional[Path] = None):
        self.dimension = dimension
        self.index_path = index_path or Path("vector_index.faiss")
        self.metadata_path = self.index_path.with_suffix(".json")

        # FAISS index
        self.index = None
        self._init_faiss()

        # Metadata storage: list of dicts with chunk info
        self.chunk_metadata: list = []
        self.document_map: dict = {}

        # Load if exists
        self._load()

    def _init_faiss(self) -> None:
        """Initialize FAISS index."""
        try:
            # IndexFlatIP for inner product (cosine when vectors are normalized)
            self.index = faiss.IndexFlatIP(self.dimension)
        except Exception as e:
            logger.warning(f"FAISS initialization error: {e}")
            self.index = None

    def _load(self) -> None:
        """Load index and metadata from disk."""
        if self.index is None:
            return

        if self.index_path.exists() and self.metadata_path.exists():
            try:
                loaded_index = faiss.read_index(str(self.index_path))
                with self.metadata_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                self.index = loaded_index
                self.chunk_metadata = data.get("chunks", [])
                self.document_map = data.get("documents", {})
                logger.info(f"Loaded vector store: {self.index.ntotal} vectors")
            except Exception as e:
                logger.error(f"Failed to load vector store: {e}")
                self.chunk_metadata = []
                self.document_map = {}
                self._init_faiss()

    def save(self) -> None:
        """Save index and metadata to disk atomically."""
        if self.index is None:
            return

        try:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_index = self.index_path.with_name(f"{self.index_path.name}.tmp")
            tmp_meta = self.metadata_path.with_name(f"{self.metadata_path.name}.tmp")

            faiss.write_index(self.index, str(tmp_index))
            with tmp_meta.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "chunks": self.chunk_metadata,
                        "documents": self.document_map,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            os.replace(tmp_index, self.index_path)
            os.replace(tmp_meta, self.metadata_path)
            logger.info(f"Saved vector store: {self.index.ntotal} vectors")
        except Exception as e:
            logger.error(f"Failed to save vector store: {e}")

    def _extract_chunk_info(
        self, chunk, i: int, chunk_contents: list, chunk_metadata: list
    ) -> dict:
        """Extract chunk info from either dict or dataclass."""
        if hasattr(chunk, "chunk_id"):  # dataclass
            chunk_id = chunk.chunk_id
            chunk_index = chunk.chunk_index
            page = getattr(chunk, "page_number", 0)
        else:  # dict
            chunk_id = str(chunk.get("id", f"chunk_{i}"))
            chunk_index = chunk.get("index", i)
            page = chunk.get("page", 0)

        content = chunk_contents[i] if i < len(chunk_contents) else ""
        metadata = chunk_metadata[i] if i < len(chunk_metadata) else {}

        return {
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "page": page or metadata.get("page", 0),
            "content": content,
            "metadata": metadata,
        }

    def add_document(
        self,
        document_id: str,
        chunks: list,
        embeddings: list,
        chunk_contents: list,
        chunk_metadata: list,
        document_info: dict = None,
    ) -> None:
        """Add document chunks to the vector store with embeddings.

        Args:
            chunks: List of either dict with 'id'/'index' or dataclass with chunk_id/chunk_index
        """
        if self.index is None:
            logger.warning("Vector store index not initialized, skipping")
            return

        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings count must match chunks count")

        # Normalize embeddings for cosine similarity
        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)

        # Add to FAISS index
        self.index.add(vectors)

        # Store metadata
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            meta = self._extract_chunk_info(chunk, i, chunk_contents, chunk_metadata)
            meta["document_id"] = document_id
            self.chunk_metadata.append(meta)

        # Store document map
        if document_info:
            self.document_map[document_id] = document_info

        logger.info(f"Added {len(chunks)} chunks to vector store")

    def search(self, query_embedding: list, k: int = 10) -> list:
        """Search for similar chunks."""
        if self.index is None or self.index.ntotal == 0:
            return []

        # Normalize query embedding
        query_vec = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vec)

        # Search
        scores, indices = self.index.search(query_vec, min(k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunk_metadata):
                meta = self.chunk_metadata[idx]
                results.append((float(score), meta))

        return results

    def get_document(self, doc_id: str) -> Optional[dict]:
        """Get document by ID."""
        return self.document_map.get(doc_id)

    def get_chunk_content(self, chunk_meta: dict) -> str:
        """Get chunk content from metadata."""
        return chunk_meta.get("content", "")

    def get_statistics(self) -> dict:
        """Get vector store statistics."""
        if self.index is None:
            return {"total_vectors": 0, "dimension": self.dimension}

        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "document_count": len(self.document_map),
        }


def get_embedder() -> MultilingualEmbedder:
    """Get multilingual embedder instance."""
    return MultilingualEmbedder(model_name=get_settings().embedding_model, device="cpu", lazy=True)
