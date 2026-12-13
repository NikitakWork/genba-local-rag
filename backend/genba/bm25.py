"""BM25 keyword index for GENBA with Japanese tokenization support."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BM25Doc:
    """Document representation for BM25."""

    document_id: str
    chunk_id: str
    chunk_index: int
    content: str
    tokens: List[str] = field(default_factory=list)
    doc_len: int = 0
    token_set: Set[str] = field(default_factory=set)
    page: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        """Backward-compatible chunk identifier."""
        return self.chunk_id


class BM25Index:
    """BM25 index for keyword search with Japanese tokenization."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, index_path: Optional[Path] = None):
        self.k1 = k1
        self.b = b
        self.index_path = index_path
        self.documents: List[BM25Doc] = []
        self.doc_freq: Dict[str, int] = defaultdict(int)
        self.total_docs = 0
        self.avg_doc_len: float = 0.0
        self._tokenizer: Optional[object] = None

    def clear(self) -> None:
        """Reset all indexed documents and frequencies."""
        self.documents.clear()
        self.doc_freq.clear()
        self.total_docs = 0
        self.avg_doc_len = 0.0

    def set_tokenizer(self, tokenizer) -> None:
        """Set the tokenizer to use for adding documents."""
        self._tokenizer = tokenizer
        logger.info("BM25 tokenizer set")

    def add_document(
        self,
        doc_id: str,
        chunk_index: int,
        content: str,
        chunk_id: Optional[str] = None,
        page: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a document chunk to the BM25 index."""
        # Tokenize content
        if self._tokenizer is not None and hasattr(self._tokenizer, "tokenize"):
            tokens = self._tokenizer.tokenize(content)
        else:
            tokens = self._simple_tokenize(content)

        if not tokens:
            logger.warning(f"No tokens found for document {doc_id}/{chunk_index}")
            return

        # Build document
        doc_len = len(tokens)
        token_set = set(tokens)
        resolved_chunk_id = chunk_id or f"{doc_id}_{chunk_index}"

        bm25_doc = BM25Doc(
            document_id=doc_id,
            chunk_id=resolved_chunk_id,
            chunk_index=chunk_index,
            content=content,
            tokens=tokens,
            doc_len=doc_len,
            token_set=token_set,
            page=page,
            metadata=metadata or {},
        )

        self.documents.append(bm25_doc)

        # Update document frequencies
        for token in token_set:
            self.doc_freq[token] += 1

        self.total_docs = len(self.documents)

        if self.total_docs > 0:
            self.avg_doc_len = sum(d.doc_len for d in self.documents) / self.total_docs

        logger.info(f"Added BM25 doc {bm25_doc.chunk_id} (doc={doc_id}) with {doc_len} tokens")

    def _simple_tokenize(self, text: str) -> List[str]:
        """Simple tokenization as fallback: Japanese + alphanumeric."""
        if not text:
            return []

        tokens = []

        # Extract Japanese character sequences (filtering common particles)
        noisewords = {"の", "に", "を", "が", "は", "し", "れ", "い", "て"}
        jp_pattern = re.compile(r"[一-龯ぁ-んァ-ン]+")
        japanese_parts = jp_pattern.findall(text)
        for part in japanese_parts:
            for ch in part:
                if ch.strip() and ch not in noisewords:
                    tokens.append(ch)

        # Extract alphanumeric technical terms
        tech_pattern = re.compile(r"[a-zA-Z0-9_.-]+|[0-9]+")
        tech_parts = tech_pattern.findall(text)
        for part in tech_parts:
            if part.strip() and len(part) >= 2:
                tokens.append(part)

        return tokens

    def search(self, query: str, k: int = 10) -> List[tuple[float, BM25Doc]]:
        """BM25 search returning ranked documents with scores."""
        if self.total_docs == 0:
            return []

        # Tokenize query
        if self._tokenizer is not None and hasattr(self._tokenizer, "tokenize"):
            query_tokens = self._tokenizer.tokenize(query)
        else:
            query_tokens = self._simple_tokenize(query)

        if not query_tokens:
            return []

        # BM25 parameters
        k1 = self.k1
        b = self.b

        # IDF calculation
        idf: Dict[str, float] = {}
        for token, df in self.doc_freq.items():
            # Standard IDF formula
            idf[token] = np.log((self.total_docs - df + 0.5) / (df + 0.5) + 1.0)

        # Score each document
        scores: Dict[str, float] = {}
        for doc in self.documents:
            doc_score = 0.0
            doc_token_count = {}

            # Count term frequencies in document
            for token in doc.tokens:
                doc_token_count[token] = doc_token_count.get(token, 0) + 1

            # BM25 score for each query term
            for query_token in query_tokens:
                if query_token not in self.doc_freq:
                    continue

                idf_val = idf.get(query_token, 0.0)
                tf = doc_token_count.get(query_token, 0)

                # BM25 formula
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * doc.doc_len / self.avg_doc_len)

                if denominator > 0:
                    doc_score += idf_val * (numerator / denominator)

            if doc_score > 0:
                scores[doc.chunk_id] = doc_score

        # Sort by score descending
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        doc_by_chunk = {d.chunk_id: d for d in self.documents}

        # Return (score, doc) pairs
        results = []
        for chunk_id, score in sorted_docs[:k]:
            doc = doc_by_chunk.get(chunk_id)
            if doc:
                results.append((float(score), doc))

        return results

    def get_documents(self) -> List[BM25Doc]:
        """Get all indexed documents."""
        return self.documents.copy()

    def get_statistics(self) -> dict:
        """Get BM25 index statistics."""
        return {
            "total_documents": self.total_docs,
            "average_doc_length": round(self.avg_doc_len, 2)
            if self.avg_doc_len > 0
            else 0,
            "vocabulary_size": len(self.doc_freq),
            "index_type": "BM25",
        }

    def save(self, path: Optional[Path] = None) -> None:
        """Persist BM25 index to JSON atomically."""
        target = path or self.index_path
        if target is None:
            return
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.tmp")
        payload = {
            "k1": self.k1,
            "b": self.b,
            "documents": [
                {
                    "document_id": d.document_id,
                    "chunk_id": d.chunk_id,
                    "chunk_index": d.chunk_index,
                    "content": d.content,
                    "tokens": d.tokens,
                    "page": d.page,
                    "metadata": d.metadata,
                }
                for d in self.documents
            ],
        }
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, target)

    def load(self, path: Optional[Path] = None) -> None:
        """Load BM25 index from JSON if it exists."""
        target = path or self.index_path
        if target is None:
            return
        target = Path(target)
        if not target.exists():
            return
        try:
            with target.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            self.k1 = float(payload.get("k1", self.k1))
            self.b = float(payload.get("b", self.b))
            self.clear()
            for item in payload.get("documents", []):
                tokens = list(item.get("tokens", []))
                doc = BM25Doc(
                    document_id=item["document_id"],
                    chunk_id=item["chunk_id"],
                    chunk_index=int(item.get("chunk_index", 0)),
                    content=item.get("content", ""),
                    tokens=tokens,
                    doc_len=len(tokens),
                    token_set=set(tokens),
                    page=int(item.get("page", 0)),
                    metadata=item.get("metadata", {}),
                )
                self.documents.append(doc)
                for tok in doc.token_set:
                    self.doc_freq[tok] += 1
            self.total_docs = len(self.documents)
            if self.total_docs > 0:
                self.avg_doc_len = sum(d.doc_len for d in self.documents) / self.total_docs
            logger.info(f"Loaded BM25 index: {self.total_docs} chunks")
        except Exception as e:
            logger.error(f"Failed to load BM25 index from {target}: {e}")
