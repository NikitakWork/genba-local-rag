"""Core RAG pipeline for GENBA: retrieval → reranking → evidence-grounded generation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Set

from genba.bm25 import BM25Index
from genba.config import get_settings
from genba.hybrid_retriever import HybridRetriever, RetrievedChunk
from genba.llm_adapter import (
    BaseLLMAdapter,
    EvidenceGroundedPrompt,
    Message,
)
from genba.tokenizer import get_tokenizer
from genba.vector_store import MultilingualEmbedder, VectorStore

_STOP_TERMS = {
    "の", "に", "を", "が", "は", "で", "と", "も", "へ", "や", "か",
    "て", "た", "だ", "な", "について", "する", "した", "です", "ます",
    "、", "。", "？", "?", "！", "!", ".", ",", "（", "）", "(", ")",
}

logger = logging.getLogger(__name__)


@dataclass
class PipelineState:
    """State of the GENBA RAG pipeline."""

    question: str
    language: str = "mixed"  # "ja", "en", or "mixed"
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    reranked_chunks: List[RetrievedChunk] = field(default_factory=list)
    answer: str = ""
    citations: list = field(default_factory=list)
    abstention: bool = False
    gaps: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class GenerationMode:
    """Modes for LLM generation."""

    EVIDENCE_GROUNDED = "evidence_grounded"  # Answer based on retrieved sources
    ABSTAIN_IF_INSUFFICIENT = "abstain_if_insufficient"  # Don't hallucinate
    MULTILINGUAL = "multilingual"  # Generate in user's language


class RAGPipeline:
    """Full RAG pipeline: retrieval → reranking → evidence-grounded generation."""

    def __init__(
        self,
        llm: BaseLLMAdapter,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        embedder: MultilingualEmbedder,
        reranker: bool = True,
        top_k: int = 10,
    ):
        self.llm = llm
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder

        # Initialize hybrid retriever
        self.hybrid_retriever = HybridRetriever(
            vector_store=vector_store,
            bm25_index=bm25_index,
            embedder=embedder,
            semantic_weight=get_settings().semantic_weight,
            keyword_weight=get_settings().keyword_weight,
            rrf_k=get_settings().rrf_k,
            use_reranker=reranker,
        )

        self.top_k = top_k
        self.generation_mode = GenerationMode.EVIDENCE_GROUNDED
        self.tokenizer = get_tokenizer()

    def _tokenize_content_terms(self, text: str) -> Set[str]:
        """Tokenize Japanese/English text into normalized content terms."""
        if not text:
            return set()
        tokens = self.tokenizer.tokenize(text)
        terms: Set[str] = set()
        for tok in tokens:
            norm = tok.strip().lower()
            if not norm or norm in _STOP_TERMS:
                continue
            terms.add(norm)
        return terms

    def run(
        self,
        question: str,
        k: Optional[int] = None,
        language: str = "mixed",
        allowed_doc_ids: Optional[Set[str]] = None,
    ) -> PipelineState:
        """Run the full RAG pipeline on a question."""
        if k is None:
            k = self.top_k

        state = PipelineState(
            question=question,
            language=language,
        )

        # Step 1: Hybrid retrieval (with RBAC pre-filter when provided)
        logger.info(
            f"Retrieving for question (language={language}): {question[:80]}..."
        )
        retrieval_result = self.hybrid_retriever.retrieve(
            query=question,
            k=k,
            language=language,
            allowed_doc_ids=allowed_doc_ids,
        )
        state.retrieved_chunks = retrieval_result.results

        logger.info(f"Retrieved {len(state.retrieved_chunks)} chunks")

        # Step 2: Check if evidence is INSUFFICIENT (should abstain)
        state.abstention = self._check_evidence_insufficiency(
            state.retrieved_chunks, question
        )

        if state.abstention:
            state.answer = EvidenceGroundedPrompt.build_abstention_message(
                language=language,
                question=question,
            )
            state.citations = []
            return state

        # Step 3: Reranking (already done inside hybrid_retriever, but we can re-apply)
        # The reranking is performed inside HybridRetriever.retrieve()

        # Step 4: Build evidence-grounded prompt and generate answer
        state.answer = self._generate_answer(
            question=question,
            retrieval_results=state.retrieved_chunks,
            language=language,
        )

        # Detect model-level abstention if the LLM explicitly refused due to missing evidence
        if self._is_model_abstention(state.answer):
            state.abstention = True
            state.citations = []
            return state

        # Step 5: Extract citations from the answer and sources
        state.citations = self._extract_citations(state.retrieved_chunks)

        # Step 6: Identify gaps
        state.gaps = self._identify_gaps(question, state.retrieved_chunks)

        return state

    def _check_evidence_insufficiency(
        self, chunks: List[RetrievedChunk], question: str
    ) -> bool:
        """Check if retrieved chunks contain INSUFFICIENT evidence for the question.

        Returns True if we should ABSTAIN (insufficient evidence).
        """
        if not chunks:
            return True  # No chunks = insufficient evidence = abstain

        total_content = " ".join(chunk.content for chunk in chunks)
        question_tokens = self._tokenize_content_terms(question)
        content_tokens = self._tokenize_content_terms(total_content)

        if not question_tokens:
            return True

        overlap = len(question_tokens & content_tokens)
        if overlap == 0:
            q_stems = {t[:4] for t in question_tokens if len(t) >= 5}
            c_stems = {t[:4] for t in content_tokens if len(t) >= 5}
            overlap = len(q_stems & c_stems)

        sparsity = overlap / max(len(question_tokens), 1)
        max_score = max((c.score for c in chunks), default=0.0)

        if overlap == 0 and max_score < 0.5:
            return True

        if len(question_tokens) >= 4 and overlap <= 1 and max_score < 0.5:
            return True

        return sparsity <= 0.15 and len(chunks) < 3 and max_score < 0.5

    @staticmethod
    def _is_model_abstention(answer: str) -> bool:
        """Detect explicit abstention phrases in LLM output."""
        if not answer:
            return True
        lowered = answer.lower()
        markers = (
            "недостаточно данных",
            "недостаточно сведений",
            "недостаточно информации",
            "нет информации",
            "отсутствует информация",
            "невозможно ответить",
            "не содержится информация",
            "не содержит информации",
            "не содержат информации",
            "не упоминается",
            "не упоминаются",
            "insufficient evidence",
            "no sufficient evidence",
            "not enough information",
            "cannot answer",
            "does not mention",
            "十分な根拠を確認できませんでした",
        )
        return any(m in lowered for m in markers)

    def _generate_answer(
        self,
        question: str,
        retrieval_results: List[RetrievedChunk],
        language: str = "mixed",
    ) -> str:
        """Generate evidence-grounded answer."""
        # Build the evidence-grounded prompt
        prompt = EvidenceGroundedPrompt.build_answer_prompt(
            question=question,
            retrieval_results=retrieval_results,
            language=language,
        )

        # Prepare messages
        messages = [Message(role="user", content=prompt)]

        # Generate completion
        completion = self.llm.complete(messages, temperature=0.0)

        return completion.content

    def _extract_citations(self, retrieval_results: List[RetrievedChunk]) -> list:
        """Extract citations from retrieval results."""
        citations = []
        for i, result in enumerate(retrieval_results, 1):
            doc_info = getattr(result, "source", "") or ""
            if not doc_info and hasattr(result, "document") and result.document:
                doc_info = (
                    result.document.doc_id[:8] if result.document.doc_id else "unknown"
                )
            elif not doc_info:
                doc_info = getattr(result, "document_id", "") or "unknown"

            full_content = result.content or ""
            citations.append(
                {
                    "source": doc_info,
                    "document_id": getattr(result, "document_id", ""),
                    "page": getattr(result, "page", 0),
                    "chunk_index": getattr(result, "chunk_index", 0),
                    "rank": i,
                    "score": round(float(getattr(result, "score", 0.0)), 4),
                    "content": full_content[:1200],
                    "content_snippet": full_content[:220] + "..."
                    if len(full_content) > 220
                    else full_content,
                }
            )
        return citations

    def _identify_gaps(
        self, question: str, retrieval_results: List[RetrievedChunk]
    ) -> list:
        """Identify evidence gaps in the retrieved information."""
        gaps = []

        if not retrieval_results:
            gaps.append(
                {
                    "question": question,
                    "description": "No relevant documents found to answer the question.",
                    "suggested_sources": [
                        "Technical manuals, maintenance guides, equipment specifications"
                    ],
                }
            )
            return gaps

        # Check if we have at least 2-3 chunks from different sources
        doc_ids = set(getattr(r, "document_id", "") for r in retrieval_results)

        if len(doc_ids) < 2:
            gaps.append(
                {
                    "question": question,
                    "description": "Limited document coverage - only one source document retrieved. "
                    "Additional sources may provide more complete evidence.",
                    "suggested_sources": [
                        "Related maintenance manuals, equipment specifications, "
                        "technical datasheets"
                    ],
                }
            )

        # Check for key technical terms that aren't covered
        question_terms = self._tokenize_content_terms(question)
        all_content = " ".join(r.content for r in retrieval_results)
        content_terms = self._tokenize_content_terms(all_content)
        missing_terms = sorted(question_terms - content_terms)

        if missing_terms:
            gaps.append(
                {
                    "question": question,
                    "description": f"Technical terms not fully covered in retrieved sources: "
                    f"{', '.join(missing_terms[:5])}",
                    "suggested_sources": [
                        "Equipment manuals, parts catalogs, technical specifications"
                    ],
                }
            )

        return gaps
