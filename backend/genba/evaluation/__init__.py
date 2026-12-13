"""Evaluation benchmark for GENBA RAG system.

Implements Recall@5, Citation Accuracy, and error analysis for
assessing retrieval and generation quality.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from genba.tokenizer import get_tokenizer

DEFAULT_GROUND_TRUTH_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "benchmark_ground_truth.json"
)

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkQuestion:
    """A single benchmark question with ground truth."""

    id: str
    query: str
    language: str  # "ja", "en", "mixed"
    expected_documents: List[str] = field(default_factory=list)  # Document IDs
    expected_pages: List[int] = field(default_factory=list)  # Page numbers
    expected_chunks: List[str] = field(default_factory=list)  # Chunk IDs
    expected_answer: str = ""  # Expected answer text
    expected_abstention: bool = False  # Whether answer should be abstention
    required_role: str = "operator"  # Minimum role to access docs
    category: str = (
        "general"  # e.g., "equipment_failure", "maintenance", "specification"
    )


@dataclass
class EvaluationResult:
    """Results of evaluating one question."""

    question_id: str
    query: str
    language: str
    recall_at_1: bool = False
    recall_at_5: bool = False
    recall_at_10: bool = False
    citation_accuracy: float = 0.0  # 0.0-1.0
    answer_correctness: float = 0.0  # 0.0-1.0
    abstention_correct: bool = False  # Was abstention correct?
    retrieved_documents: List[str] = field(default_factory=list)  # Retrieved doc IDs
    retrieved_chunks: List[str] = field(default_factory=list)  # Retrieved chunk IDs
    citations: List[Dict] = field(default_factory=list)
    error_type: Optional[str] = None  # e.g., "missing_source", "incorrect_answer"
    retrieved_answer: str = ""  # What the system answered


class EvaluationBenchmark:
    """Benchmark evaluation for GENBA RAG system."""

    def __init__(self, ground_truth_path: Optional[str] = None):
        self.ground_truth: List[BenchmarkQuestion] = []
        self.evaluation_history: List[EvaluationResult] = []

        if ground_truth_path:
            self.load_ground_truth(ground_truth_path)

    def load_ground_truth(self, path: str) -> None:
        """Load ground truth questions from JSON file."""
        ground_file = Path(path)
        if not ground_file.exists():
            logger.warning(f"Ground truth file not found: {path}")
            return

        try:
            with ground_file.open("r", encoding="utf-8") as f:
                data = json.load(f)

            for item in data:
                question = BenchmarkQuestion(
                    id=item.get("id", ""),
                    query=item.get("query", ""),
                    language=item.get("language", "en"),
                    expected_documents=item.get("expected_documents", []),
                    expected_pages=item.get("expected_pages", []),
                    expected_chunks=item.get("expected_chunks", []),
                    expected_answer=item.get("expected_answer", ""),
                    expected_abstention=item.get("expected_abstention", False),
                    required_role=item.get("required_role", "operator"),
                    category=item.get("category", "general"),
                )
                self.ground_truth.append(question)

            logger.info(
                f"Loaded {len(self.ground_truth)} benchmark questions from {path}"
            )
        except Exception as e:
            logger.error(f"Failed to load ground truth: {e}")

    def add_question(self, question: BenchmarkQuestion) -> None:
        """Add a single benchmark question."""
        self.ground_truth.append(question)

    def set_questions(self, questions: List[BenchmarkQuestion]) -> None:
        """Set the entire ground truth list."""
        self.ground_truth = questions

    def run(
        self, system_queries: List[str], system_responses: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Run evaluation benchmark.

        Args:
            system_queries: List of query strings sent to the system
            system_responses: List of system response dicts with results

        Returns:
            Dictionary with aggregate metrics and detailed results.
        """
        if len(system_queries) != len(system_responses):
            logger.error("Mismatch between queries and responses counts")
            return {"error": "Mismatch between queries and responses"}

        results = []
        total_recall_at_5 = 0.0
        total_citation_accuracy = 0.0
        total_abstention_correct = 0

        for i, (query, response) in enumerate(zip(system_queries, system_responses)):
            if i >= len(self.ground_truth):
                break

            ground_truth_question = self.ground_truth[i]
            result = self._evaluate_question(ground_truth_question, query, response)
            results.append(result)

            total_recall_at_5 += result.recall_at_5
            total_citation_accuracy += result.citation_accuracy
            if result.abstention_correct:
                total_abstention_correct += 1

        n = len(results)
        if n > 0:
            avg_recall_at_5 = total_recall_at_5 / n
            avg_citation_accuracy = total_citation_accuracy / n
            avg_abstention_correct = total_abstention_correct / n
        else:
            avg_recall_at_5 = 0.0
            avg_citation_accuracy = 0.0
            avg_abstention_correct = 0.0

        # Aggregate detailed results
        detailed = {
            "per_question": [self._result_to_dict(r) for r in results],
            "summary": {
                "recall_at_5": round(avg_recall_at_5, 4),
                "citation_accuracy": round(avg_citation_accuracy, 4),
                "abstention_accuracy": round(avg_abstention_correct, 4),
                "total_questions": n,
                "total_ground_truth": len(self.ground_truth),
            },
        }

        # Store in history
        self.evaluation_history.extend(results)

        return {
            "metric": "Evaluation Benchmark",
            "recall_at_5": avg_recall_at_5,
            "citation_accuracy": avg_citation_accuracy,
            "abstention_accuracy": avg_abstention_correct,
            "detailed_results": detailed,
        }

    def _evaluate_question(
        self, ground_truth: BenchmarkQuestion, query: str, response: Dict[str, Any]
    ) -> EvaluationResult:
        """Evaluate a single question against ground truth."""
        result = EvaluationResult(
            question_id=ground_truth.id,
            query=query,
            language=ground_truth.language,
            retrieved_documents=response.get("retrieved_documents", []),
            retrieved_chunks=response.get("retrieved_chunks", []),
            citations=response.get("citations", []),
            retrieved_answer=response.get("answer", ""),
        )

        retrieved_docs_all = result.retrieved_documents
        expected_docs = set(ground_truth.expected_documents)
        expected_chunks = set(ground_truth.expected_chunks)

        # Recall@1 / @5 / @10 with proper top-k slicing
        result.recall_at_1 = bool(set(retrieved_docs_all[:1]) & expected_docs)
        result.recall_at_5 = bool(set(retrieved_docs_all[:5]) & expected_docs)
        result.recall_at_10 = bool(set(retrieved_docs_all[:10]) & expected_docs)
        retrieved_docs = set(retrieved_docs_all)

        # Citation Accuracy: Check if retrieved citations match expected sources
        result.citation_accuracy = self._calculate_citation_accuracy(
            result.citations, expected_docs, expected_chunks
        )

        # Answer correctness (tokenized overlap for Japanese & English)
        retrieved_answer = result.retrieved_answer.lower()
        expected_answer = ground_truth.expected_answer.lower()
        actual_abstention = bool(response.get("abstention", False))
        result.abstention_correct = bool(ground_truth.expected_abstention) == actual_abstention

        if not ground_truth.expected_abstention and ground_truth.expected_answer:
            tokenizer = get_tokenizer()
            expected_facts = {t.lower() for t in tokenizer.tokenize(expected_answer) if t.strip()}
            retrieved_facts = {t.lower() for t in tokenizer.tokenize(retrieved_answer) if t.strip()}
            overlap = len(expected_facts & retrieved_facts)
            result.answer_correctness = min(overlap / max(len(expected_facts), 1), 1.0)
        elif ground_truth.expected_abstention and actual_abstention:
            result.answer_correctness = 1.0  # Abstention is correct
        else:
            result.answer_correctness = 0.0

        # Determine error type
        if not retrieved_docs and not ground_truth.expected_abstention:
            result.error_type = "missing_source"
        elif not ground_truth.expected_abstention and result.citation_accuracy < 0.3:
            result.error_type = "incorrect_citation"
        elif ground_truth.expected_abstention and not response.get("abstention", False):
            result.error_type = "unnecessary_answer"
        else:
            result.error_type = None

        return result

    def _calculate_citation_accuracy(
        self, citations: List[Dict], expected_docs: set, expected_chunks: set
    ) -> float:
        """Calculate citation accuracy score (0.0-1.0)."""
        if not citations:
            return 0.0 if expected_docs or expected_chunks else 1.0

        accurate_citations = 0
        total_citations = len(citations)

        for citation in citations:
            citation_source = str(citation.get("source", ""))
            citation_chunk_id = str(citation.get("chunk_id", ""))
            citation_chunk_idx = str(citation.get("chunk_index", ""))

            # Check if this citation matches expected
            source_match = (
                any(doc in citation_source for doc in expected_docs)
                if expected_docs
                else False
            )
            chunk_match = (
                (citation_chunk_id in expected_chunks or citation_chunk_idx in expected_chunks)
                if expected_chunks
                else False
            )

            if source_match or chunk_match:
                accurate_citations += 1

        return accurate_citations / total_citations if total_citations > 0 else 0.0

    def _result_to_dict(self, result: EvaluationResult) -> Dict[str, Any]:
        """Convert EvaluationResult to dictionary."""
        return {
            "question_id": result.question_id,
            "recall_at_1": result.recall_at_1,
            "recall_at_5": result.recall_at_5,
            "recall_at_10": result.recall_at_10,
            "citation_accuracy": result.citation_accuracy,
            "answer_correctness": result.answer_correctness,
            "abstention_correct": result.abstention_correct,
            "error_type": result.error_type,
        }


def run_evaluation_benchmark(
    questions: List[BenchmarkQuestion],
    system_queries: List[str],
    system_responses: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Convenience function to run evaluation benchmark."""
    benchmark = EvaluationBenchmark()
    benchmark.set_questions(questions)
    return benchmark.run(system_queries, system_responses)
