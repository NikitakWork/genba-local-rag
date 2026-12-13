"""Functional tests for GENBA core modules (VectorStore, BM25, RRF, Japanese RAG, Ingestion, Evaluation)."""

from __future__ import annotations

import typing
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from genba.bm25 import BM25Doc, BM25Index
from genba.config import get_settings
from genba.evaluation import BenchmarkQuestion, EvaluationBenchmark
from genba.hybrid_retriever import HybridRetriever
from genba.ingestion import DocumentIngestionPipeline
from genba.llm.offline import DeterministicOfflineAdapter
from genba.llm_adapter import OllamaAdapter, get_default_llm
from genba.rag_pipeline import RAGPipeline
from genba.vector_store import MultilingualEmbedder, VectorStore


class _FakeEmbedder:
    """Deterministic unit-norm 768-d embedder for offline tests."""

    device = "cpu"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for idx, text in enumerate(texts):
            vec = np.zeros(768, dtype=np.float32)
            # Hash text deterministically into first 64 dims
            for ch_i, ch in enumerate(text):
                vec[(ord(ch) + ch_i) % 64] += 1.0
            if np.linalg.norm(vec) == 0:
                vec[idx % 64] = 1.0
            vec = vec / np.linalg.norm(vec)
            vectors.append(vec.tolist())
        return vectors


def test_vector_store_json_save_load_roundtrip(tmp_path: Path):
    idx_path = tmp_path / "test_index.faiss"
    vs = VectorStore(dimension=768, index_path=idx_path)

    emb = _FakeEmbedder().embed(["油圧ポンプの圧力が低下した場合の確認項目"])
    vs.add_document(
        document_id="doc_hyd_001",
        chunks=[{"id": "chunk_hyd_0", "index": 0, "page": 14}],
        embeddings=emb,
        chunk_contents=["油圧ポンプの圧力が低下した場合、吸入フィルターを確認してください。"],
        chunk_metadata=[{"page": 14}],
        document_info={"filename": "hydraulic.pdf", "role": "operator"},
    )
    vs.save()

    assert idx_path.exists()
    assert idx_path.with_suffix(".json").exists()

    vs_reloaded = VectorStore(dimension=768, index_path=idx_path)
    assert vs_reloaded.index is not None
    assert vs_reloaded.index.ntotal == 1
    assert vs_reloaded.document_map["doc_hyd_001"]["filename"] == "hydraulic.pdf"

    hits = vs_reloaded.search(emb[0], k=3)
    assert len(hits) == 1
    assert hits[0][1]["chunk_id"] == "chunk_hyd_0"
    assert hits[0][1]["page"] == 14


def test_multilingual_embedder_raises_instead_of_silent_zeros():
    embedder = MultilingualEmbedder(model_name="nonexistent/invalid-model-xyz", lazy=True)
    embedder._load_attempted = True
    embedder._load_error = RuntimeError("offline")
    with pytest.raises(RuntimeError, match="not available"):
        embedder.embed(["test"])


def test_bm25_type_hints_and_json_persistence(tmp_path: Path):
    hints = typing.get_type_hints(BM25Doc)
    assert "token_set" in hints

    bm25_path = tmp_path / "bm25.json"
    idx = BM25Index(index_path=bm25_path)
    idx.add_document(
        doc_id="doc_hyd_001",
        chunk_index=0,
        content="油圧ポンプの圧力が低下した場合、吸入フィルターの詰まりを確認します。",
        chunk_id="chunk_hyd_0",
        page=14,
    )
    idx.save()
    assert bm25_path.exists()

    idx2 = BM25Index(index_path=bm25_path)
    idx2.load()
    assert idx2.total_docs == 1
    hits = idx2.search("油圧ポンプ 圧力低下", k=5)
    assert len(hits) == 1
    score, doc = hits[0]
    assert score > 0
    assert doc.chunk_id == "chunk_hyd_0"
    assert doc.document_id == "doc_hyd_001"


def test_bm25_simple_tokenize_filters_japanese_particles():
    idx = BM25Index()
    tokens = idx._simple_tokenize("油圧のポンプに圧力をかける")
    assert "の" not in tokens
    assert "に" not in tokens
    assert "を" not in tokens
    assert "油" in tokens


def test_hybrid_retriever_rrf_deduplication_and_rerank_truncation(tmp_path: Path):
    vs = VectorStore(dimension=768, index_path=tmp_path / "vec.faiss")
    bm25 = BM25Index()
    embedder = _FakeEmbedder()

    contents = [
        "油圧ポンプの圧力が低下した場合、吸入フィルターを確認してください。",
        "CNCスピンドル振動の原因はベアリング摩耗です。",
        "電気系統の点検は月次で実施します。",
    ]
    embeddings = embedder.embed(contents)
    for i, (text, vec) in enumerate(zip(contents, embeddings)):
        doc_id = f"doc_{i}"
        chunk_id = f"chunk_{i}"
        vs.add_document(
            document_id=doc_id,
            chunks=[{"id": chunk_id, "index": i, "page": i + 1}],
            embeddings=[vec],
            chunk_contents=[text],
            chunk_metadata=[{"page": i + 1}],
            document_info={"filename": f"manual_{i}.pdf", "role": "operator"},
        )
        bm25.add_document(
            doc_id=doc_id,
            chunk_index=i,
            content=text,
            chunk_id=chunk_id,
            page=i + 1,
        )

    retriever = HybridRetriever(
        vector_store=vs,
        bm25_index=bm25,
        embedder=embedder,  # type: ignore[arg-type]
        use_reranker=False,
    )
    res = retriever.retrieve("油圧ポンプ 圧力低下", k=2)
    chunk_ids = [r.chunk_id for r in res.results]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunks returned by RRF"
    assert res.results[0].chunk_id == "chunk_0"
    assert res.results[0].document_id == "doc_0"
    assert res.results[0].page == 1
    assert res.results[0].chunk_index == 0
    assert res.results[0].score < 0.1  # True RRF score, not raw cosine/BM25 score

    # Verify reranker replaces scores and truncates to [:k]
    mock_reranker = MagicMock()
    mock_reranker.predict.return_value = [0.1, 0.95, 0.2]
    retriever.reranker_model = mock_reranker
    reranked = retriever.retrieve("油圧ポンプ", k=1)
    assert len(reranked.results) == 1
    assert reranked.results[0].score == pytest.approx(0.95)


def test_rag_pipeline_japanese_abstention_and_gaps(tmp_path: Path):
    vs = VectorStore(dimension=768, index_path=tmp_path / "rag.faiss")
    bm25 = BM25Index()
    embedder = _FakeEmbedder()

    text = "油圧ポンプの圧力が低下した場合、作動油の液面と吸入フィルターの詰まりを確認してください。"
    vec = embedder.embed([text])[0]
    vs.add_document(
        document_id="doc_hyd",
        chunks=[{"id": "chunk_hyd_0", "index": 0, "page": 14}],
        embeddings=[vec],
        chunk_contents=[text],
        chunk_metadata=[{"page": 14}],
        document_info={"filename": "hydraulic.pdf", "role": "operator"},
    )
    bm25.add_document(
        doc_id="doc_hyd",
        chunk_index=0,
        content=text,
        chunk_id="chunk_hyd_0",
        page=14,
    )

    llm = DeterministicOfflineAdapter(model="offline")
    pipeline = RAGPipeline(
        llm=llm,
        vector_store=vs,
        bm25_index=bm25,
        embedder=embedder,  # type: ignore[arg-type]
        reranker=False,
    )

    state_match = pipeline.run("油圧ポンプの圧力低下について", k=5, language="ja")
    assert state_match.abstention is False
    assert len(state_match.citations) == 1
    assert state_match.citations[0]["page"] == 14

    state_unrelated = pipeline.run("量子コンピュータの超伝導量子ビット冷却", k=5, language="ja")
    assert state_unrelated.abstention is True


def test_ingestion_cjk_pdf_csv_and_docx_rejection(tmp_path: Path):
    from pypdf import PdfWriter

    # Create a minimal valid single-page PDF using pypdf
    pdf_path = tmp_path / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as f:
        writer.write(f)

    pipeline = DocumentIngestionPipeline()
    pdf_doc = pipeline.extract(pdf_path, mime_type="application/pdf")
    assert pdf_doc.metadata["extractor"] == "pypdf"
    assert pdf_doc.page_count == 1

    # CJK text chunking without spaces
    txt1 = tmp_path / "a.txt"
    txt2 = tmp_path / "b.txt"
    txt1.write_text("油圧ポンプの圧力が低下した場合の確認手順。" * 40, encoding="utf-8")
    txt2.write_text("CNCスピンドルの定期点検手順。" * 5, encoding="utf-8")

    doc1 = pipeline.extract(txt1, mime_type="text/plain")
    doc2 = pipeline.extract(txt2, mime_type="text/plain")
    assert len(doc1.chunks) >= 2
    assert doc1.chunks[0].chunk_id != doc2.chunks[0].chunk_id

    # CSV NaN handling
    csv_path = tmp_path / "parts.csv"
    csv_path.write_text("part,note\nP1,ok\nP2,\n", encoding="utf-8")
    csv_doc = pipeline.extract(csv_path, mime_type="text/csv")
    assert "nan" not in csv_doc.chunks[0].content.lower()

    # Unsupported DOCX must raise ValueError instead of reading ZIP binary as UTF-8
    docx_path = tmp_path / "bad.docx"
    docx_path.write_bytes(b"PK\x03\x04binary")
    with pytest.raises(ValueError, match="Unsupported MIME type"):
        pipeline.extract(
            docx_path,
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )


def test_evaluation_recall_slicing_and_japanese_answer():
    q = BenchmarkQuestion(
        id="q1",
        query="油圧ポンプの圧力低下",
        language="ja",
        expected_documents=["doc_2"],
        expected_chunks=["chunk_2"],
        expected_answer="作動油の液面を確認する",
    )
    bench = EvaluationBenchmark()
    bench.set_questions([q])
    res = bench.run(
        [q.query],
        [
            {
                "retrieved_documents": ["doc_1", "doc_2"],
                "retrieved_chunks": ["chunk_1", "chunk_2"],
                "citations": [{"source": "doc_2", "chunk_id": "chunk_2", "chunk_index": 0}],
                "answer": "作動油の液面を確認してください",
                "abstention": False,
            }
        ],
    )
    per_q = res["detailed_results"]["per_question"][0]
    assert per_q["recall_at_1"] is False
    assert per_q["recall_at_5"] is True
    assert per_q["citation_accuracy"] == pytest.approx(1.0)
    assert per_q["answer_correctness"] > 0.5


def test_llm_adapter_offline_import_and_keep_alive(monkeypatch: pytest.MonkeyPatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "offline_mode", True)
    llm = get_default_llm()
    assert isinstance(llm, DeterministicOfflineAdapter)

    adapter = OllamaAdapter(model="gemma4:12b")
    req = adapter._prepare_request([], keep_alive=5)
    assert "keep_alive" not in req
    assert req["extra_body"]["keep_alive"] == 5
