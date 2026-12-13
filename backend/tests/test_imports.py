"""Import smoke tests for GENBA."""

def test_import_config():
    from genba.config import get_settings, Settings
    settings = get_settings()
    assert settings.embedding_model == "intfloat/multilingual-e5-base"
    assert settings.default_model == "qwen2.5:3b"
    assert settings.port == 8003

def test_import_tokenizer():
    from genba.tokenizer import JapaneseTokenizer, get_tokenizer
    tokenizer = get_tokenizer()
    tokens = tokenizer.tokenize("テスト")
    assert isinstance(tokens, list)
    assert len(tokens) > 0

def test_import_bm25():
    from genba.bm25 import BM25Index
    idx = BM25Index()
    assert idx.total_docs == 0

def test_import_vector_store():
    from genba.vector_store import VectorStore, MultilingualEmbedder, get_embedder
    vs = VectorStore(dimension=768)
    assert vs.dimension == 768
    embedder = get_embedder()
    assert embedder is not None

def test_import_ingestion():
    from genba.ingestion import DocumentIngestionPipeline, PDFExtractor
    pipeline = DocumentIngestionPipeline()
    assert pipeline is not None

def test_import_llm_adapter():
    from genba.llm_adapter import OllamaAdapter, BaseLLMAdapter
    # Test that classes can be imported
    assert BaseLLMAdapter is not None

def test_import_rag_pipeline():
    from genba.rag_pipeline import RAGPipeline, PipelineState
    assert RAGPipeline is not None

def test_import_hybrid_retriever():
    from genba.hybrid_retriever import HybridRetriever, RetrievedChunk
    assert HybridRetriever is not None

def test_import_evaluation():
    from genba.evaluation import EvaluationBenchmark, BenchmarkQuestion
    assert EvaluationBenchmark is not None

def test_import_api_deps():
    from genba.api.deps import (
        get_vector_store, get_bm25_index, get_hybrid_retriever,
        get_llm_adapter, get_rag_pipeline, get_document_pipeline,
        get_japanese_tokenizer, get_embedder_singleton,
        get_current_role, check_role_access
    )
    assert get_vector_store is not None

def test_import_api_routes():
    from genba.api.routes import router
    assert router is not None
    # Check routes are registered
    routes = [r.path for r in router.routes]
    assert "/documents" in str(routes)
    assert "/search" in str(routes)
    assert "/analyze" in str(routes)

def test_import_api_main():
    from genba.api.main import app
    assert app is not None
    assert app.title == "GENBA"

def test_offline_adapter():
    from genba.llm.offline import DeterministicOfflineAdapter
    adapter = DeterministicOfflineAdapter()
    assert adapter is not None
