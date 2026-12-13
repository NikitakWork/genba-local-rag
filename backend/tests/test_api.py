"""FastAPI HTTP integration tests for GENBA API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from genba.api import deps
from genba.api.main import create_app
from genba.bm25 import BM25Index
from genba.llm.offline import DeterministicOfflineAdapter
from genba.rag_pipeline import RAGPipeline
from genba.vector_store import VectorStore


class _FakeEmbedder:
    device = "cpu"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = np.zeros(768, dtype=np.float32)
            for idx, ch in enumerate(text):
                vec[(ord(ch) + idx) % 64] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            else:
                vec[0] = 1.0
            out.append(vec.tolist())
        return out


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GENBA_DEV_MODE", "1")
    vs = VectorStore(dimension=768, index_path=tmp_path / "api_vec.faiss")
    bm25 = BM25Index(index_path=tmp_path / "api_bm25.json")
    embedder = _FakeEmbedder()
    llm = DeterministicOfflineAdapter(model="offline")
    rag = RAGPipeline(
        llm=llm,
        vector_store=vs,
        bm25_index=bm25,
        embedder=embedder,  # type: ignore[arg-type]
        reranker=False,
    )

    deps.set_vector_store(vs)
    deps.set_bm25_index(bm25)
    deps.set_embedder_singleton(embedder)  # type: ignore[arg-type]
    deps.set_hybrid_retriever(rag.hybrid_retriever)
    deps.set_llm_adapter(llm)
    deps.set_rag_pipeline(rag)

    app = create_app()
    # Override lifespan singletons cleanly via dependency_overrides for deterministic tests
    app.dependency_overrides[deps.dep_vector_store] = lambda: vs
    app.dependency_overrides[deps.dep_bm25_index] = lambda: bm25
    app.dependency_overrides[deps.dep_embedder] = lambda: embedder
    app.dependency_overrides[deps.dep_hybrid_retriever] = lambda: rag.hybrid_retriever
    app.dependency_overrides[deps.dep_rag_pipeline] = lambda: rag

    with TestClient(app) as client:
        yield client


def test_health_and_cors_headers(api_client: TestClient):
    res = api_client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    for origin in ("http://localhost:5177", "tauri://localhost"):
        preflight = api_client.options(
            "/api/v1/search",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == origin


def test_role_header_requires_dev_mode(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GENBA_DEV_MODE", "0")
    res = api_client.get("/api/v1/documents", headers={"X-Role": "operator"})
    assert res.status_code == 501


def test_upload_search_rbac_and_reindex(api_client: TestClient):
    # Upload an administrator-only document
    admin_upload = api_client.post(
        "/api/v1/documents",
        headers={"X-Role": "administrator"},
        files={"file": ("secret_admin.txt", "極秘の管理者規定: タービン分解XYZ999".encode("utf-8"), "text/plain")},
    )
    assert admin_upload.status_code == 201
    assert admin_upload.json()["role"] == "administrator"

    # Upload an operator-accessible document
    op_upload = api_client.post(
        "/api/v1/documents",
        headers={"X-Role": "operator"},
        files={"file": ("operator_manual.txt", "油圧ポンプの点検手順: 液面確認".encode("utf-8"), "text/plain")},
    )
    assert op_upload.status_code == 201

    # Operator listing only sees operator doc
    op_list = api_client.get("/api/v1/documents", headers={"X-Role": "operator"})
    assert op_list.status_code == 200
    filenames = [d["filename"] for d in op_list.json()["documents"]]
    assert "operator_manual.txt" in filenames
    assert "secret_admin.txt" not in filenames

    # Operator analyze on admin-only term must abstain and NOT leak admin citations
    op_analyze = api_client.post(
        "/api/v1/analyze",
        headers={"X-Role": "operator"},
        data={"question": "タービン分解XYZ999", "k": 5, "language": "ja"},
    )
    assert op_analyze.status_code == 200
    body = op_analyze.json()
    assert body["abstention"] is True
    assert body["citations"] == []
    assert all(r["document"]["filename"] != "secret_admin.txt" for r in body["results"])

    # Invalid k=0 rejected by validation
    bad_search = api_client.post(
        "/api/v1/search",
        headers={"X-Role": "operator"},
        data={"query": "油圧ポンプ", "k": 0},
    )
    assert bad_search.status_code == 422

    # Admin reindex rebuilds both indexes
    reindex_res = api_client.post("/api/v1/admin/reindex", headers={"X-Role": "administrator"})
    assert reindex_res.status_code == 200
    assert reindex_res.json()["status"] == "ok"
    assert reindex_res.json()["chunks_reindexed"] >= 2


def test_evaluation_recall_endpoint(api_client: TestClient):
    res = api_client.get("/api/v1/evaluation/recall@5?num_questions=3")
    assert res.status_code == 200
    data = res.json()
    assert data["metric"] == "Recall@5"
    assert data["questions_evaluated"] == 3
    assert "detailed_results" in data
