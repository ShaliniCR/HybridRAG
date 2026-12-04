from fastapi.testclient import TestClient

from src.backend import create_app


def test_api_lives_under_api_prefix():
    client = TestClient(create_app())
    assert client.get("/api/").json()["message"] == "HybridRAG API"
    paths = set(client.get("/openapi.json").json()["paths"])
    assert {"/api/documents", "/api/uploadpdf", "/api/answer/traditional", "/api/answer/hybrid", "/api/health"} <= paths
    assert not any(p.startswith("/documents") or p == "/health" for p in paths)  # old root-level paths are gone
