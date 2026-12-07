"""Fool-proofing tests: setup mistakes, the FIFA sample PDF, the full upload -> ask -> delete path."""
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.backend import create_app, db as dbmod, routes
from src.backend.agent import _build_tools, build_catalog
from src.backend.config import config
from src.backend.ingest import extract_pdf, ingest_pdf
from src.backend.query_guard import validate_pipeline
from src.backend.tables import build_tables

ROOT = Path(__file__).resolve().parents[1]


# ---------- configuration mistakes students actually make ----------

def test_good_config_has_no_problems(good_config):
    assert config.problems() == []
    assert config.warnings() == []


@pytest.mark.parametrize(
    "field,value,expect",
    [
        ("MONGODB_URI", "mongodb+srv://me:<db_password>@cluster0.x.mongodb.net/", "placeholder"),
        ("MONGODB_URI", "cluster0.x.mongodb.net", "must start with"),
        ("ANTHROPIC_API_KEY", "", "ANTHROPIC_API_KEY is not set"),
        ("ANTHROPIC_API_KEY", "your_claude_key", "ANTHROPIC_API_KEY is not set"),
        ("ANTHROPIC_API_KEY", "AIzaSyWrongKeyPasted", "does not look like a Claude key"),
        ("GEMINI_API_KEY", "your_gemini_key", "GEMINI_API_KEY is not set"),
    ],
)
def test_config_flags_setup_mistakes(good_config, monkeypatch, field, value, expect):
    monkeypatch.setattr(config, field, value)
    assert any(expect in p for p in config.problems()), config.problems()


def test_old_embedding_model_is_warned(good_config, monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "gemini-embedding-001")
    assert any("gemini-embedding-2" in w for w in config.warnings())


def test_quotes_and_spaces_around_env_values_are_stripped(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", '  "sk-ant-abc"  ')
    from src.backend.config import Config

    assert Config().ANTHROPIC_API_KEY == "sk-ant-abc"


def test_defaults_match_the_assignment(monkeypatch):
    for name in ("EMBEDDING_MODEL", "GEMINI_EMBED_MODEL", "EMBEDDING_DIM", "EMBED_DIM", "MONGODB_DB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("src.backend.config.load_dotenv", lambda *a, **k: None, raising=False)
    from src.backend.config import Config

    c = Config()
    assert (c.EMBEDDING_MODEL, c.EMBEDDING_DIM, c.MONGODB_DB) == ("gemini-embedding-2", 768, "hybrid_rag")


# ---------- deployment files agree with each other ----------

def _env_lines(text):
    return dict(l.split("=", 1) for l in text.splitlines() if "=" in l and not l.lstrip().startswith("#"))


def test_env_template_matches_assignment():
    env = _env_lines((ROOT / ".env.template").read_text(encoding="utf-8"))
    assert env["EMBEDDING_MODEL"] == "gemini-embedding-2"
    assert env["EMBEDDING_DIM"] == "768"
    assert env["MONGODB_DB"] == "hybrid_rag"
    for key in ("MONGODB_URI", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        assert key in env


def test_render_yaml_uses_same_embedding_settings_as_template():
    render = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "value: gemini-embedding-2" in render
    assert 'value: "768"' in render
    assert "value: hybrid_rag" in render
    assert "healthCheckPath: /api/health" in render
    for secret in ("MONGODB_URI", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        assert f"key: {secret}" in render


def test_secrets_never_reach_git_or_docker():
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in (ROOT / ".dockerignore").read_text().splitlines()
    try:
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    assert ".env" not in tracked


def test_dockerfile_builds_frontend_and_serves_api_on_render_port():
    df = (ROOT / "Dockerfile").read_text()
    assert "npm run build" in df and "frontend/dist" in df
    assert "${PORT" in df


# ---------- the FIFA sample PDF (class reference data) ----------

def test_fifa_pdf_table_extraction(fifa_bytes):
    text, raw, pages = extract_pdf(fifa_bytes)
    tables = build_tables(raw)
    assert pages == 6 and text
    assert len(tables) == 1, "the matches table spans pages 3-6 and must be merged into one"
    t = tables[0]
    assert len(t["rows"]) == 100
    assert {c["name"]: c["type"] for c in t["columns"]}["home_score"] == "number"
    assert sum(r["winner"] == "Brazil" for r in t["rows"]) == 21
    final = [r for r in t["rows"] if r["year"] == 1966 and r["round"] == "Final"]
    assert final and (final[0]["home_team"], final[0]["home_score"], final[0]["away_score"]) == ("England", 4, 2)


def test_query_table_tool_counts_brazil_wins(mongo, fifa_bytes, good_config):
    """The exact path the right pane takes for 'How many matches did Brazil win?'."""
    res = ingest_pdf("FIFA World Cup.pdf", fifa_bytes)
    catalog = build_catalog(res["pdf_uuid"])
    tables_by_id = {t["table_id"]: t for t in catalog}
    query_table, _ = _build_tools(res["pdf_uuid"], tables_by_id)
    table_id = catalog[0]["table_id"]
    pipeline = [{"$match": {"row.winner": "Brazil"}}, {"$count": "wins"}]
    content, artifact = query_table.func(table_id=table_id, pipeline=pipeline)
    assert artifact["rows"][0]["wins"] == 21
    assert artifact["executed_pipeline"][0] == {"$match": {"table_id": table_id}}  # scoped to the table


def test_query_table_tool_reports_bad_pipelines_back_to_the_model(mongo, fifa_bytes):
    res = ingest_pdf("FIFA World Cup.pdf", fifa_bytes)
    catalog = build_catalog(res["pdf_uuid"])
    query_table, _ = _build_tools(res["pdf_uuid"], {t["table_id"]: t for t in catalog})
    content, artifact = query_table.func(table_id="nope", pipeline=[{"$count": "n"}])
    assert content.startswith("Error: unknown table_id")
    content, artifact = query_table.func(table_id=catalog[0]["table_id"], pipeline=[{"$out": "x"}])
    assert "not allowed" in content and "error" in artifact


def test_search_documents_tool_finds_jules_rimet(mongo, fifa_bytes):
    res = ingest_pdf("FIFA World Cup.pdf", fifa_bytes)
    _, search_documents = _build_tools(res["pdf_uuid"], {})
    content, artifact = search_documents.func(query="Who was Jules Rimet?", top_k=5)
    assert "Rimet" in content
    assert all(p["kind"] == "text" for p in artifact["passages"])


# ---------- HTTP API end to end (in-memory MongoDB, fake embeddings, fake Claude) ----------

@pytest.fixture
def client(mongo, good_config, monkeypatch):
    monkeypatch.setattr(dbmod, "ping", lambda: True)
    return TestClient(create_app())


def test_upload_list_ask_delete_roundtrip(client, mongo, fifa_bytes, monkeypatch):
    up = client.post("/api/uploadpdf", files={"file": ("FIFA World Cup.pdf", fifa_bytes, "application/pdf")})
    assert up.status_code == 200, up.text
    pid = up.json()["pdf_uuid"]
    assert up.json()["tables_stored"] == 1

    docs = client.get("/api/documents").json()["documents"]
    assert docs[0]["pdf_uuid"] == pid
    assert docs[0]["embedding_model"] == config.EMBEDDING_MODEL and docs[0]["embedding_problem"] is None
    assert mongo.chunks.count_documents({"pdf_uuid": pid}) > 0
    assert mongo.table_rows.count_documents({"pdf_uuid": pid}) == 100

    monkeypatch.setattr(
        "src.backend.llm.generate_answer",
        lambda q, passages: {"text": "Jules Rimet founded the World Cup [1].", "io": {"prompt": q}},
    )
    ans = client.post("/api/answer/traditional", json={"query": "Who was Jules Rimet?", "pdf_uuid": pid}).json()
    assert ans["success"] and ans["sources"]
    assert ans["mongo"]["collection"] == "hrag_chunks"

    assert client.delete(f"/api/documents/{pid}").status_code == 200
    for coll in (mongo.chunks, mongo.tables, mongo.table_rows, mongo.documents):
        assert coll.count_documents({"pdf_uuid": pid}) == 0
    assert client.delete(f"/api/documents/{pid}").status_code == 404


@pytest.mark.parametrize(
    "name,data,status",
    [
        ("notes.txt", b"hello", 400),
        ("empty.pdf", b"", 400),
        ("fake.pdf", b"this is not a pdf", 422),
        ("broken.pdf", b"%PDF-1.4\n garbage garbage", 422),
    ],
)
def test_bad_uploads_get_clear_errors_not_500(client, name, data, status):
    r = client.post("/api/uploadpdf", files={"file": (name, data, "application/pdf")})
    assert r.status_code == status, r.text
    assert r.json()["detail"]["error"]


def test_failed_upload_leaves_nothing_behind(client, mongo, fifa_bytes, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(mongo._db["hrag_table_rows"], "insert_many", boom)
    r = client.post("/api/uploadpdf", files={"file": ("FIFA.pdf", fifa_bytes, "application/pdf")})
    assert r.status_code == 500
    assert mongo.chunks.count_documents({}) == 0 and mongo.tables.count_documents({}) == 0
    assert mongo.documents.count_documents({}) == 0


@pytest.mark.parametrize("query,status", [("", 400), ("   ", 400), ("x" * 5000, 400)])
def test_bad_questions_are_rejected(client, query, status):
    for path in ("/api/answer/traditional", "/api/answer/hybrid"):
        assert client.post(path, json={"query": query}).status_code == status


def test_no_documents_gives_a_helpful_answer(client):
    ans = client.post("/api/answer/traditional", json={"query": "How many matches did Brazil win?"}).json()
    assert ans["success"] and "Upload a PDF" in ans["answer"]


def test_pdf_embedded_with_another_model_is_refused_with_instructions(client, mongo, fifa_bytes, monkeypatch):
    pid = client.post("/api/uploadpdf", files={"file": ("FIFA.pdf", fifa_bytes, "application/pdf")}).json()["pdf_uuid"]
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "gemini-embedding-001")
    ans = client.post("/api/answer/traditional", json={"query": "Who was Jules Rimet?", "pdf_uuid": pid}).json()
    assert not ans["success"] and "upload it again" in ans["error"]
    ans = client.post("/api/answer/hybrid", json={"query": "Who was Jules Rimet?", "pdf_uuid": pid}).json()
    assert not ans["success"] and "upload it again" in ans["error"]
    assert any("upload it again" in w for w in client.get("/api/health").json()["warnings"])


def test_vectors_of_another_size_do_not_crash_search(client, mongo, fifa_bytes, monkeypatch):
    client.post("/api/uploadpdf", files={"file": ("FIFA.pdf", fifa_bytes, "application/pdf")})
    mongo.chunks.insert_one({"text": "odd", "embedding": [0.1, 0.2, 0.3], "pdf_uuid": "old", "kind": "text"})
    from src.backend.retrieval import hybrid_search, vector_search

    assert vector_search("Brazil wins")["passages"]
    assert hybrid_search("Jules Rimet", kind="text")["passages"]


def test_health_ok_when_everything_is_set(client):
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["overall_health"] is True and body["problems"] == []


def test_health_explains_problems_but_stays_200(client, monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "your_claude_key")
    monkeypatch.setattr(dbmod, "ping", lambda: False)
    h = client.get("/api/health")
    assert h.status_code == 200  # Render must not kill the service over a config problem
    body = h.json()
    assert body["overall_health"] is False
    assert any("ANTHROPIC_API_KEY" in p for p in body["problems"])
    assert any("Network Access" in p for p in body["problems"])


def test_unknown_document_scope_is_reported(client):
    ans = client.post("/api/answer/hybrid", json={"query": "hi", "pdf_uuid": "does-not-exist"}).json()
    assert not ans["success"] and "no longer exists" in ans["error"]


def test_documents_endpoint_503_when_mongo_down(good_config, monkeypatch):
    def down():
        raise RuntimeError("no route to host")

    monkeypatch.setattr(dbmod, "get_db", down)
    c = TestClient(create_app())
    assert c.get("/api/documents").status_code == 503
    assert c.delete("/api/documents/x").status_code == 503


# ---------- friendly error messages ----------

class AuthenticationError(Exception):
    pass


class RateLimitError(Exception):
    pass


@pytest.mark.parametrize(
    "exc,expect",
    [
        (AuthenticationError("invalid x-api-key"), "ANTHROPIC_API_KEY"),
        (Exception("400 API key not valid. Please pass a valid API key."), "GEMINI_API_KEY"),
        (RateLimitError("429 Too Many Requests"), "rate limiting"),
        (Exception("Your credit balance is too low"), "credit"),
        (Exception("bad auth : authentication failed"), "MONGODB_URI"),
        (Exception("something odd"), "something odd"),
    ],
)
def test_friendly_errors(exc, expect):
    assert expect in routes.friendly_error(exc)


def test_guard_pipeline_for_each_sample_question_type():
    """Pipelines Claude typically writes for the sample data questions all pass the guard."""
    for p in (
        [{"$match": {"row.winner": "Brazil"}}, {"$count": "wins"}],
        [{"$group": {"_id": "$row.year", "goals": {"$sum": {"$add": ["$row.home_score", "$row.away_score"]}}}}, {"$sort": {"goals": -1}}, {"$limit": 1}],
        [{"$match": {"row.winner": "Draw"}}, {"$count": "draws"}],
        [{"$match": {"row.year": 1966, "row.round": "Final"}}],
    ):
        validate_pipeline(p)
