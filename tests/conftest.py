"""Shared fixtures: an in-memory MongoDB (mongomock) and a fake embedder, so tests need no keys or network."""
import hashlib
import re
from pathlib import Path

import mongomock
import numpy as np
import pytest

from src.backend import db as dbmod
from src.backend.config import config

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FIFA_PDF = FIXTURES / "fifa_world_cup.pdf"


def fake_embed(texts, task_type="RETRIEVAL_DOCUMENT"):
    """Deterministic bag-of-words vectors: similar words -> similar vectors. Normalised like the real one."""
    out = []
    for t in texts:
        v = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % config.EMBEDDING_DIM] += 1.0
        n = np.linalg.norm(v)
        out.append((v / n if n else v).tolist())
    return out


@pytest.fixture
def mongo(monkeypatch):
    """Point the app at a fresh in-memory MongoDB and the fake embedder."""
    monkeypatch.setattr(dbmod, "_client", mongomock.MongoClient())
    monkeypatch.setattr(dbmod, "_indexed", False)
    monkeypatch.setattr(dbmod, "_ready", {"t": 0.0, "ok": False})
    monkeypatch.setattr(config, "USE_ATLAS_VECTOR", False)
    monkeypatch.setattr("src.backend.ingest.embed", fake_embed)
    monkeypatch.setattr("src.backend.retrieval.embed", fake_embed)
    yield dbmod.get_db()


@pytest.fixture
def good_config(monkeypatch):
    monkeypatch.setattr(config, "MONGODB_URI", "mongodb+srv://u:p@cluster0.abc.mongodb.net/")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "AIza-test")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "gemini-embedding-2")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 768)
    return config


@pytest.fixture
def fifa_bytes():
    return FIFA_PDF.read_bytes()
