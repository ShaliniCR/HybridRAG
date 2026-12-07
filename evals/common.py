"""Shared helpers: importing the app's backend, loading the golden dataset, finding uploaded PDFs."""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = Path(__file__).resolve().parent / "gold.jsonl"
API = "http://localhost:8000/api"


def backend(name):
    """Import a module from src/backend (works whether or not `src` is importable as a package)."""
    try:
        return importlib.import_module(f"src.backend.{name}")
    except ModuleNotFoundError as e:
        if not (e.name or "").startswith("src"):
            raise
        sys.path.insert(0, str(ROOT / "src"))
        return importlib.import_module(f"backend.{name}")


def load_gold(path=GOLD, answer_types=None):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if answer_types:
        rows = [r for r in rows if r["answer_type"] in answer_types]
    return rows


def _latest_by_filename(docs):
    found = {}
    for d in docs:  # newest first, so keep the first one we see
        name = d.get("filename") or d.get("name")
        if name and name not in found:
            found[name] = d.get("pdf_uuid")
    return found


def pdf_uuids_from_db():
    """{filename: pdf_uuid} for the PDFs uploaded in the app, read straight from MongoDB."""
    docs = backend("db").get_db().documents.find({}, {"_id": 0}).sort("uploaded_at", -1)
    return _latest_by_filename(docs)


def pdf_uuids_from_api(api=API):
    """Same as pdf_uuids_from_db, but through the running API (falls back to MongoDB)."""
    import requests
    found = _latest_by_filename(requests.get(f"{api}/documents", timeout=30).json().get("documents", []))
    return found or pdf_uuids_from_db()


def require_pdfs(rows, uuids):
    missing = sorted({r["pdf"] for r in rows} - set(uuids))
    if missing:
        sys.exit(f"Upload these PDFs in the app first (evals/sample_docs/): {', '.join(missing)}")
