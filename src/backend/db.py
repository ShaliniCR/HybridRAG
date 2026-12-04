import logging
import threading
import time

from pymongo import ASCENDING, MongoClient
from pymongo.operations import SearchIndexModel

from .config import config

logger = logging.getLogger(__name__)

# This app's collections are prefixed so it can share a database with other apps
# (e.g. an existing `chunks` collection) without touching their data or indexes.
PREFIX = "hrag_"
_OWN = {"chunks", "documents", "tables", "table_rows"}

_client = None
_indexed = False
_init_lock = threading.Lock()


class AppDB:
    """db.chunks -> hrag_chunks, etc. Everything else passes through to the real database."""

    def __init__(self, database):
        self._db = database

    def __getattr__(self, name):
        if name in _OWN:
            return self._db[PREFIX + name]
        return getattr(self._db, name)


def _ensure_vector_index(db) -> None:
    """Create the Atlas Vector Search index on hrag_chunks once (building takes about a minute)."""
    if not config.USE_ATLAS_VECTOR:
        return
    try:
        if list(db.chunks.list_search_indexes(config.VECTOR_INDEX)):
            return
        db.chunks.create_search_index(
            SearchIndexModel(
                name=config.VECTOR_INDEX,
                type="vectorSearch",
                definition={
                    "fields": [
                        {"type": "vector", "path": "embedding", "numDimensions": config.EMBEDDING_DIM, "similarity": "cosine"},
                        {"type": "filter", "path": "pdf_uuid"},
                        {"type": "filter", "path": "kind"},
                    ]
                },
            )
        )
        logger.info("Created Atlas vector index %s (it is queryable once status is READY)", config.VECTOR_INDEX)
    except Exception as e:
        logger.warning("Could not create the Atlas vector index; using in-app vector search instead: %s", e)


_ready = {"t": 0.0, "ok": False}


def vector_index_ready() -> bool:
    """True when the Atlas vector index exists and is queryable (re-checked every 15 s)."""
    if not config.USE_ATLAS_VECTOR:
        return False
    now = time.time()
    if now - _ready["t"] < 15:
        return _ready["ok"]
    try:
        idx = list(get_db().chunks.list_search_indexes(config.VECTOR_INDEX))
        ok = bool(idx) and idx[0].get("queryable") is True
    except Exception:
        ok = False
    _ready.update(t=now, ok=ok)
    return ok


def get_db() -> AppDB:
    """Lazily connect so the API can boot (and report health) without MongoDB."""
    global _client, _indexed
    if _client is None:
        _client = MongoClient(config.MONGODB_URI, serverSelectionTimeoutMS=3000)
    db = AppDB(_client[config.MONGODB_DB])
    if not _indexed:
        with _init_lock:  # several requests can arrive at once on startup
            if not _indexed:
                db.chunks.create_index([("text", "text")], name="hrag_text")  # keyword half of hybrid search
                db.chunks.create_index([("pdf_uuid", ASCENDING)])
                db.documents.create_index([("pdf_uuid", ASCENDING)], unique=True)
                db.tables.create_index([("pdf_uuid", ASCENDING)])
                db.tables.create_index([("table_id", ASCENDING)], unique=True)
                db.table_rows.create_index([("table_id", ASCENDING)])
                _ensure_vector_index(db)
                _indexed = True
    return db


def ping() -> bool:
    try:
        get_db().command("ping")
        return True
    except Exception as e:
        logger.warning("MongoDB ping failed: %s", e)
        return False
