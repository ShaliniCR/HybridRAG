import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from bson import ObjectId

from .config import config
from .db import PREFIX, get_db, vector_index_ready
from .embeddings import embed

logger = logging.getLogger(__name__)

RRF_K = 60
CHUNKS_COLLECTION = PREFIX + "chunks"


def rrf_fuse(rankings: List[List[str]], k: int = RRF_K) -> List[str]:
    """Reciprocal Rank Fusion over several ranked id lists."""
    return [cid for cid, _ in rrf_scores(rankings, k)]


def rrf_scores(rankings: List[List[str]], k: int = RRF_K) -> List[Tuple[str, float]]:
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def _filter(pdf_uuid: Optional[str], kind: Optional[str]) -> dict:
    flt: dict = {}
    if pdf_uuid:
        flt["pdf_uuid"] = pdf_uuid
    if kind:
        flt["kind"] = kind
    return flt


def _local_vector_rank(qvec: List[float], flt: dict, pool: int) -> Tuple[List[Tuple[str, float]], int]:
    """Fallback: cosine similarity in the app, against every stored embedding matching `flt`."""
    # Skip vectors of another size (PDFs embedded with a different model): they cannot be compared.
    docs = [d for d in get_db().chunks.find(flt, {"embedding": 1}) if len(d.get("embedding") or []) == len(qvec)]
    if not docs:
        return [], 0
    mat = np.asarray([d["embedding"] for d in docs], dtype=np.float32)
    sims = mat @ np.asarray(qvec, dtype=np.float32)
    order = np.argsort(-sims)[:pool]
    return [(str(docs[i]["_id"]), float(sims[i])) for i in order], len(docs)


def _atlas_filter(flt: dict) -> Optional[dict]:
    conds = [{k: {"$eq": v}} for k, v in flt.items()]
    return None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}


def _vector_rank(query: str, flt: dict, pool: int) -> Tuple[List[Tuple[str, float]], int, dict]:
    """Rank chunks by similarity to the query. Uses Atlas $vectorSearch when its index is ready."""
    qvec = embed([query], "RETRIEVAL_QUERY")[0]
    if vector_index_ready():
        num_candidates = min(max(pool * 10, 100), 10000)
        stage = {"$vectorSearch": {"index": config.VECTOR_INDEX, "path": "embedding", "queryVector": qvec,
                                   "numCandidates": num_candidates, "limit": pool}}
        f = _atlas_filter(flt)
        if f:
            stage["$vectorSearch"]["filter"] = f
        try:
            rows = list(get_db().chunks.aggregate([stage, {"$project": {"score": {"$meta": "vectorSearchScore"}}}]))
            shown = {"$vectorSearch": {**stage["$vectorSearch"], "queryVector": f"[{len(qvec)} numbers]"}}
            # Atlas reports cosine as (1 + cos) / 2; convert back so scores read as true cosine similarity.
            ranked = [(str(r["_id"]), 2 * float(r["score"]) - 1) for r in rows]
            return ranked, get_db().chunks.count_documents(flt), {
                "vector_method": "Atlas Vector Search ($vectorSearch, cosine)",
                "vector_pipeline": [shown, {"$project": {"score": {"$meta": "vectorSearchScore"}}}],
                "num_candidates": num_candidates,
            }
        except Exception as e:
            logger.warning("$vectorSearch failed, using in-app cosine instead: %s", e)
    ranked, scanned = _local_vector_rank(qvec, flt, pool)
    return ranked, scanned, {"vector_method": "cosine similarity in the app (fallback)", "vector_pipeline": None}


def _keyword_rank(query: str, flt: dict, pool: int) -> List[Tuple[str, float]]:
    try:
        cur = (
            get_db().chunks.find({**flt, "$text": {"$search": query}}, {"score": {"$meta": "textScore"}})
            .sort([("score", {"$meta": "textScore"})])
            .limit(pool)
        )
        return [(str(d["_id"]), float(d["score"])) for d in cur]
    except Exception:
        return []  # no keyword hits / stopword-only query


def _load(ids: List[str]) -> Dict[str, dict]:
    if not ids:
        return {}
    return {
        str(d["_id"]): d
        for d in get_db().chunks.find({"_id": {"$in": [ObjectId(i) for i in ids]}}, {"embedding": 0})
    }


def _passage(doc: dict, **extra) -> dict:
    """What is stored in MongoDB for this chunk (minus the embedding vector), plus retrieval info."""
    return {
        "chunk_id": str(doc["_id"]),
        "text": doc.get("text"),
        "filename": doc.get("filename"),
        "page": doc.get("page"),
        "kind": doc.get("kind"),
        "pdf_uuid": doc.get("pdf_uuid"),
        "embedding_dims": config.EMBEDDING_DIM,
        **extra,
    }


def vector_search(query: str, pdf_uuid: Optional[str] = None, top_k: Optional[int] = None) -> dict:
    """Traditional RAG retrieval: vector similarity only, over every chunk (text and table)."""
    top_k = top_k or config.TOP_K
    flt = _filter(pdf_uuid, None)
    ranked, scanned, vinfo = _vector_rank(query, flt, top_k)
    docs = _load([i for i, _ in ranked])
    passages = [_passage(docs[i], score=round(s, 4), rank=n) for n, (i, s) in enumerate(ranked, 1) if i in docs]
    return {
        "passages": passages,
        "mongo": {"collection": CHUNKS_COLLECTION, "filter": flt, "scanned": scanned, "method": vinfo["vector_method"], **vinfo},
    }


def hybrid_search(
    query: str, pdf_uuid: Optional[str] = None, top_k: Optional[int] = None, kind: Optional[str] = None
) -> dict:
    """Semantic (Gemini vectors, cosine) + keyword (Mongo $text) search fused with RRF."""
    top_k = top_k or config.TOP_K
    flt = _filter(pdf_uuid, kind)
    pool = max(top_k * 4, 20)
    vec, scanned, vinfo = _vector_rank(query, flt, pool)
    kw = _keyword_rank(query, flt, pool)
    vec_rank = {i: n for n, (i, _) in enumerate(vec, 1)}
    vec_score = dict(vec)
    kw_rank = {i: n for n, (i, _) in enumerate(kw, 1)}
    fused = rrf_scores([[i for i, _ in vec], [i for i, _ in kw]])[:top_k]
    docs = _load([i for i, _ in fused])
    passages = [
        _passage(
            docs[i],
            rrf=round(s, 4),
            score=round(vec_score[i], 4) if i in vec_score else None,
            vector_rank=vec_rank.get(i),
            keyword_rank=kw_rank.get(i),
        )
        for i, s in fused
        if i in docs
    ]
    return {
        "passages": passages,
        "mongo": {
            "collection": CHUNKS_COLLECTION,
            "filter": flt,
            "scanned": scanned,
            "keyword_query": {**flt, "$text": {"$search": query}},
            "keyword_hits": len(kw),
            "method": "vector ranking + $text keyword ranking, fused with Reciprocal Rank Fusion",
            **vinfo,
        },
    }
