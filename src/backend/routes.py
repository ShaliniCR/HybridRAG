import logging
import time
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from . import agent, db, ingest, llm, retrieval
from .config import config

logger = logging.getLogger(__name__)
router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    pdf_uuid: Optional[str] = None


class Source(BaseModel):
    chunk_id: Optional[str] = None
    filename: Optional[str] = None
    page: Optional[int] = None
    kind: Optional[str] = None
    pdf_uuid: Optional[str] = None
    text: str
    score: Optional[float] = None
    rank: Optional[int] = None
    embedding_dims: Optional[int] = None


class TraceStep(BaseModel):
    tool: str
    args: dict
    result: Optional[str] = None
    thought: Optional[str] = None
    ms: Optional[int] = None
    error: Optional[str] = None
    table: Optional[str] = None
    row_count: Optional[int] = None
    rows: Optional[List[dict]] = None
    passages: Optional[List[dict]] = None
    mongo: Optional[dict] = None
    collection: Optional[str] = None
    executed_pipeline: Optional[List[dict]] = None


class AnswerResponse(BaseModel):
    answer: str
    success: bool
    error: Optional[str] = None
    sources: List[Source] = []
    trace: List[TraceStep] = []
    timings: dict = {}
    mongo: Optional[dict] = None  # retrieval details for the traditional pane
    llm_io: Optional[dict] = None  # exact prompt/response of the single LLM call (traditional)
    llm_trace: List[dict] = []  # exact conversation with the model (hybrid agent)
    usage: Optional[dict] = None


def friendly_error(e: Exception) -> str:
    """Turn provider/driver exceptions into a sentence a student can act on."""
    text = str(e)
    low = text.lower()
    name = type(e).__name__
    if "AuthenticationError" in name or "invalid x-api-key" in low or "authentication_error" in low:
        return "Claude rejected ANTHROPIC_API_KEY. Copy a fresh key from console.anthropic.com into .env / Render."
    if "api key not valid" in low or "api_key_invalid" in low or ("permission" in low and "gemini" in low):
        return "Gemini rejected GEMINI_API_KEY. Copy a fresh key from aistudio.google.com into .env / Render."
    if "credit balance" in low or "billing" in low:
        return "Your Claude account has no credit left. Add credit in console.anthropic.com > Billing."
    if "not_found_error" in low and "model" in low:
        return f"Claude model {config.ANTHROPIC_MODEL} was not found. Set ANTHROPIC_MODEL to a model your key can use."
    if "RateLimit" in name or "429" in text or "resource_exhausted" in low or "quota" in low:
        return "The AI provider is rate limiting this key. Wait a minute and try again."
    if "Recursion" in name:
        return "The agent needed too many steps for this question. Try asking it more simply."
    if "Overloaded" in name or "overloaded" in low or "529" in text:
        return "Claude is overloaded right now. Try again in a few seconds."
    if "ServerSelectionTimeout" in name or "authentication failed" in low or "bad auth" in low:
        return "Cannot reach MongoDB. Check the password in MONGODB_URI and that Atlas Network Access allows 0.0.0.0/0."
    return text or name


def _clean_query(req: QueryRequest) -> str:
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(400, detail={"error": "Please provide a question."})
    if len(q) > config.MAX_QUERY_CHARS:
        raise HTTPException(400, detail={"error": f"Question is too long (max {config.MAX_QUERY_CHARS} characters)."})
    return q


def _embedding_mismatch(doc: dict) -> Optional[str]:
    """Say why a stored PDF cannot be searched with the current embedding settings, or None if it can."""
    model, dim = doc.get("embedding_model"), doc.get("embedding_dim")
    if model and model != config.EMBEDDING_MODEL:
        return f"embedded with {model}, but the app now uses {config.EMBEDDING_MODEL}"
    if dim and dim != config.EMBEDDING_DIM:
        return f"embedded with {dim} dimensions, but EMBEDDING_DIM={config.EMBEDDING_DIM}"
    return None


def _check_scope(pdf_uuid: Optional[str]) -> None:
    """Refuse a question about one PDF that was embedded with a different model: its answers would be nonsense."""
    if not pdf_uuid:
        return
    doc = db.get_db().documents.find_one({"pdf_uuid": pdf_uuid}, {"_id": 0})
    if doc is None:
        raise ValueError("That document no longer exists. Pick another one in the sidebar.")
    why = _embedding_mismatch(doc)
    if why:
        raise ValueError(f"{doc['filename']} was {why}. Delete it and upload it again.")


@router.get("/")
@router.head("/")
def index():
    return {"message": "HybridRAG API", "version": "2.1.1"}


@router.get("/health")
@router.head("/health")
def health():
    """Always answers 200 (so Render keeps the service up) and says in plain words what is wrong, if anything."""
    problems = config.problems()
    warnings = config.warnings()
    mongo = db.ping() if not any(p.startswith("MONGODB_URI") for p in problems) else False
    if not mongo and not any(p.startswith("MONGODB_URI") for p in problems):
        problems.append(
            "Cannot reach MongoDB. Check the password in MONGODB_URI and that Atlas Network Access allows 0.0.0.0/0."
        )
    vector_index = db.vector_index_status() if mongo else None
    if vector_index:
        if vector_index.get("problem"):
            problems.append(f"Atlas index {vector_index['name']}: {vector_index['problem']}. Delete it in Atlas and restart.")
        elif vector_index["status"] not in ("READY",) and not vector_index["status"].startswith("disabled"):
            warnings.append(
                f"Atlas index {vector_index['name']} is {vector_index['status']}; search uses the in-app fallback until it is READY."
            )
    if mongo:
        try:
            for d in db.get_db().documents.find({}, {"_id": 0, "filename": 1, "embedding_model": 1, "embedding_dim": 1}):
                why = _embedding_mismatch(d)
                if why:
                    warnings.append(f"{d['filename']} was {why}: delete it and upload it again.")
        except Exception:
            pass
    services = {
        "mongodb": mongo,
        "anthropic_key": not any(p.startswith("ANTHROPIC") for p in problems),
        "gemini_key": not any(p.startswith("GEMINI") for p in problems),
    }
    ok = all(services.values()) and not problems
    return {
        "status": "healthy" if ok else "degraded",
        "services": services,
        "overall_health": ok,
        "problems": problems,
        "warnings": warnings,
        "vector_index": vector_index,
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_dim": config.EMBEDDING_DIM,
    }


@router.get("/documents")
def list_documents():
    try:
        docs = list(db.get_db().documents.find({}, {"_id": 0}).sort("uploaded_at", -1))
    except Exception as e:
        raise HTTPException(503, detail={"error": f"MongoDB unavailable: {e}"})
    for d in docs:
        if hasattr(d.get("uploaded_at"), "isoformat"):
            d["uploaded_at"] = d["uploaded_at"].isoformat()
        d["embedding_problem"] = _embedding_mismatch(d)
    return {"documents": docs}


@router.delete("/documents/{pdf_uuid}")
def delete_document(pdf_uuid: str):
    try:
        d = db.get_db()
        d.chunks.delete_many({"pdf_uuid": pdf_uuid})
        d.table_rows.delete_many({"pdf_uuid": pdf_uuid})
        d.tables.delete_many({"pdf_uuid": pdf_uuid})
        res = d.documents.delete_one({"pdf_uuid": pdf_uuid})
    except Exception as e:
        raise HTTPException(503, detail={"error": f"MongoDB unavailable: {e}"})
    if not res.deleted_count:
        raise HTTPException(404, detail={"error": "Document not found"})
    return {"success": True}


@router.post("/uploadpdf")
def upload_pdf(file: UploadFile = File(...)):
    name = file.filename or "upload.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, detail={"error": "Only PDF files are supported"})
    data = file.file.read()
    if not data:
        raise HTTPException(400, detail={"error": "The file is empty."})
    if len(data) > config.MAX_FILE_SIZE:
        raise HTTPException(413, detail={"error": f"File exceeds {config.MAX_FILE_SIZE // (1024 * 1024)}MB"})
    try:
        result = ingest.ingest_pdf(name, data)
    except ValueError as e:
        raise HTTPException(422, detail={"error": str(e)})
    except Exception as e:
        logger.error("Upload failed", exc_info=True)
        raise HTTPException(500, detail={"error": friendly_error(e)})
    return {"success": True, "message": "PDF processed", **result}


@router.post("/answer/traditional", response_model=AnswerResponse)
def answer_traditional(req: QueryRequest):
    """Left pane: classic RAG. Vector top-k over all chunks, one LLM call, no tools."""
    q = _clean_query(req)
    try:
        _check_scope(req.pdf_uuid)
        t0 = time.perf_counter()
        found = retrieval.vector_search(q, req.pdf_uuid)
        passages = found["passages"]
        retrieve_ms = int((time.perf_counter() - t0) * 1000)
        if not passages:
            return AnswerResponse(answer="I couldn't find anything relevant. Upload a PDF first.", success=True)
        t1 = time.perf_counter()
        out = llm.generate_answer(q, passages)
        llm_ms = int((time.perf_counter() - t1) * 1000)
        return AnswerResponse(
            answer=out["text"],
            success=True,
            sources=[Source(**p) for p in passages],
            timings={"retrieve_ms": retrieve_ms, "llm_ms": llm_ms},
            mongo=found["mongo"],
            llm_io=out["io"],
        )
    except Exception as e:
        logger.error("Traditional answer failed", exc_info=True)
        msg = friendly_error(e)
        return AnswerResponse(answer=f"Error: {msg}", success=False, error=msg)


@router.post("/answer/hybrid", response_model=AnswerResponse)
def answer_hybrid(req: QueryRequest):
    """Right pane: LangChain agent choosing between table queries and document search."""
    q = _clean_query(req)
    try:
        _check_scope(req.pdf_uuid)
        result = agent.run_agent(q, req.pdf_uuid)
        return AnswerResponse(
            answer=result["answer"],
            success=True,
            trace=[TraceStep(**s) for s in result["trace"]],
            timings={"total_ms": result["latency_ms"]},
            llm_trace=result["llm_trace"],
            usage={"model": result["model"], "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"]},
        )
    except Exception as e:
        logger.error("Hybrid answer failed", exc_info=True)
        msg = friendly_error(e)
        return AnswerResponse(answer=f"Error: {msg}", success=False, error=msg)
