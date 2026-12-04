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


def _clean_query(req: QueryRequest) -> str:
    q = req.query.strip()
    if not q:
        raise HTTPException(400, detail={"error": "Please provide a question."})
    return q


@router.get("/")
@router.head("/")
def index():
    return {"message": "HybridRAG API", "version": "2.1.0"}


@router.get("/health")
def health():
    mongo = db.ping()
    services = {
        "mongodb": mongo,
        "anthropic_key": bool(config.ANTHROPIC_API_KEY),
        "gemini_key": bool(config.GEMINI_API_KEY),
    }
    ok = all(services.values())
    return {"status": "healthy" if ok else "degraded", "services": services, "overall_health": ok}


@router.get("/documents")
def list_documents():
    try:
        docs = list(db.get_db().documents.find({}, {"_id": 0}).sort("uploaded_at", -1))
    except Exception as e:
        raise HTTPException(503, detail={"error": f"MongoDB unavailable: {e}"})
    for d in docs:
        d["uploaded_at"] = d["uploaded_at"].isoformat()
    return {"documents": docs}


@router.delete("/documents/{pdf_uuid}")
def delete_document(pdf_uuid: str):
    d = db.get_db()
    d.chunks.delete_many({"pdf_uuid": pdf_uuid})
    d.table_rows.delete_many({"pdf_uuid": pdf_uuid})
    d.tables.delete_many({"pdf_uuid": pdf_uuid})
    res = d.documents.delete_one({"pdf_uuid": pdf_uuid})
    if not res.deleted_count:
        raise HTTPException(404, detail={"error": "Document not found"})
    return {"success": True}


@router.post("/uploadpdf")
def upload_pdf(file: UploadFile = File(...)):
    name = file.filename or "upload.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, detail={"error": "Only PDF files are supported"})
    data = file.file.read()
    if len(data) > config.MAX_FILE_SIZE:
        raise HTTPException(413, detail={"error": f"File exceeds {config.MAX_FILE_SIZE // (1024 * 1024)}MB"})
    try:
        result = ingest.ingest_pdf(name, data)
    except ValueError as e:
        raise HTTPException(422, detail={"error": str(e)})
    except Exception as e:
        logger.error("Upload failed", exc_info=True)
        raise HTTPException(500, detail={"error": str(e)})
    return {"success": True, "message": "PDF processed", **result}


@router.post("/answer/traditional", response_model=AnswerResponse)
def answer_traditional(req: QueryRequest):
    """Left pane: classic RAG. Vector top-k over all chunks, one LLM call, no tools."""
    q = _clean_query(req)
    try:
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
        return AnswerResponse(answer=f"Error: {e}", success=False, error=str(e))


@router.post("/answer/hybrid", response_model=AnswerResponse)
def answer_hybrid(req: QueryRequest):
    """Right pane: LangChain agent choosing between table queries and document search."""
    q = _clean_query(req)
    try:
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
        return AnswerResponse(answer=f"Error: {e}", success=False, error=str(e))
