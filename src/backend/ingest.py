import io
import logging
import uuid
from datetime import datetime, timezone
from typing import List, Tuple

import pdfplumber

from .config import config
from .db import get_db
from .embeddings import embed
from .tables import build_tables, table_markdown_chunks

logger = logging.getLogger(__name__)


def split_text(text: str, size: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


def extract_pdf(data: bytes) -> Tuple[List[dict], List[Tuple[int, List[List]]], int]:
    """Return (text_chunks, raw_tables[(page, rows)], page_count)."""
    text_chunks: List[dict] = []
    raw_tables: List[Tuple[int, List[List]]] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages = len(pdf.pages)
        for n, page in enumerate(pdf.pages, start=1):
            found = page.find_tables()
            prose = page
            for t in found:  # drop table areas so prose chunks hold only real prose
                prose = prose.outside_bbox(t.bbox)
            for piece in split_text(prose.extract_text() or "", config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                text_chunks.append({"text": piece, "page": n, "kind": "text"})
            for t in found:
                raw_tables.append((n, t.extract()))
    return text_chunks, raw_tables, pages


def ingest_pdf(filename: str, data: bytes) -> dict:
    text_chunks, raw_tables, pages = extract_pdf(data)
    tables = build_tables(raw_tables)

    # Table markdown chunks feed the plain-RAG pane (and keyword search); the structured rows feed the SQL-like tool.
    table_chunks = []
    for t in tables:
        for md in table_markdown_chunks(t, config.CHUNK_SIZE):
            table_chunks.append({"text": md, "page": t["pages"][0], "kind": "table"})
    chunks = text_chunks + table_chunks
    if not chunks:
        raise ValueError("No extractable text or tables found in this PDF (scanned image?).")

    vectors = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    pdf_uuid = str(uuid.uuid4())
    db = get_db()
    db.chunks.insert_many(
        [{**c, "pdf_uuid": pdf_uuid, "filename": filename, "embedding": v} for c, v in zip(chunks, vectors)]
    )

    for i, t in enumerate(tables, start=1):
        table_id = f"{pdf_uuid}:t{i}"
        pages_label = f"p.{t['pages'][0]}" if len(t["pages"]) == 1 else f"p.{t['pages'][0]}-{t['pages'][-1]}"
        db.tables.insert_one(
            {
                "table_id": table_id,
                "pdf_uuid": pdf_uuid,
                "filename": filename,
                "name": f"Table {i} ({pages_label})",
                "pages": t["pages"],
                "columns": t["columns"],
                "row_count": len(t["rows"]),
                "sample_rows": t["rows"][:3],
            }
        )
        db.table_rows.insert_many([{"table_id": table_id, "pdf_uuid": pdf_uuid, "row": r} for r in t["rows"]])

    db.documents.insert_one(
        {
            "pdf_uuid": pdf_uuid,
            "filename": filename,
            "pages": pages,
            "chunk_count": len(chunks),
            "table_count": len(tables),
            "uploaded_at": datetime.now(timezone.utc),
        }
    )
    logger.info("Ingested %s: %d chunks, %d tables", filename, len(chunks), len(tables))
    return {
        "pdf_uuid": pdf_uuid,
        "filename": filename,
        "pages": pages,
        "text_chunks_stored": len(text_chunks),
        "tables_stored": len(tables),
    }
