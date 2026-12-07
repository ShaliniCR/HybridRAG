"""The 'hybrid AI RAG' agent: a LangChain agent with two tools.

- search_documents: dynamic RAG over the narrative text (hybrid vector + keyword search)
- query_table:      dynamic MongoDB aggregation pipeline over extracted tables

Claude decides which tool(s) to call, so data questions, text questions and mixed
questions are all handled by the same loop.
"""
import json
import logging
import time
from typing import Any, Dict, List, Optional

from bson import json_util
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool

from .config import config
from .db import PREFIX, get_db
from .query_guard import MAX_ROWS, MAX_TIME_MS, validate_pipeline
from .retrieval import hybrid_search

logger = logging.getLogger(__name__)

MAX_CATALOG_TABLES = 30
RESULT_CHARS = 6000

SYSTEM_TEMPLATE = """You answer questions about the user's PDFs using two tools.
- query_table(table_id, pipeline): MongoDB aggregation over one table. For counts, sums, averages, rankings, filters.
- search_documents(query, top_k): searches the document prose. For explanations, history, people, "what/why/who".

Use the fewest tools needed: table-only question -> query_table only; prose-only question -> search_documents only;
both ONLY when the question asks for a data fact AND a narrative fact. Never add a second tool for extra context.
Never do arithmetic yourself when query_table can.

Rows are {{"row": {{<column>: value}}}}. Use "$row.col" in expressions, and the key "row.col" in $match/$sort before any $group.
Stages: $match $group $sort $limit $skip $project $addFields $set $unset $unwind $count. Max {max_rows} rows. On an error, fix the pipeline and retry.
Use only catalog columns. Cite page numbers for document text. If the answer is not there, say so. Be concise.

TABLES:
{catalog}"""


def _scope_filter(pdf_uuid: Optional[str]) -> dict:
    return {"pdf_uuid": pdf_uuid} if pdf_uuid else {}


def build_catalog(pdf_uuid: Optional[str]) -> List[dict]:
    return list(
        get_db().tables.find(_scope_filter(pdf_uuid), {"_id": 0}).limit(MAX_CATALOG_TABLES)
    )


def format_catalog(tables: List[dict]) -> str:
    if not tables:
        return "(no tables were extracted from the available documents)"
    blocks = []
    for t in tables:
        cols = ", ".join(f"{c['name']} ({c['type']})" for c in t["columns"])
        sample = json.dumps((t.get("sample_rows") or [{}])[0], default=str)
        blocks.append(
            f"- {t['table_id']} | {t['name']} of {t['filename']} | {t['row_count']} rows\n"
            f"  columns: {cols}\n  e.g. {sample}"
        )
    return "\n".join(blocks)


def _build_tools(pdf_uuid: Optional[str], tables_by_id: Dict[str, dict]):
    """Tools return (text for the model, artifact for the UI trace)."""

    @tool(response_format="content_and_artifact")
    def query_table(table_id: str, pipeline: List[Dict[str, Any]]):
        """Run a MongoDB aggregation pipeline over one table's rows (fields live under 'row.')."""
        t0 = time.perf_counter()
        table = tables_by_id.get(table_id)
        if table is None:
            msg = f"Error: unknown table_id. Valid ids: {sorted(tables_by_id)}"
            return msg, {"error": msg}
        try:
            safe = validate_pipeline(pipeline)
            full = [{"$match": {"table_id": table_id}}, *safe]
            rows = list(get_db().table_rows.aggregate(full, maxTimeMS=MAX_TIME_MS))
        except ValueError as e:
            return f"Error: {e}", {"error": str(e), "table": table["name"]}
        except Exception as e:
            return f"Error running pipeline: {e}", {"error": str(e), "table": table["name"]}
        out = json_util.dumps(rows, default=str)  # keep _id: it is the group key after $group
        if len(out) > RESULT_CHARS:
            out = out[:RESULT_CHARS] + " ...[truncated, refine the pipeline]"
        artifact = {
            "table": table["name"],
            "collection": PREFIX + "table_rows",
            "executed_pipeline": json.loads(json_util.dumps(full)),  # exactly what ran in MongoDB
            "row_count": len(rows),
            "rows": json.loads(json_util.dumps(rows, default=str)),
            "ms": int((time.perf_counter() - t0) * 1000),
        }
        return out or "[]", artifact

    @tool(response_format="content_and_artifact")
    def search_documents(query: str, top_k: int = 5):
        """Search the narrative text of the documents (hybrid vector + keyword). top_k is 1-10."""
        t0 = time.perf_counter()
        top_k = max(1, min(int(top_k), 10))
        found = hybrid_search(query, pdf_uuid, top_k, kind="text")
        passages = found["passages"]
        ms = int((time.perf_counter() - t0) * 1000)
        if not passages:
            return "No relevant text found.", {"passages": [], "mongo": found["mongo"], "ms": ms}
        text = "\n\n".join(
            f"[{i}] ({p['filename']}, page {p['page']})\n{p['text']}" for i, p in enumerate(passages, start=1)
        )
        return text, {"passages": passages, "mongo": found["mongo"], "ms": ms}

    return [query_table, search_documents]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def run_agent(question: str, pdf_uuid: Optional[str] = None) -> dict:
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    catalog = build_catalog(pdf_uuid)
    tables_by_id = {t["table_id"]: t for t in catalog}
    model = ChatAnthropic(model=config.ANTHROPIC_MODEL, api_key=config.ANTHROPIC_API_KEY, max_tokens=2000,
                          max_retries=3, default_request_timeout=90)
    system_prompt = SYSTEM_TEMPLATE.format(max_rows=MAX_ROWS, catalog=format_catalog(catalog))
    # Mark the (tools + system prompt) prefix cacheable: it is identical on every model call.
    cached_system = SystemMessage(content=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}])
    agent = create_agent(model, _build_tools(pdf_uuid, tables_by_id), system_prompt=cached_system)
    t0 = time.perf_counter()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 14},  # ~6 tool calls max
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)

    trace: List[dict] = []
    by_call: Dict[str, dict] = {}
    for m in result["messages"]:
        if m.type == "ai":
            thought = _text(m.content).strip()
            for i, c in enumerate(m.tool_calls):
                step = {"tool": c["name"], "args": c["args"], "result": None, "thought": thought if i == 0 and thought else None}
                trace.append(step)
                by_call[c["id"]] = step
        elif m.type == "tool" and m.tool_call_id in by_call:
            step = by_call[m.tool_call_id]
            step["result"] = _text(m.content)[:1500]
            if isinstance(m.artifact, dict):
                step.update(m.artifact)

    # Exact conversation with the model: what it was sent, what it replied, what tool results were fed back.
    llm_trace: List[dict] = [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}]
    tokens_in = tokens_out = 0
    for m in result["messages"]:
        if m.type == "ai":
            usage = getattr(m, "usage_metadata", None) or {}
            tokens_in += usage.get("input_tokens", 0)
            tokens_out += usage.get("output_tokens", 0)
            llm_trace.append({
                "role": "assistant",
                "text": _text(m.content),
                "tool_calls": [{"name": c["name"], "args": c["args"]} for c in m.tool_calls],
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "cache_read": (usage.get("input_token_details") or {}).get("cache_read"),
                "cache_write": (usage.get("input_token_details") or {}).get("cache_creation"),
            })
        elif m.type == "tool":
            llm_trace.append({"role": "tool", "name": m.name, "content": _text(m.content)})

    answer = next((_text(m.content) for m in reversed(result["messages"]) if m.type == "ai" and _text(m.content)), "")
    return {
        "answer": answer or "I could not produce an answer.",
        "trace": trace,
        "latency_ms": latency_ms,
        "llm_trace": llm_trace,
        "model": config.ANTHROPIC_MODEL,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
    }
