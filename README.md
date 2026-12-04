# HybridRAG

PDF Q&A with a React UI that compares two pipelines side by side. **Gemini** is used only for embeddings, **Anthropic Claude** writes the answers, **MongoDB** stores everything.

## How it works

**Upload:** pdfplumber extracts text and tables. Text is chunked and embedded (Gemini). Tables are normalised (headers detected, multi-page tables merged, numbers like `$1,234` parsed) and stored as typed rows in MongoDB, and also as markdown chunks.

**Left pane, traditional RAG:** Atlas Vector Search (`$vectorSearch`) over all chunks, then one Claude call.

**Right pane, hybrid AI RAG:** a LangChain agent with two tools, and Claude picks which to call:
- `query_table`: Claude writes a MongoDB aggregation pipeline over a table (counts, sums, rankings, filters). Pipelines are validated: only safe stages, no `$out`/`$lookup`/`$function`, result and time capped.
- `search_documents`: Atlas Vector Search plus MongoDB keyword search over the text, merged with Reciprocal Rank Fusion.

Data questions use the first, text questions the second, mixed questions use both. The tool calls are shown under each answer.

## Run
1. Copy `.env.template` to `.env`; set `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `MONGODB_URI`.
2. MongoDB: use an Atlas URI. The app creates the `hrag_vector` Atlas Vector Search index on first start (about a minute to build). Without Atlas Search (e.g. local Docker via `make mongo`) it falls back to comparing vectors in the app; set `USE_ATLAS_VECTOR=false` to force that.
3. `make install`, then `make run-backend` (port 8000) and `make run-frontend` (http://localhost:5173).
4. `make test` runs the unit tests.

API: `GET /health`, `GET /documents`, `DELETE /documents/{id}`, `POST /uploadpdf`, `POST /answer/traditional`, `POST /answer/hybrid`.
