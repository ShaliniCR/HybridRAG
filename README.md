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

**Windows (PowerShell):** `powershell -ExecutionPolicy Bypass -File .\start-windows.ps1` creates `.env` if missing, installs everything and opens the backend, the frontend and the browser.

## Checking it works
- **Offline tests** (no keys, no database: in-memory MongoDB and fake embeddings): `pip install -r requirements-dev.txt`, then `pytest`. They cover setup mistakes, the FIFA sample table (Brazil = 21 wins, 1966 final 4–2), the full upload → ask → delete path, bad uploads, and partial-upload cleanup.
- **Live smoke test** (real MongoDB, Gemini and Claude): `python scripts/smoke_test.py` for local, or `python scripts/smoke_test.py https://your-app.onrender.com` for Render. It checks health and the `hrag_vector` index, uploads the FIFA PDF if needed, asks the three assignment questions and checks which tools the right pane used.
- **`/api/health`** says in plain words what is wrong (placeholder `<db_password>`, a missing or wrong key, Atlas unreachable, index not READY or the wrong size, PDFs embedded with another model). The same messages appear in a banner in the app.

API (all under `/api`): `GET /api/health`, `GET /api/documents`, `DELETE /api/documents/{id}`, `POST /api/uploadpdf`, `POST /api/answer/traditional`, `POST /api/answer/hybrid`.

## Deploy on Render
One web service runs both the API and the React app (the Docker image builds the frontend, and FastAPI serves it).
1. Push this repo to GitHub.
2. In Render: **New → Blueprint**, pick the repo. It reads `render.yaml`.
3. Set the secrets when asked: `MONGODB_URI`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`.
4. In MongoDB Atlas → **Network Access**, allow Render to connect (Render's outbound IPs change, so most people allow `0.0.0.0/0`).
5. Open the service URL. On first start the app creates the `hrag_vector` search index (about a minute); until it is ready, search falls back to the in-app method.

Notes: `EMBEDDING_MODEL` must be the same model your PDFs were embedded with. The free plan sleeps when idle, so the first request after a pause is slow.
