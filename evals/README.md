# Evaluating the RAG pipelines in this repo

This folder answers one question: **how good are our two RAG pipelines, and where do they fail?**

- **Traditional RAG** (left pane, `POST /api/answer/traditional`): Atlas `$vectorSearch` returns the top 5 chunks, then one Claude call answers.
- **Hybrid RAG** (right pane, `POST /api/answer/hybrid`): a LangChain agent where Claude picks `query_table` (a guarded MongoDB aggregation over table rows) and/or `search_documents` (vector + keyword search fused with RRF).

We test both on the same **golden dataset**: a fixed, hand-checked set of questions with known right answers.

## What is in this folder

| File | What it is |
|---|---|
| `sample_docs/acme_annual_report_2024.pdf` | Mock annual report (fictional company): text, a products table, a growth table, and a sales table that runs from page 3 onto page 4 |
| `sample_docs/acme_contractor_handbook.pdf` | Mock handbook, used for the "right document" test |
| `gold.jsonl` | The golden dataset: 24 questions covering all 21 test cases, with right answers |
| `build_sample_data.py` | Rebuilds the two PDFs and `gold.jsonl` from the same numbers, so they always agree |
| `metrics.py` | Hit@k, MRR, Precision/Recall@k, NDCG, number matching |
| `judges.py` | LLM-as-judge checks: faithfulness, relevance, correctness, expected behaviour |
| `run_retrieval.py` | Step 5: retrieval quality of both pipelines |
| `run_generation.py` | Step 6: faithfulness and relevance of traditional answers, plus the context-swap test |
| `run_end_to_end.py` | Step 7: every golden question through both panes, with a scorecard |
| `make_gold_candidates.py` | Step 10: draft questions from your own PDFs, for review |
| `run_ragas.py` | Optional: the same checks with the RAGAS library |
| `../tests/test_evals_metrics.py` | Unit tests for the metrics and the golden dataset |

## Who does what

- **AI engineer**: runs the scripts, keeps the results table, fills `expected_tools` and `gold_answer_text`.
- **Domain expert**: writes or checks `reference_answer` and `expected_value`, and judges whether questions are realistic.

---

## Step 1: Get the code

```bash
git pull
```
**Why:** the eval scripts and the golden dataset live in `evals/`.
**You will see:** the `evals/` folder and `tests/test_evals_metrics.py`.

## Step 2: Set up and start the app (in VS Code)

Open the repo folder in VS Code, then in the terminal.

**Windows (PowerShell):**
```powershell
copy .env.template .env                      # then fill in MONGODB_URI, ANTHROPIC_API_KEY, GEMINI_API_KEY
pip install -r requirements.txt
pip install -r evals/requirements-evals.txt
cd frontend; npm install; cd ..
python app.py                                # terminal 1, port 8000 (or: uvicorn app:app --port 8000)
cd frontend; npm run dev                     # terminal 2, http://localhost:5173
```

**Mac / Linux:**
```bash
cp .env.template .env
make install
pip install -r evals/requirements-evals.txt
make run-backend             # terminal 1, port 8000
make run-frontend            # terminal 2, http://localhost:5173
```
**Why:** the evals call the same code and the same API that users use.
**You will see:** `GET http://localhost:8000/api/health` returns `"status": "healthy"`.

## Step 3: Upload the two sample PDFs

In the app, upload `evals/sample_docs/acme_annual_report_2024.pdf` and `evals/sample_docs/acme_contractor_handbook.pdf`.
**Why:** every golden answer is about these exact PDFs. The scripts find them by file name.
**You will see:** both files in the document list. (To rebuild them: `python -m evals.build_sample_data`.)

## Step 4: Look at the golden dataset and run the unit tests

Open `evals/gold.jsonl`. Each line is one test question:

| Field | Meaning |
|---|---|
| `id`, `case`, `category` | Which of the 21 test cases it covers |
| `pdf` | Which PDF the question is about (the scripts scope the search to it) |
| `answer_type` | `text`, `table`, `mixed` or `none` (no answer expected): decides which checks run |
| `expected_tools` | Hybrid only: the tool(s) that should be called |
| `expected_value` | For number questions: the exact number (checked without any LLM) |
| `gold_answer_text` | Words the right chunk must contain (for retrieval checks; survives re-chunking) |
| `reference_answer` | The right answer in words (for the correctness judge) |
| `expected_behavior` | For edge cases: what a good answer does (for the behaviour judge) |
| `expected_status` | HTTP status expected (400 for the blank question) |

```bash
python -m unittest tests.test_evals_metrics -v
```
**Why:** proves the metrics work and that all 21 cases are covered before you trust any score.
**You will see:** `OK`.

## Step 5: Measure retrieval (no LLM cost)

```bash
python -m evals.run_retrieval                          # both pipelines
python -m evals.run_retrieval --pipeline traditional   # or only one: traditional / hybrid
python -m evals.run_retrieval --k 10                   # look deeper than the top 5
```
**Why:** if the right chunk is never retrieved, no prompt can fix the answer. Test the retriever on its own first.
**How it works:** for each text/mixed question it calls `vector_search` (traditional) and `hybrid_search`, then checks whether a chunk containing `gold_answer_text` is in the top k.
**You will see:** Hit@5 and MRR@5 per pipeline, Hit@5 per category, and the ids of missed questions. Saved to `evals/results_retrieval.csv`.

## Step 6: Judge the traditional answers, and test grounding

```bash
python -m evals.run_generation --swap
```
**Why:** good retrieval is not enough; the answer must stick to the retrieved chunks (faithfulness) and answer the question (relevance). The context swap gives Claude chunks from the *other* PDF: if it still gives the right answer, it is answering from memory, not from the documents.
**You will see:** a Pass/Fail per question, the two pass rates, and how many swapped answers still leaked the gold answer. Read the reason for every Fail in `evals/results_generation.csv`.

## Step 7: Run both panes end to end

```bash
python -m evals.run_end_to_end                      # both panes, uses LLM judges for text answers and edge cases
python -m evals.run_end_to_end --pane traditional   # or only one pane: traditional / hybrid
python -m evals.run_end_to_end --no-judge           # free run: exact number, tool and status checks only
```
**Why:** this is what users actually experience. Every golden question goes through both API endpoints.
**How each answer is scored:**
- number questions: the answer must contain `expected_value` (exact, no LLM)
- text questions: the correctness judge compares it with `reference_answer`
- edge cases: the behaviour judge checks `expected_behavior`; the blank question must return HTTP 400
- hybrid: the tools in the trace must include `expected_tools`
- right document (traditional): every source must come from the chosen PDF
- speed and cost: `ms` and `tokens` per answer

**You will see:** a scorecard per pane with "meets" or "BELOW" against starting targets, the median speed and tokens, and a per-category table. Everything is saved to `evals/results.csv`.

## Step 8: Read the scorecard and diagnose each failure

- **Read per category, not only overall.** 85% overall can hide failing table sums.
- **Small sets are noisy.** With 24 questions one question is about 4 points. Do not celebrate or panic over a few points.
- **Expect** traditional to fail most table cases (count, sum, rank, filter): that is the gap hybrid is built to close.
- For each failure, use the 2×2:

| | Answer right | Answer wrong |
|---|---|---|
| **Right chunk retrieved** | Working: keep as a regression test | Generation problem: prompt, model, too many chunks |
| **Right chunk not retrieved** | Lucky / from memory: grounding risk, check the context swap | Retrieval problem: chunking, `TOP_K`, keyword or hybrid search |

## Step 9: Change one thing, re-run, compare

Change one setting in `.env` (`CHUNK_SIZE`, `CHUNK_OVERLAP` or `TOP_K`), restart the backend, delete and re-upload the PDFs (chunks are rebuilt), then repeat Steps 5 to 7. Keep a table of every run.
**Why:** only one change at a time tells you what caused the difference.

## Step 10: Build a golden set for your own PDFs

```bash
python -m evals.make_gold_candidates --n 30
```
**Why:** the sample set proves the method; your real PDFs need their own questions.
**Then:** read every row in `evals/gold_candidates.jsonl`, keep the realistic ones, fix the wording, give each a category, add table questions with `expected_value`, add the edge cases (unanswerable, ambiguous, injection, unsafe, blank), and save them in `gold.jsonl`. Add every real failure you see in production as a new row. Never put golden questions into prompts.

## Optional: RAGAS

```bash
pip install ragas langchain-anthropic langchain-google-genai
python -m evals.run_ragas
```
Context recall, context precision, faithfulness and answer relevancy for the traditional pipeline. These scores also come from an LLM judge: check a few against your own judgement before trusting them.

## Before trusting any LLM judge

Label 20 to 30 answers yourself (Pass/Fail), run the judge on the same answers, and check how often it agrees on real Passes (TPR) and real Fails (TNR). Set `EVAL_JUDGE_MODEL` in `.env` to use a different model from the app if you can.
