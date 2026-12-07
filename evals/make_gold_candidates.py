"""Draft golden-dataset rows from YOUR uploaded PDFs (synthetic questions), for a person to review.

Run from the repo root:  python -m evals.make_gold_candidates --n 30
Writes evals/gold_candidates.jsonl. Read every row; copy the good ones into evals/gold.jsonl,
fix the wording, and give each a category. Never copy them blindly: synthetic questions are
often too easy and reuse the chunk's exact words.
"""
import argparse
import json
import random

from .common import backend
from .judges import ask

GEN_PROMPT = """You are generating test questions for a document question-answering system.
From the chunk below, pick one specific, self-contained fact. Write a question a real user might
ask that is answered by that fact alone. Also copy a SHORT exact phrase (2-6 words) from the chunk
that contains the answer.
If the chunk has no useful fact, return {{"skip": true}}.
Return only JSON: {{"question": "...", "answer": "...", "answer_span": "..."}}

Chunk:
{chunk}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    n = ap.parse_args().n

    chunks = list(backend("db").get_db().chunks.find({}, {"text": 1, "filename": 1}))
    random.seed(0)
    picked = random.sample(chunks, min(n, len(chunks)))
    kept = 0
    with open("evals/gold_candidates.jsonl", "w", encoding="utf-8") as f:
        for i, c in enumerate(picked, start=1):
            reply = ask(GEN_PROMPT.format(chunk=c["text"]))
            try:
                d = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
            except ValueError:
                continue
            if d.get("skip") or d.get("answer_span", "").lower() not in c["text"].lower():
                continue  # drop questions whose answer phrase is not really in the chunk
            row = {"id": f"S{i:02d}", "case": 1, "category": "synthetic_single_fact", "pdf": c.get("filename"),
                   "question": d["question"], "answer_type": "text", "expected_tools": ["search_documents"],
                   "expected_value": None, "gold_answer_text": [d["answer_span"]], "reference_answer": d["answer"],
                   "expected_behavior": "", "expected_status": 200, "source": "synthetic"}
            f.write(json.dumps(row) + "\n")
            kept += 1
    print(f"Wrote {kept} candidate rows to evals/gold_candidates.jsonl. Review them before using any.")


if __name__ == "__main__":
    main()
