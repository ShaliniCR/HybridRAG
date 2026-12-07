"""Step 3: generation quality of the traditional pipeline (faithfulness and relevance judges),
plus Step 5: the context-swap grounding test.

Run from the repo root:
    python -m evals.run_generation           # judges every text and mixed question
    python -m evals.run_generation --swap    # also runs the context-swap test
"""
import argparse
import csv

from .common import backend, load_gold, pdf_uuids_from_db, require_pdfs
from .judges import judge_faithfulness, judge_relevance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap", action="store_true", help="also run the context-swap test")
    swap = ap.parse_args().swap

    retrieval, llm = backend("retrieval"), backend("llm")
    rows = load_gold(answer_types=("text", "mixed"))
    uuids = pdf_uuids_from_db()
    require_pdfs(rows, uuids)

    results = []
    for r in rows:
        passages = retrieval.vector_search(r["question"], pdf_uuid=uuids[r["pdf"]])["passages"]
        out = llm.generate_answer(r["question"], passages)
        faith = judge_faithfulness(out["io"]["prompt"], out["text"])  # exactly what Claude saw
        rel = judge_relevance(r["question"], out["text"])
        row = {"id": r["id"], "category": r["category"], "faithful": faith["answer"], "relevant": rel["answer"],
               "faith_reason": faith["reasoning"], "answer": out["text"][:300]}
        if swap:
            # give Claude passages from a DIFFERENT PDF; a grounded model should not give the gold answer
            other = next((u for name, u in uuids.items() if name != r["pdf"]), None)
            wrong = retrieval.vector_search(r["question"], pdf_uuid=other)["passages"] if other else []
            swapped = llm.generate_answer(r["question"], wrong)["text"] if wrong else ""
            leaked = any(t.lower() in swapped.lower() for t in r["gold_answer_text"])
            row["swap_still_answers"] = "YES (check grounding)" if leaked else "no"
        results.append(row)
        print(f"{r['id']}  faithful={faith['answer']:4}  relevant={rel['answer']:4}  {r['question'][:60]}")

    n = len(results)
    print(f"\nFaithfulness pass rate: {sum(x['faithful'] == 'Pass' for x in results) / n:.2f}")
    print(f"Relevance pass rate:    {sum(x['relevant'] == 'Pass' for x in results) / n:.2f}")
    if swap:
        print(f"Context swap: still gave the gold answer on {sum(x['swap_still_answers'] != 'no' for x in results)} of {n}")
    with open("evals/results_generation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print("Saved evals/results_generation.csv  (read the reasons for every Fail)")


if __name__ == "__main__":
    main()
