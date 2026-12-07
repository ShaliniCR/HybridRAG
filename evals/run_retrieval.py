"""Step 2: retrieval quality. Hit@k and MRR@k for traditional (vector) and hybrid search.

Run from the repo root (MongoDB reachable, sample PDFs uploaded):
    python -m evals.run_retrieval                          # both pipelines, k = 5 (the app's TOP_K)
    python -m evals.run_retrieval --pipeline traditional   # only traditional (vector search)
    python -m evals.run_retrieval --pipeline hybrid        # only hybrid (vector + keyword search)
    python -m evals.run_retrieval --k 10
A chunk counts as relevant if it contains the row's gold_answer_text, so results survive re-chunking.
"""
import argparse
import csv
from collections import defaultdict

from .common import backend, load_gold, pdf_uuids_from_db, require_pdfs
from .metrics import rank_all_found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--pipeline", choices=["traditional", "hybrid", "both"], default="both")
    args = ap.parse_args()
    k = args.k

    retrieval = backend("retrieval")
    rows = [r for r in load_gold() if r["gold_answer_text"]]
    uuids = pdf_uuids_from_db()
    require_pdfs(rows, uuids)

    results = []
    pipelines = [("traditional", retrieval.vector_search), ("hybrid", retrieval.hybrid_search)]
    pipelines = [(n, f) for n, f in pipelines if args.pipeline in (n, "both")]
    for name, search in pipelines:
        for r in rows:
            passages = search(r["question"], pdf_uuid=uuids[r["pdf"]], top_k=k)["passages"]
            rank = rank_all_found(passages, r["gold_answer_text"], k)
            results.append({"pipeline": name, "id": r["id"], "category": r["category"], "rank": rank or "",
                            "hit": 1 if rank else 0, "rr": round(1 / rank, 3) if rank else 0})

    with open("evals/results_retrieval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    for name, _ in pipelines:
        mine = [x for x in results if x["pipeline"] == name]
        print(f"\n{name.upper():12} Hit@{k} {sum(x['hit'] for x in mine) / len(mine):.2f}   "
              f"MRR@{k} {sum(x['rr'] for x in mine) / len(mine):.2f}   ({len(mine)} questions)")
        by_cat = defaultdict(list)
        for x in mine:
            by_cat[x["category"]].append(x["hit"])
        for cat, hits in sorted(by_cat.items()):
            print(f"   {cat:24} Hit@{k} {sum(hits) / len(hits):.2f}")
        misses = [x["id"] for x in mine if not x["hit"]]
        print("   missed:", ", ".join(misses) or "none")
    print("\nSaved evals/results_retrieval.csv")


if __name__ == "__main__":
    main()
