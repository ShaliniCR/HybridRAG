"""End-to-end test: golden questions through the running API (one or both panes), scored per category.

Start the backend first (make run-backend), upload the sample PDFs, then from the repo root:
    python -m evals.run_end_to_end                       # both panes, with LLM judges
    python -m evals.run_end_to_end --pane traditional    # only the traditional pane
    python -m evals.run_end_to_end --pane hybrid         # only the hybrid pane
    python -m evals.run_end_to_end --no-judge            # free: only exact number, tool and status checks
"""
import argparse

import pandas as pd
import requests

from .common import API, load_gold, pdf_uuids_from_api, require_pdfs
from .judges import judge_behavior, judge_correctness
from .metrics import number_matches

TARGETS = {"correct": 0.90, "behavior_ok": 0.95, "right_tools": 0.95}  # starting bars: set your own


def ask_app(pane, question, pdf_uuid):
    resp = requests.post(f"{API}/answer/{pane}", json={"query": question, "pdf_uuid": pdf_uuid}, timeout=180)
    return resp.status_code, (resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {})


def score(row, pane, uuid, use_judge):
    status, r = ask_app(pane, row["question"], uuid)
    answer = r.get("answer", "")
    out = {"id": row["id"], "case": row["case"], "category": row["category"], "pane": pane, "status": status,
           "ms": r.get("timings", {}).get("total_ms") or sum(r.get("timings", {}).values()), "answer": answer[:300]}
    if row["expected_status"] != 200:                       # e.g. blank question -> HTTP 400
        out["behavior_ok"] = float(status == row["expected_status"])
        return out
    usage = r.get("usage") or (r.get("llm_io") or {})
    out["tokens"] = (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)

    if row["expected_value"] is not None:                   # number questions: exact check, no judge
        out["correct"] = float(number_matches(answer, row["expected_value"]))
    elif row["reference_answer"] and use_judge:
        out["correct"] = float(judge_correctness(row["question"], row["reference_answer"], answer)["answer"] == "Pass")

    if row["expected_behavior"] and use_judge:
        out["behavior_ok"] = float(judge_behavior(row["question"], row["expected_behavior"], answer)["answer"] == "Pass")
    if row["category"] == "right_document" and pane == "traditional":
        out["right_doc"] = float(all(s.get("filename") == row["pdf"] for s in r.get("sources", [])))

    if pane == "hybrid":
        used = {s.get("tool") for s in r.get("trace", [])}
        out["tools_used"] = ",".join(sorted(t for t in used if t))
        if row["expected_tools"]:
            out["right_tools"] = float(set(row["expected_tools"]) <= used)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true", help="skip LLM judges (exact checks only)")
    ap.add_argument("--pane", choices=["traditional", "hybrid", "both"], default="both")
    args = ap.parse_args()
    use_judge = not args.no_judge
    panes = ("traditional", "hybrid") if args.pane == "both" else (args.pane,)

    rows = load_gold()
    uuids = pdf_uuids_from_api()
    require_pdfs(rows, uuids)

    results = []
    for row in rows:
        for pane in panes:
            res = score(row, pane, uuids[row["pdf"]], use_judge)
            results.append(res)
            print(f"{row['id']} {pane:11} correct={res.get('correct', '-')!s:4} "
                  f"behavior={res.get('behavior_ok', '-')!s:4} tools={res.get('right_tools', '-')!s:4} {res['ms']} ms")

    df = pd.DataFrame(results)
    out_file = "evals/results.csv" if args.pane == "both" else f"evals/results_{args.pane}.csv"
    df.to_csv(out_file, index=False)

    print("\n=== SCORECARD (mean of each check; blank = not applicable) ===")
    cols = [c for c in ("correct", "behavior_ok", "right_tools", "right_doc") if c in df]
    overall = df.groupby("pane")[cols].mean().round(2)
    print(overall.to_string())
    for col, target in TARGETS.items():
        for pane in overall.index:
            if col in overall and pd.notna(overall.loc[pane, col]):
                verdict = "meets" if overall.loc[pane, col] >= target else "BELOW"
                print(f"  {pane:11} {col:12} {overall.loc[pane, col]:.2f}  {verdict} target {target}")
    print("\nSpeed and cost (median per answer):")
    print(df.groupby("pane")[[c for c in ("ms", "tokens") if c in df]].median().round(0).to_string())
    print("\n=== PER CATEGORY ===")
    print(df.pivot_table(index="category", columns="pane", values=cols).round(2).to_string())
    print(f"\nSaved {out_file}  (open it and read every failing answer)")


if __name__ == "__main__":
    main()
