"""Live end-to-end check of a running HybridRAG app (local or Render). Uses real MongoDB, Gemini and Claude.

    python scripts/smoke_test.py                                  # http://localhost:8000
    python scripts/smoke_test.py https://your-app.onrender.com    # your Render URL

It checks /api/health, uploads the FIFA sample PDF if it is not there yet, then asks the three
assignment questions and checks that the right pane used the right tool and got the right facts.
Exit code 0 means every check passed.
"""
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
PDF = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "fifa_world_cup.pdf"
PDF_NAME = "FIFA World Cup.pdf"

QUESTIONS = [
    # (type, question, tools the right pane must use, text the right answer must contain)
    ("Data", "How many matches did Brazil win?", {"query_table"}, ["21"]),
    ("Text", "Who was Jules Rimet?", {"search_documents"}, ["Rimet"]),
    ("Both", "England won in 1966. What was the score, and why was it a big deal?", {"query_table", "search_documents"}, ["4"]),
]

failures = []


def call(method, path, body=None, headers=None, timeout=180):
    req = urllib.request.Request(BASE + path, data=body, method=method, headers=headers or {})
    for attempt in range(6):  # Render's free plan sleeps: the first request can take ~1 minute
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            if e.code in (502, 503, 504) and attempt < 5:
                time.sleep(15)
                continue
            return e.code, json.loads(e.read() or b"null")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                print(f"  waiting for {BASE} ({e}) ...")
                time.sleep(15)
                continue
            raise


def check(ok, label, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + label + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failures.append(label)
    return ok


def post_json(path, payload):
    return call("POST", path, json.dumps(payload).encode(), {"Content-Type": "application/json"})


def upload(path):
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{PDF_NAME}"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return call("POST", "/api/uploadpdf", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def main():
    print(f"HybridRAG smoke test against {BASE}\n\n1. Health")
    status, h = call("GET", "/api/health")
    check(status == 200, "/api/health responds", status)
    check(h.get("overall_health") is True, "backend online (MongoDB + both keys OK)", "; ".join(h.get("problems", [])))
    vi = h.get("vector_index") or {}
    check(vi.get("status") == "READY", f"Atlas index {vi.get('name', 'hrag_vector')} is READY", vi.get("status"))
    for w in h.get("warnings", []):
        print("  note  " + w)
    if h.get("problems"):
        print("\nFix the problems above first.")
        return 1

    print("\n2. Sample PDF")
    status, d = call("GET", "/api/documents")
    docs = (d or {}).get("documents", [])
    fifa = next((x for x in docs if "fifa" in x["filename"].lower() and not x.get("embedding_problem")), None)
    if fifa is None:
        print("  uploading the FIFA World Cup PDF ...")
        status, res = upload(PDF)
        check(status == 200, "upload succeeded", res)
        pdf_uuid = (res or {}).get("pdf_uuid")
        check((res or {}).get("tables_stored") == 1, "1 table extracted", res)
    else:
        pdf_uuid = fifa["pdf_uuid"]
        check(fifa.get("table_count") == 1, "FIFA PDF already uploaded with its table", fifa)

    print("\n3. Questions")
    for kind, q, tools, must in QUESTIONS:
        print(f"  [{kind}] {q}")
        status, trad = post_json("/api/answer/traditional", {"query": q, "pdf_uuid": pdf_uuid})
        check(status == 200 and trad.get("success"), "left pane (Traditional RAG) answered", (trad or {}).get("error"))
        status, hyb = post_json("/api/answer/hybrid", {"query": q, "pdf_uuid": pdf_uuid})
        if not check(status == 200 and hyb.get("success"), "right pane (Hybrid AI RAG) answered", (hyb or {}).get("error")):
            continue
        used = {s["tool"] for s in hyb.get("trace", [])}
        check(tools <= used, f"right pane used {' + '.join(sorted(tools))}", f"used {sorted(used) or 'no tools'}")
        for m in must:
            check(m in hyb["answer"], f"right answer mentions {m!r}", hyb["answer"][:200])
        print("        -> " + hyb["answer"].replace("\n", " ")[:160])

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: " + "; ".join(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
