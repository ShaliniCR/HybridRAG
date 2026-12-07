"""Retrieval and answer metrics used by the eval scripts (pure Python, no API calls)."""
import math
import re


# ---- ranking metrics over chunk ids -------------------------------------------
def precision_at_k(ranked, relevant, k):     # ranked: list of chunk ids, best first
    return len(set(ranked[:k]) & relevant) / k  # relevant: set of gold chunk ids


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def hit_at_k(ranked, relevant, k):
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def mrr(runs, k):                            # runs: list of (ranked, relevant)
    total = 0
    for ranked, relevant in runs:
        for i, doc in enumerate(ranked[:k], start=1):
            if doc in relevant:
                total += 1 / i
                break
    return total / len(runs)


def dcg(rels, k):                            # rels: graded relevance, in ranked order
    return sum(r / math.log2(i + 1) for i, r in enumerate(rels[:k], start=1))


def ndcg(rels, k):
    ideal = dcg(sorted(rels, reverse=True), k)
    return dcg(rels, k) / ideal if ideal else 0.0


# ---- text-based relevance (survives re-chunking) ------------------------------
def rank_all_found(passages, texts, k):
    """1-based rank at which every gold text has appeared in the top k passages, else None.

    A passage counts as relevant if it contains a gold text (case-insensitive). For a
    multi-hop question with two gold texts, the rank is where the second one shows up.
    """
    needed = {t.lower() for t in texts}
    for i, p in enumerate(passages[:k], start=1):
        body = (p.get("text") or "").lower()
        needed = {t for t in needed if t not in body}
        if not needed:
            return i
    return None


# ---- numbers in answers ---------------------------------------------------------
_NUM = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(million|thousand|bn|billion|m|k)?\b", re.I)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9}


def numbers(text):
    """All numbers in a text: '$1,234.50' -> 1234.5, '$2.4 million' -> 2400000.0."""
    out = []
    for num, unit in _NUM.findall(text or ""):
        value = float(num.replace(",", ""))
        out.append(value * _SCALE.get(unit.lower(), 1) if unit else value)
    return out


def number_matches(answer, expected, tol=0.01):
    """True if the answer contains the expected number (within 1% for large values)."""
    tolerance = max(tol, abs(expected) * 0.001)
    return any(abs(n - expected) <= tolerance for n in numbers(answer))
