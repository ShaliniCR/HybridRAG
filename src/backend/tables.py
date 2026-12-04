"""Turn raw pdfplumber tables into clean, typed, queryable rows.

Raw PDF tables are messy: headers are sometimes missing, tables continue across pages,
and numbers arrive as strings like "$1,234" or "(56)". This module normalises them so a
Mongo aggregation pipeline can $sum / $sort / $group on real numeric fields.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

_CURRENCY = re.compile(r"[()$€£₹,%\s]")
_NUMERIC = re.compile(r"^-?\d+(\.\d+)?$")


def parse_number(value: Any) -> Optional[float]:
    """'$1,234.50' -> 1234.5, '(56)' -> -56, '12%' -> 12, 'abc' -> None."""
    s = str(value or "").strip()
    if not s:
        return None
    negative = s.startswith("(") and s.endswith(")")
    t = _CURRENCY.sub("", s)
    if not _NUMERIC.match(t):
        return None
    v = float(t)
    v = -v if negative else v
    return int(v) if v.is_integer() and "." not in t else v


def join_wrapped(cell: str) -> str:
    """Rejoin text that a narrow table cell wrapped across lines.

    "West\nGermany" -> "West Germany" (real space), but "Czechoslov\nakia" -> "Czechoslovakia"
    (the PDF broke the word mid-way: next line starts lowercase after a long fragment).
    """
    lines = [l.strip() for l in str(cell or "").split("\n") if l.strip()]
    if not lines:
        return ""
    out = lines[0]
    for nxt in lines[1:]:
        last_token = out.split(" ")[-1]
        mid_word = nxt[0].islower() and len(last_token) >= 6
        out += nxt if mid_word else " " + nxt
    return out


def clean_rows(rows: List[List]) -> List[List[str]]:
    out = []
    for r in rows:
        cells = [join_wrapped(c) for c in r]
        if any(cells):
            out.append(cells)
    return out


def is_header_row(row: List[str]) -> bool:
    """A header is mostly filled and contains no numbers."""
    filled = [c for c in row if c]
    if len(filled) < max(1, int(len(row) * 0.6)):
        return False
    return all(parse_number(c) is None for c in filled)


def snake(name: str, index: int) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    if not s:
        return f"col_{index + 1}"
    return f"c_{s}" if s[0].isdigit() else s


def unique_names(headers: List[str]) -> List[str]:
    seen: Dict[str, int] = {}
    names = []
    for i, h in enumerate(headers):
        n = snake(h, i)
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return names


def build_tables(raw: List[Tuple[int, List[List]]]) -> List[dict]:
    """raw: [(page, rows)] in page order.

    Returns [{"pages":[..], "columns":[{"name","label","type"}], "rows":[{col: value}]}].
    Merges tables that continue on the next page (same column count, header repeated or absent).
    """
    merged: List[dict] = []
    for page, rows in raw:
        rows = clean_rows(rows)
        if not rows:
            continue
        ncols = max(len(r) for r in rows)
        rows = [r + [""] * (ncols - len(r)) for r in rows]
        prev = merged[-1] if merged else None
        continues = prev and prev["pages"][-1] == page - 1 and prev["ncols"] == ncols

        if continues and [c.lower() for c in rows[0]] == [c.lower() for c in prev["header"]]:
            prev["data"].extend(rows[1:])
            prev["pages"].append(page)
        elif continues and not is_header_row(rows[0]):
            prev["data"].extend(rows)
            prev["pages"].append(page)
        elif is_header_row(rows[0]):
            merged.append({"pages": [page], "ncols": ncols, "header": rows[0], "data": rows[1:]})
        else:
            merged.append({"pages": [page], "ncols": ncols, "header": [""] * ncols, "data": rows})

    tables = []
    for t in merged:
        if not t["data"]:
            continue
        names = unique_names(t["header"])
        columns, rows = [], [dict() for _ in t["data"]]
        for ci, name in enumerate(names):
            cells = [r[ci] for r in t["data"]]
            non_empty = [c for c in cells if c]
            numeric = [parse_number(c) for c in non_empty]
            is_num = bool(non_empty) and sum(v is not None for v in numeric) / len(non_empty) >= 0.8
            columns.append({"name": name, "label": t["header"][ci] or name, "type": "number" if is_num else "string"})
            for ri, cell in enumerate(cells):
                if is_num:
                    rows[ri][name] = parse_number(cell)
                else:
                    rows[ri][name] = cell or None
        tables.append({"pages": t["pages"], "columns": columns, "rows": rows})
    return tables


def table_markdown_chunks(table: dict, max_chars: int) -> List[str]:
    """Render a table as markdown, split by rows (header repeated) so each piece fits a chunk."""
    labels = [c["label"] for c in table["columns"]]
    head = "| " + " | ".join(labels) + " |\n|" + "---|" * len(labels)
    lines = ["| " + " | ".join("" if r[c["name"]] is None else str(r[c["name"]]) for c in table["columns"]) + " |" for r in table["rows"]]
    chunks, cur = [], []
    size = len(head)
    for line in lines:
        if cur and size + len(line) > max_chars:
            chunks.append(head + "\n" + "\n".join(cur))
            cur, size = [], len(head)
        cur.append(line)
        size += len(line) + 1
    if cur:
        chunks.append(head + "\n" + "\n".join(cur))
    return chunks
