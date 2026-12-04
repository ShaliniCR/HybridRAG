"""Safety layer for LLM-written MongoDB aggregation pipelines."""
from typing import Any, List

MAX_ROWS = 100
MAX_STAGES = 12
MAX_TIME_MS = 5000

ALLOWED_STAGES = {
    "$match", "$group", "$sort", "$limit", "$skip", "$project",
    "$addFields", "$set", "$unset", "$unwind", "$count",
}
# Operators that can write, execute JS, or reach other collections.
FORBIDDEN_OPERATORS = {
    "$where", "$function", "$accumulator", "$out", "$merge", "$lookup",
    "$graphLookup", "$unionWith", "$setWindowFields", "$collStats",
    "$indexStats", "$currentOp", "$listSessions",
}


def _scan(node: Any) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k in FORBIDDEN_OPERATORS:
                raise ValueError(f"Operator {k} is not allowed.")
            _scan(v)
    elif isinstance(node, list):
        for v in node:
            _scan(v)


_LOGICAL = {"$and", "$or", "$nor"}
_PASSTHROUGH = {"$match", "$sort", "$limit", "$skip"}


def _lint_match(node: Any) -> None:
    """Before any reshaping stage, document fields live under 'row.'; a bare 'year' matches nothing."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in _LOGICAL:
                for sub in v if isinstance(v, list) else []:
                    _lint_match(sub)
            elif not k.startswith("$") and not k.startswith("row.") and k != "row":
                raise ValueError(
                    f"Field '{k}' not found: table fields live under 'row.', so use 'row.{k}' in $match/$sort "
                    f"(e.g. {{\"row.{k}\": ...}}). Bare names only work after a $group/$project."
                )


def validate_pipeline(pipeline: Any) -> List[dict]:
    """Return a safe pipeline (stages checked, result capped) or raise ValueError."""
    if not isinstance(pipeline, list) or not pipeline:
        raise ValueError("pipeline must be a non-empty list of stages.")
    if len(pipeline) > MAX_STAGES:
        raise ValueError(f"pipeline has more than {MAX_STAGES} stages.")
    for stage in pipeline:
        if not isinstance(stage, dict) or len(stage) != 1:
            raise ValueError("each stage must be an object with exactly one $stage key.")
        name = next(iter(stage))
        if name not in ALLOWED_STAGES:
            raise ValueError(f"Stage {name} is not allowed. Allowed: {sorted(ALLOWED_STAGES)}")
    _scan(pipeline)
    for stage in pipeline:
        name, body = next(iter(stage.items()))
        if name not in _PASSTHROUGH:
            break  # fields may have been reshaped from here on
        if name == "$match":
            _lint_match(body)
        elif name == "$sort" and isinstance(body, dict):
            _lint_match({k: 1 for k in body})
    return [*pipeline, {"$limit": MAX_ROWS}]
