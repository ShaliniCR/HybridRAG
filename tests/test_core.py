import pytest

from src.backend.ingest import split_text
from src.backend.query_guard import MAX_ROWS, validate_pipeline
from src.backend.retrieval import rrf_fuse
from src.backend.tables import build_tables, parse_number, table_markdown_chunks


def test_split_text_overlap_and_bounds():
    chunks = split_text("a" * 2500, 1000, 150)
    assert all(len(c) <= 1000 for c in chunks)
    assert len(chunks) == 3
    assert split_text("   ", 1000, 150) == []


def test_rrf_prefers_items_in_both_lists():
    assert rrf_fuse([["a", "b", "c"], ["c", "d"]])[0] == "c"


@pytest.mark.parametrize(
    "raw,expected",
    [("$1,234.50", 1234.5), ("(56)", -56), ("12%", 12), ("1,000", 1000), ("abc", None), ("", None), ("2024-01", None)],
)
def test_parse_number(raw, expected):
    assert parse_number(raw) == expected


def test_build_tables_types_columns_and_snake_cases_headers():
    t = build_tables([(1, [["Region", "Total Sales ($)"], ["West", "$1,200"], ["East", "(300)"]])])[0]
    assert [c["name"] for c in t["columns"]] == ["region", "total_sales"]
    assert [c["type"] for c in t["columns"]] == ["string", "number"]
    assert t["rows"] == [{"region": "West", "total_sales": 1200}, {"region": "East", "total_sales": -300}]


def test_build_tables_merges_continuation_across_pages():
    page1 = (1, [["Name", "Qty"], ["a", "1"], ["b", "2"]])
    page2_repeated_header = (2, [["Name", "Qty"], ["c", "3"]])
    page3_no_header = (3, [["d", "4"]])
    tables = build_tables([page1, page2_repeated_header, page3_no_header])
    assert len(tables) == 1
    assert [r["name"] for r in tables[0]["rows"]] == ["a", "b", "c", "d"]
    assert tables[0]["pages"] == [1, 2, 3]


def test_build_tables_keeps_separate_tables_apart_and_handles_missing_header():
    tables = build_tables([(1, [["x", "y"], ["1", "2"]]), (3, [["10", "20"], ["30", "40"]])])
    assert len(tables) == 2
    assert [c["name"] for c in tables[1]["columns"]] == ["col_1", "col_2"]
    assert len(tables[1]["rows"]) == 2


def test_duplicate_headers_get_unique_names():
    t = build_tables([(1, [["A", "A", ""], ["1", "2", "3"]])])[0]
    assert [c["name"] for c in t["columns"]] == ["a", "a_2", "col_3"]


def test_table_markdown_chunks_repeat_header():
    t = build_tables([(1, [["k", "v"]] + [[f"row{i}", str(i)] for i in range(50)])])[0]
    chunks = table_markdown_chunks(t, 200)
    assert len(chunks) > 1
    assert all(c.startswith("| k | v |") for c in chunks)


def test_guard_accepts_group_pipeline_and_caps_limit():
    safe = validate_pipeline([{"$group": {"_id": "$row.region", "t": {"$sum": "$row.sales"}}}, {"$sort": {"t": -1}}])
    assert safe[-1] == {"$limit": MAX_ROWS}


@pytest.mark.parametrize(
    "bad",
    [
        [{"$out": "x"}],
        [{"$lookup": {"from": "documents"}}],
        [{"$match": {"$where": "sleep(1000)"}}],
        [{"$addFields": {"x": {"$function": {"body": "x", "args": [], "lang": "js"}}}}],
        [{"$merge": {"into": "x"}}],
        [{"$match": {}, "$limit": 1}],
        [],
        "not a list",
    ],
)
def test_guard_rejects_dangerous_pipelines(bad):
    with pytest.raises(ValueError):
        validate_pipeline(bad)


def test_join_wrapped_distinguishes_mid_word_breaks_from_real_spaces():
    from src.backend.tables import join_wrapped

    assert join_wrapped("Czechoslov\nakia") == "Czechoslovakia"
    assert join_wrapped("West\nGermany") == "West Germany"
    assert join_wrapped("Northern\nIreland") == "Northern Ireland"
    assert join_wrapped("Round of\nsixteen") == "Round of sixteen"
    assert join_wrapped("") == ""


@pytest.mark.parametrize(
    "bad",
    [
        [{"$match": {"year": 1950}}],
        [{"$match": {"$or": [{"home_team": "Brazil"}, {"row.year": 1950}]}}],
        [{"$sort": {"year": 1}}],
    ],
)
def test_guard_requires_row_prefix_before_reshaping(bad):
    with pytest.raises(ValueError, match="row\\."):
        validate_pipeline(bad)


def test_guard_allows_bare_names_after_group_and_prefixed_before():
    validate_pipeline([{"$match": {"row.year": 1950}}, {"$group": {"_id": "$row.winner", "n": {"$sum": 1}}}, {"$match": {"n": {"$gt": 2}}}, {"$sort": {"n": -1}}])
