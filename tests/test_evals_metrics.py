"""Unit tests for the eval helpers and the golden dataset (no API keys or database needed)."""
import json
import unittest
from pathlib import Path

from evals.metrics import mrr, ndcg, number_matches, numbers, precision_at_k, rank_all_found, recall_at_k

GOLD = Path(__file__).resolve().parent.parent / "evals" / "gold.jsonl"


class TestMetrics(unittest.TestCase):
    def test_precision_recall(self):
        ranked, relevant = ["d1", "d2", "d3", "d4", "d5"], {"d2", "d4", "d5", "d9"}
        self.assertAlmostEqual(precision_at_k(ranked, relevant, 5), 0.6)
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 5), 0.75)

    def test_mrr_and_ndcg(self):
        runs = [(["a", "b"], {"a"}), (["x", "y", "a"], {"a"}), (["x", "a"], {"a"})]
        self.assertAlmostEqual(mrr(runs, 3), (1 + 1 / 3 + 1 / 2) / 3)
        self.assertAlmostEqual(round(ndcg([3, 2, 0, 1], 4), 3), 0.985)

    def test_rank_all_found(self):
        passages = [{"text": "Approved by the Board of Directors."}, {"text": "x"}, {"text": "Took effect on 1 April 2024."}]
        self.assertEqual(rank_all_found(passages, ["board of directors", "1 April 2024"], 5), 3)
        self.assertIsNone(rank_all_found(passages, ["30 days"], 5))

    def test_numbers(self):
        self.assertEqual(numbers("$1,234.50 and 12.5%"), [1234.5, 12.5])
        self.assertTrue(number_matches("Total sales were $2.4 million.", 2400000))
        self.assertTrue(number_matches("They were $148,250.", 148250))
        self.assertFalse(number_matches("About 48,000.", 48250))


class TestGoldDataset(unittest.TestCase):
    def test_rows_are_complete(self):
        rows = [json.loads(line) for line in open(GOLD, encoding="utf-8")]
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual({r["case"] for r in rows}, set(range(1, 22)))  # all 21 test cases covered
        for r in rows:
            self.assertIn(r["answer_type"], {"text", "table", "mixed", "none"})
            if r["answer_type"] == "table" and r["category"] != "table_rank":
                self.assertIsNotNone(r["expected_value"], r["id"])


if __name__ == "__main__":
    unittest.main()
