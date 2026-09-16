"""Biased/unbiased error partition tests."""

from __future__ import annotations

import unittest

from asr.eval.paper_metrics import evaluate_paper_records, partitioned_error_counts


class PaperMetricTests(unittest.TestCase):
    def test_bwer_and_uwer_are_reported_separately(self) -> None:
        records = [
            {
                "reference": "hello rareword now",
                "hypothesis": "hello wrong now",
                "hotwords": ["rareword"],
                "boundary_group": "cross-50",
            }
        ]
        metrics = evaluate_paper_records(records)
        self.assertEqual(metrics["bwer"], 1.0)
        self.assertEqual(metrics["uwer"], 0.0)

    def test_shared_character_outside_occurrence_is_unbiased(self):
        counts = partitioned_error_counts("北京北风", "北京南风", ["北京"], character=True)
        self.assertEqual(counts, dict(biased_ref=2, biased_errors=0, unbiased_ref=2, unbiased_errors=1))

    def test_repeated_overlapping_phrases_and_insertions(self):
        counts = partitioned_error_counts("北京北京北风", "北X京北京南风", ["北京", "北京", "京北京"], True)
        self.assertEqual(counts["biased_ref"], 4)
        self.assertEqual(counts["biased_errors"], 1)
        self.assertEqual(counts["unbiased_errors"], 1)
        absent = partitioned_error_counts("北风", "北京", ["北京"], True)
        self.assertEqual(absent["biased_ref"], 0)
        self.assertEqual(absent["biased_errors"], 0)
        self.assertEqual(absent["unbiased_errors"], 1)

    def test_streaming_aggregation_is_reachable(self):
        result = evaluate_paper_records([{"reference": "abc", "hypothesis": "abc",
                                         "prompt_token_counts": [10, 20], "hotwords": []}])
        self.assertEqual(result["prompt_tokens_max"], 20)


if __name__ == "__main__":
    unittest.main()
