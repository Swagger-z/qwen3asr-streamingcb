"""Contracts for offline I2/I3 candidate construction."""

from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from asr.contextual.catalog import HotwordCatalog
from asr.contextual.types import HotwordEntry
from scripts.evaluate_transformers_token_bias import load_final_snapshots, select_candidates


class TransformersTokenBiasEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = HotwordCatalog([
            HotwordEntry(id="gold", text="张三"),
            HotwordEntry(id="n1", text="北京"),
            HotwordEntry(id="n2", text="上海"),
        ])

    def test_retrieved_preserves_rank_and_limit(self) -> None:
        row = {"candidates": [
            {"id": "n2", "text": "上海", "raw_score": 0.8},
            {"id": "gold", "text": "张三", "raw_score": 0.7},
        ]}
        values = select_candidates(row, self.catalog, "retrieved", 1)
        self.assertEqual([item["id"] for item in values], ["n2"])
        self.assertEqual(values[0]["rank"], 1)

    def test_retrieved_fails_closed_when_topk_is_incomplete(self) -> None:
        row = {"candidates": [{"id": "n2", "text": "上海", "raw_score": 0.8}]}
        with self.assertRaises(ValueError):
            select_candidates(row, self.catalog, "retrieved", 2)

    def test_oracle_inserts_gold_then_deterministic_negatives(self) -> None:
        row = {
            "utt_id": "u1", "target_hotword_ids": ["gold"],
            "candidates": [{"id": "n1", "text": "北京", "raw_score": 0.9}],
        }
        first = select_candidates(row, self.catalog, "oracle", 3)
        second = select_candidates(row, self.catalog, "oracle", 3)
        self.assertEqual(first, second)
        self.assertEqual(first[0]["id"], "gold")
        self.assertEqual(first[0]["calibrated_confidence"], 1.0)
        self.assertEqual(len({item["id"] for item in first}), 3)

    def test_duplicate_retrieval_ids_do_not_shrink_oracle_k(self) -> None:
        row = {
            "utt_id": "u1", "target_hotword_ids": ["gold"],
            "candidates": [
                {"id": "n1", "text": "北京", "raw_score": 0.9},
                {"id": "n1", "text": "北京", "raw_score": 0.8},
            ],
        }
        values = select_candidates(row, self.catalog, "oracle", 3)
        self.assertEqual(len(values), 3)
        self.assertEqual(len({item["id"] for item in values}), 3)

    def test_k0_is_empty(self) -> None:
        self.assertEqual(select_candidates({}, self.catalog, "oracle", 0), [])

    def test_latest_retrieval_snapshot_is_selected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            rows = [
                {"utt_id": "u", "audio_cutoff_ms": 2000, "snapshot_version": 1,
                 "candidates": [{"id": "n1"}]},
                {"utt_id": "u", "audio_cutoff_ms": 4000, "snapshot_version": 2,
                 "candidates": [{"id": "n2"}]},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            snapshots = load_final_snapshots(path)
            self.assertEqual(snapshots["u"]["audio_cutoff_ms"], 4000)


if __name__ == "__main__":
    unittest.main()
