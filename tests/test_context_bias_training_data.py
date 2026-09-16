"""Boundary-safe cutoff supervision tests."""

from __future__ import annotations

import unittest

from scripts.prepare_context_bias_training import cutoff_grid, visible_target


class ContextBiasTrainingDataTests(unittest.TestCase):
    def test_tail_crossing_cutoff_is_not_supervised(self) -> None:
        words = [
            {"id": "a", "text": "你", "start_ms": 100, "end_ms": 500},
            {"id": "b", "text": "好", "start_ms": 1700, "end_ms": 1950},
            {"id": "c", "text": "呀", "start_ms": 1900, "end_ms": 2200},
        ]
        text, ignored = visible_target(words, 2000, 200)
        self.assertEqual(text, "你")
        self.assertEqual(ignored, ("b", "c"))

    def test_cutoff_grid_is_bounded_and_perturbed(self) -> None:
        self.assertEqual(cutoff_grid(2500), (1800, 2000, 2200, 2500))


if __name__ == "__main__":
    unittest.main()
