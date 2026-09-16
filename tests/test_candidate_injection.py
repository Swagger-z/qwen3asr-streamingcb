"""Candidate calibration, time lifecycle, ordering, and isolation tests."""

from __future__ import annotations

import dataclasses
import unittest

from asr.contextual.catalog import HotwordCatalog
from asr.contextual.glclap import RetrievalBatch, RetrievalHit
from asr.contextual.injection import GLCLAPCandidateProvider, PlattCalibrator
from asr.contextual.types import HotwordEntry


def _batch(seconds: float, hits: list[tuple[str, float]], chunk_id: int = 0) -> RetrievalBatch:
    return RetrievalBatch(seconds, 10, tuple(
        RetrievalHit(item_id, score, rank, rank * 3, item_id.upper())
        for rank, (item_id, score) in enumerate(hits, 1)
    ), chunk_id=chunk_id)


class CandidateInjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = HotwordCatalog([
            HotwordEntry("a", "alpha", language="en"),
            HotwordEntry("b", "beta", language="en"),
            HotwordEntry("c", "gamma", language="en"),
        ], version="catalog-hash")

    def test_platt_calibration_hysteresis_and_audio_time_ttl(self) -> None:
        provider = GLCLAPCandidateProvider(
            self.catalog, PlattCalibrator(10.0, -5.0), refresh_ms=2000,
            enter_threshold=0.55, exit_threshold=0.35,
        )
        first = provider.observe(_batch(2.0, [("a", 0.6), ("b", 0.4)]))
        self.assertEqual([item.id for item in first.candidates], ["a", "b"])
        self.assertEqual(first.bias_mask, (True, False))
        sticky = provider.observe(_batch(4.0, [("a", 0.48)]))
        self.assertTrue(sticky.bias_mask[0])
        self.assertIn("b", [item.id for item in sticky.candidates])
        expired = provider.observe(_batch(6.0, []))
        self.assertNotIn("b", [item.id for item in expired.candidates])
        self.assertIn("a", [item.id for item in expired.candidates])
        empty = provider.observe(_batch(8.0, []))
        self.assertEqual(empty.candidates, ())

    def test_duplicate_ids_bound_immutability_and_session_isolation(self) -> None:
        first_provider = GLCLAPCandidateProvider(self.catalog, PlattCalibrator(0, 2))
        second_provider = GLCLAPCandidateProvider(self.catalog, PlattCalibrator(0, 2))
        snapshot = first_provider.observe(_batch(2.0, [("a", 1.0), ("a", 0.9), ("b", 0.8)]))
        self.assertEqual([item.id for item in snapshot.candidates], ["a", "b"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snapshot.audio_cutoff_ms = 3  # type: ignore[misc]
        with self.assertRaises(TypeError):
            snapshot.metadata["x"] = 1  # type: ignore[index]
        self.assertEqual(second_provider.observe(_batch(2.0, [])).candidates, ())

    def test_language_specific_calibrator_and_stable_sort(self) -> None:
        provider = GLCLAPCandidateProvider(
            self.catalog, {"en": PlattCalibrator(0, 0.2), "": PlattCalibrator(0, -2)}
        )
        snapshot = provider.observe(_batch(2.0, [("b", 1.0), ("a", 1.0)]))
        self.assertEqual([item.id for item in snapshot.candidates], ["b", "a"])
        self.assertAlmostEqual(snapshot.candidates[0].calibrated_confidence, 0.549834, places=5)


if __name__ == "__main__":
    unittest.main()
