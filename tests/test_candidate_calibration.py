"""Deterministic calibration split and fitting tests."""

from __future__ import annotations

import unittest

from scripts.fit_candidate_calibrator import fit_platt, split_name


class CandidateCalibrationTests(unittest.TestCase):
    def test_split_is_stable(self) -> None:
        self.assertEqual(split_name("BAC009S0002W0122"), split_name("BAC009S0002W0122"))
        self.assertIn(split_name("x"), {"dev_cal", "dev_select"})

    def test_fit_orders_easy_examples(self) -> None:
        slope, intercept = fit_platt([-2, -1, 1, 2], [0, 0, 1, 1])
        self.assertGreater(slope, 0)
        self.assertAlmostEqual(intercept, 0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
