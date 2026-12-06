"""Unit tests for Table 1/2 RPN definitions and RWA exact math."""

from __future__ import annotations

import unittest

import numpy as np

from pv_fault.metrics.rpn import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    RPN_TABLE,
    RWA_DENOMINATOR,
    RWA_WEIGHTS,
    SAFETY_CATEGORIES,
    compute_class_accuracies,
    compute_rwa,
    compute_rwa_from_predictions,
)


class TestRPNAndRWA(unittest.TestCase):
    def test_table1_and_table2_constants(self) -> None:
        self.assertEqual(set(SAFETY_CATEGORIES.keys()), {"A", "B (f,e,m)", "C (f,e,m)"})
        self.assertEqual(RWA_WEIGHTS["STC"], 1)
        self.assertEqual(RWA_WEIGHTS["Soiled"], 144)
        self.assertEqual(RWA_WEIGHTS["Shaded"], 30)
        self.assertEqual(RWA_WEIGHTS["Degraded"], 160)
        self.assertEqual(RWA_WEIGHTS["Short Circuit"], 240)
        self.assertEqual(RWA_DENOMINATOR, 575)

        for entry in RPN_TABLE.values():
            self.assertEqual(entry.severity * entry.occurrence * entry.detection, entry.rpn)

    def test_rwa_formula_exact(self) -> None:
        all_100 = {name: 100.0 for name in CLASS_NAMES}
        self.assertAlmostEqual(compute_rwa(all_100), 100.0, places=8)

        all_0 = {name: 0.0 for name in CLASS_NAMES}
        self.assertAlmostEqual(compute_rwa(all_0), 0.0, places=8)

        # Non-uniform per-class accuracies verifying exact weighting (1, 144, 30, 160, 240) / 575
        sample_acc = {
            "STC": 80.0,
            "Soiled": 90.0,
            "Shaded": 85.0,
            "Degraded": 100.0,
            "Short Circuit": 95.0,
        }
        expected = (1 * 80.0 + 144 * 90.0 + 30 * 85.0 + 160 * 100.0 + 240 * 95.0) / 575.0
        self.assertAlmostEqual(compute_rwa(sample_acc), expected, places=8)

    def test_rwa_from_predictions(self) -> None:
        y_true = np.array([CLASS_TO_IDX[c] for c in CLASS_NAMES] * 2)
        y_pred = y_true.copy()
        # Flip one STC prediction -> STC accuracy drops from 100% to 50%
        y_pred[0] = CLASS_TO_IDX["Shaded"]

        rwa, per_class = compute_rwa_from_predictions(y_true, y_pred)
        self.assertAlmostEqual(per_class["STC"], 50.0, places=6)
        self.assertAlmostEqual(per_class["Short Circuit"], 100.0, places=6)
        expected_rwa = (1 * 50.0 + (575 - 1) * 100.0) / 575.0
        self.assertAlmostEqual(rwa, expected_rwa, places=6)


if __name__ == "__main__":
    unittest.main()
