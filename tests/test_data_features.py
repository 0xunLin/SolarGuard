"""Unit tests for data acquisition, PV I-V features, zero-irradiance guard, and labeling."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from pv_fault.data.dataset import FEATURE_NAMES, generate_5class_pv_dataset, verify_labeling_rules
from pv_fault.data.iv_physics import ModuleSpec, solve_iv_features
from pv_fault.data.pvwatts import (
    MissingNRELAPIKeyError,
    fetch_pvwatts_v8,
    generate_tmy_hourly_series,
)


class TestPVDataAndFeatures(unittest.TestCase):
    def test_nine_features_and_zero_irradiance_safety(self) -> None:
        g_eff = np.array([1000.0, 500.0, 0.0])
        g_meas = np.array([1000.0, 500.0, 0.0])
        t_cell = np.array([25.0, 35.0, 15.0])
        feats = solve_iv_features(g_eff=g_eff, g_meas=g_meas, t_cell=t_cell)

        self.assertEqual(tuple(feats.keys()), FEATURE_NAMES)
        for arr in feats.values():
            self.assertEqual(arr.shape, (3,))
            self.assertTrue(np.all(np.isfinite(arr)))

        # Physical identities: Pmp == Vmp * Imp, Gamma == Pmp / Irradiance (0 when G==0)
        np.testing.assert_allclose(feats["Pmp"], feats["Vmp"] * feats["Imp"], rtol=1e-6)
        self.assertAlmostEqual(feats["Gamma"][0], feats["Pmp"][0] / 1000.0, places=6)
        self.assertEqual(feats["Gamma"][2], 0.0)
        self.assertEqual(feats["FF"][2], 0.0)
        self.assertEqual(feats["Pmp"][2], 0.0)

        # STC fill factor in realistic c-Si range
        self.assertGreater(feats["FF"][0], 0.65)
        self.assertLess(feats["FF"][0], 0.85)

    def test_5class_generation_and_labeling_rules(self) -> None:
        weather = generate_tmy_hourly_series(seed=42)
        X, y, df = generate_5class_pv_dataset(weather, samples_per_class=200, seed=42)

        self.assertEqual(X.shape, (1000, 9))
        self.assertEqual(y.shape, (1000,))
        self.assertEqual(len(np.unique(y)), 5)
        self.assertTrue(np.all(np.isfinite(X)))

        audit = verify_labeling_rules(df, spec=ModuleSpec())
        for rule_name, pct in audit["rule_compliance_pct"].items():
            self.assertGreaterEqual(pct, 95.0, msg=f"Rule {rule_name} compliance too low: {pct}")

    def test_missing_nrel_api_key_raises_clear_error(self) -> None:
        with self.assertRaises(MissingNRELAPIKeyError):
            fetch_pvwatts_v8(api_key="")

    def test_pvwatts_api_fetch_and_cache_mocked(self) -> None:
        fake_payload = {
            "errors": [],
            "outputs": {
                "poa": [0.0, 500.0, 1000.0],
                "tamb": [15.0, 22.0, 25.0],
                "tcell": [15.0, 35.0, 48.0],
                "dc": [0.0, 420.0, 820.0],
                "ac": [0.0, 400.0, 790.0],
            },
        }
        mock_resp = MagicMock()
        mock_resp.json.return_value = fake_payload
        mock_resp.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "cache.json"
            with patch("pv_fault.data.pvwatts.requests.get", return_value=mock_resp) as mock_get:
                out = fetch_pvwatts_v8(api_key="DUMMY_KEY", cache_path=cache_file)
                mock_get.assert_called_once()
                self.assertTrue(cache_file.exists())
                self.assertEqual(len(out["outputs"]["poa"]), 3)


if __name__ == "__main__":
    unittest.main()
