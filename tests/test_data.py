"""Synthetic tests only: no experimental diode response is opened."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from radiation_pinn.data import Shot, clean_aligned, load_response, load_shots, load_time_grid


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv = self.root / "synthetic.csv"
        self.shot = Shot("synthetic", "SMAJ400A", self.csv, "time", "voltage", 1e10, 40e-9, 0, 81.3)

    def write(self, time, voltage):
        pd.DataFrame({"time": time, "voltage": voltage}).to_csv(self.csv, index=False)

    def test_negative_time_is_retained_and_trigger_is_reversible(self):
        self.write([-5e-7, -1e-7, 2e-7], [1, 2, 3])
        shot = replace(self.shot, trigger_s=-1e-7)
        t, v = load_response(shot)
        np.testing.assert_allclose(t, [-4e-7, 0, 3e-7], atol=1e-20)
        np.testing.assert_allclose(t + shot.trigger_s, [-5e-7, -1e-7, 2e-7])
        np.testing.assert_array_equal(v, [1, 2, 3])

    def test_joint_mask_sort_and_mean_duplicate_times(self):
        t, a, b = clean_aligned(
            [2, -1, 0, 0, np.nan, 1],
            [20, -10, 2, 4, 999, np.nan],
            [200, -100, 20, 40, 999, 100])
        np.testing.assert_array_equal(t, [-1, 0, 2])
        np.testing.assert_array_equal(a, [-10, 3, 20])
        np.testing.assert_array_equal(b, [-100, 30, 200])

    def test_time_grid_ignores_response_values_and_response_nan_mask(self):
        self.write([2, -1, 0, 0, 1], [20, -10, 2, 4, 1])
        expected = load_time_grid(self.shot)
        self.write([2, -1, 0, 0, 1], [np.nan, 1e100, -1e100, np.nan, np.nan])
        np.testing.assert_array_equal(load_time_grid(self.shot), expected)
        np.testing.assert_array_equal(expected, [-1, 0, 1, 2])
        t, _ = load_response(self.shot)
        np.testing.assert_array_equal(t, [-1, 0])

    def test_time_loader_requests_no_response_column(self):
        self.write([0, 1], [1, 2])
        original = pd.read_csv
        with patch("radiation_pinn.data.pd.read_csv", wraps=original) as read:
            load_time_grid(self.shot)
        self.assertEqual(read.call_args.kwargs["usecols"], ["time"])

    def test_raw_response_is_not_polarity_corrected_or_bias_subtracted(self):
        self.write([-1, 0, 1], [-5, -6, -7])
        _, raw = load_response(replace(self.shot, polarity=-1, bias_v=-5.25))
        np.testing.assert_array_equal(raw, [-5, -6, -7])

    def test_invalid_or_degenerate_arrays_fail_with_context(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            clean_aligned([0, 1], [1])
        for time, voltage in (([0, 0], [1, 2]), ([np.nan, 1], [1, np.nan])):
            self.write(time, voltage)
            with self.assertRaises(ValueError) as raised:
                load_response(self.shot)
            message = str(raised.exception)
            for required in ("synthetic.csv", "voltage", "input_lengths", "finite_counts", "joint_finite_count"):
                self.assertIn(required, message)

    def test_manifest_discovery_resolves_paths_and_rejects_duplicates(self):
        self.write([0, 1], [1, 2])
        item = self.shot.to_dict()
        item["csv_path"] = "synthetic.csv"
        config = self.root / "shots.json"
        config.write_text(json.dumps({"shots": [item]}))
        shots = load_shots(config)
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0].csv_path, self.csv)
        self.assertEqual(load_shots(config, diode="different"), [])
        config.write_text(json.dumps({"shots": [item, item]}))
        with self.assertRaisesRegex(ValueError, "Duplicate shot ID"):
            load_shots(config)

    def test_conditions_are_validated(self):
        for changes in ({"load_ohm": 0}, {"dose_rate_rad_s": -1}, {"trigger_s": np.nan}, {"polarity": 0}):
            with self.assertRaises(ValueError):
                replace(self.shot, **changes)
        self.assertEqual(replace(self.shot, dose_rate_rad_s=0).dose_rate_rad_s, 0)


if __name__ == "__main__":
    unittest.main()
