"""Synthetic pulse tests: widths, delays, missing lobes, and resolved slopes."""
import json
import unittest

import numpy as np

from radiation_pinn.metrics import aggregate_metrics, pulse_metrics, waveform_metrics
from radiation_pinn.circuit_evaluation import voltage_metrics


class PulseMetricsTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(-500, 2001, dtype=float) * 1e-9

    def triangle(self, center_ns=200., width_ns=100.):
        # A triangle's FWHM is half its full base width.
        return np.maximum(1 - np.abs((self.t-center_ns*1e-9)/(width_ns*1e-9)), 0)

    def test_identical_negative_pulse_with_dc_offset(self):
        y = -5.25 - 3*self.triangle()
        m = waveform_metrics(self.t, y, y, peak_timing_valid=True)
        self.assertEqual(m["fwhm_status"], "ok")
        self.assertAlmostEqual(m["measured_fwhm_s"], 100e-9, places=15)
        self.assertEqual(m["fwhm_width_error_s"], 0)
        self.assertEqual(m["half_height_midpoint_error_s"], 0)
        self.assertEqual(m["measured_pulse_polarity"], -1)
        self.assertEqual(m["derivative_nrmse"], 0)
        self.assertEqual(m["derivative_direction_error"], 0)

    def test_delay_is_not_width_error(self):
        m = pulse_metrics(self.t, self.triangle(), self.triangle(center_ns=250),
                          peak_timing_valid=True)
        self.assertAlmostEqual(m["fwhm_width_error_s"], 0, places=15)
        self.assertAlmostEqual(m["half_height_midpoint_offset_s"], 50e-9, places=15)
        self.assertAlmostEqual(m["half_height_midpoint_error_s"], 50e-9, places=15)
        self.assertGreater(m["derivative_nrmse"], .1)

    def test_unverified_trigger_keeps_only_descriptive_signed_offset(self):
        m = pulse_metrics(self.t, self.triangle(center_ns=250), self.triangle())
        self.assertFalse(m["half_height_timing_valid"])
        self.assertIsNone(m["half_height_midpoint_error_s"])
        self.assertAlmostEqual(m["half_height_midpoint_offset_s"], -50e-9, places=15)

    def test_amplitude_and_dc_do_not_change_half_height_width(self):
        m = waveform_metrics(self.t, 4 + self.triangle(), -7 + 3*self.triangle())
        self.assertAlmostEqual(m["fwhm_width_error_s"], 0, places=15)
        self.assertGreater(m["rmse_A"], 9)  # Raw error still retains the DC mismatch.
        self.assertAlmostEqual(m["derivative_nrmse"], 2, places=8)

    def test_width_error_and_normalization(self):
        m = pulse_metrics(self.t, self.triangle(), self.triangle(width_ns=150))
        self.assertAlmostEqual(m["fwhm_width_error_s"], 50e-9, places=15)
        self.assertAlmostEqual(m["fwhm_relative_error"], .5)
        self.assertAlmostEqual(m["half_height_midpoint_offset_s"], 0, places=15)

    def test_ringing_uses_one_contiguous_lobe(self):
        y = -3*self.triangle() - 2*self.triangle(center_ns=600, width_ns=150)
        m = pulse_metrics(self.t, y, y)
        self.assertAlmostEqual(m["measured_fwhm_s"], 100e-9, places=15)

    def test_missing_prediction_is_not_perfect_width_or_phase(self):
        m = pulse_metrics(self.t, self.triangle(), np.zeros_like(self.t))
        self.assertEqual(m["predicted_pulse_status"], "flat_or_missing_pulse")
        self.assertIsNone(m["fwhm_width_error_s"])
        self.assertIsNone(m["half_height_midpoint_offset_s"])
        self.assertAlmostEqual(m["derivative_nrmse"], 1)
        self.assertAlmostEqual(m["derivative_direction_error"], 2/3)

    def test_nonreturning_pulse_is_censored(self):
        p = -np.clip((self.t-100e-9)/100e-9, 0, 1)
        m = pulse_metrics(self.t, -self.triangle(), p)
        self.assertEqual(m["predicted_pulse_status"], "right_half_height_crossing_censored")
        self.assertIsNone(m["predicted_fwhm_s"])
        self.assertIsNone(m["fwhm_width_error_s"])
        self.assertEqual(m["derivative_status"], "ok")

    def test_polarity_reversal_is_visible_even_with_matching_width(self):
        y = self.triangle()
        m = pulse_metrics(self.t, y, -y)
        self.assertFalse(m["pulse_polarity_match"])
        self.assertEqual(m["fwhm_width_error_s"], 0)
        self.assertAlmostEqual(m["derivative_nrmse"], 2)
        self.assertGreater(m["derivative_direction_error"], .5)

    def test_no_baseline_cannot_create_fwhm(self):
        keep = self.t >= 0
        y = self.triangle()[keep]
        m = pulse_metrics(self.t[keep], y, y)
        self.assertEqual(m["measured_pulse_status"], "insufficient_pretrigger_baseline")
        self.assertIsNone(m["fwhm_width_error_s"])
        self.assertEqual(m["derivative_status"], "ok")

    def test_constant_target_derivative_normalization_is_unavailable(self):
        m = pulse_metrics(self.t, np.full_like(self.t, -5.25), self.triangle())
        self.assertEqual(m["derivative_status"], "flat_measured_reference")
        self.assertIsNone(m["derivative_nrmse"])
        self.assertIsNone(m["derivative_direction_error"])

    def test_noise_only_is_not_reported_as_a_pulse(self):
        y = .01 * np.where(np.arange(len(self.t)) % 2, 1., -1.)
        m = pulse_metrics(self.t, y, y)
        self.assertEqual(m["measured_pulse_status"], "no_pulse_above_baseline_noise")
        self.assertIsNone(m["fwhm_width_error_s"])

    def test_fixed_bins_reject_sample_to_sample_noise(self):
        clean = self.triangle()
        noisy = clean + .01 * np.where(np.arange(len(self.t)) % 2, 1., -1.)
        m = pulse_metrics(self.t, noisy, clean)
        # Complete 10 ns averages cancel alternating 1 ns measurement noise;
        # native numerical differentiation would amplify that same noise.
        native_error = np.linalg.norm(np.diff(noisy)-np.diff(clean))/np.linalg.norm(np.diff(clean))
        self.assertGreater(native_error, 1)
        self.assertLess(m["derivative_nrmse"], 1e-8)

    def test_coarse_samples_do_not_invent_resolved_derivatives(self):
        t, y = self.t[::20], self.triangle()[::20]
        m = pulse_metrics(t, y, y)
        self.assertEqual(m["derivative_status"], "native_time_grid_too_coarse_or_gapped")
        self.assertIsNone(m["derivative_nrmse"])

    def test_single_sample_pulse_does_not_invent_fwhm_precision(self):
        t, y = self.t[::100], self.triangle()[::100]
        m = pulse_metrics(t, y, y)
        self.assertEqual(m["measured_pulse_status"], "insufficient_half_height_resolution")
        self.assertIsNone(m["measured_fwhm_s"])
        self.assertIsNone(m["fwhm_width_error_s"])
        self.assertIsNone(m["half_height_midpoint_offset_s"])

    def test_four_native_intervals_can_resolve_half_height_width(self):
        t, y = self.t[::25], self.triangle()[::25]
        m = pulse_metrics(t, y, y)
        self.assertEqual(m["fwhm_status"], "ok")
        self.assertAlmostEqual(m["measured_fwhm_s"], 100e-9, places=15)

    def test_window_is_fixed_and_inputs_are_unchanged(self):
        y, p = self.triangle(), self.triangle(center_ns=300)
        before = [a.copy() for a in (self.t, y, p)]
        m = pulse_metrics(self.t, y, p)
        for actual, original in zip((self.t, y, p), before):
            np.testing.assert_array_equal(actual, original)
        self.assertEqual(m["pulse_window_start_s"], -.2e-6)
        self.assertEqual(m["pulse_window_end_s"], 2e-6)
        json.dumps(m, allow_nan=False)

    def test_voltage_conversion_and_aggregation_include_new_errors(self):
        y, p = self.triangle(), self.triangle(center_ns=250)
        v = voltage_metrics(self.t, y, p, peak_timing_valid=True)
        self.assertIn("rmse_V", v)
        self.assertNotIn("rmse_A", v)
        self.assertAlmostEqual(v["half_height_midpoint_error_s"], 50e-9, places=15)
        m = waveform_metrics(self.t, y, p, peak_timing_valid=True)
        a = aggregate_metrics([{"pinn": m, "baseline": m}])
        self.assertEqual(a["pinn"]["derivative_nrmse"]["count"], 1)

    def test_invalid_grids_or_settings_raise(self):
        y = self.triangle()
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            pulse_metrics(self.t[::-1], y, y)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            pulse_metrics(self.t, y, y, derivative_bin_s=0)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            pulse_metrics(self.t, y, y, window_s=(2, 1))


if __name__ == "__main__":
    unittest.main()
