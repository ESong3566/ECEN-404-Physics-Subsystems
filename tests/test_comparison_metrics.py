"""Post-freeze metric parity and honest support/null reporting."""
import json
import unittest

import numpy as np

from GUI.comparison_metrics import (FIRST_EVENT_POLICY_ID, GROUP_METRICS, aggregate,
                                    first_event_window, metric_bundle, score_window)
from GUI.presentation_metrics import onset_delay
from GUI.viewer_metrics import waveform_metrics as gui_metrics
from radiation_pinn.circuit_evaluation import voltage_metrics
from radiation_pinn.evaluation_metrics import first_pulse_voltage_metrics
from radiation_pinn.metrics import pulse_metrics
from radiation_pinn.pulse_scoring import select_first_pulse


class ComparisonMetricsTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(-500, 2501, dtype=float) * 1e-9
        self.y = self.signal(self.t)
        self.p = self.signal(self.t, delay=40e-9, amplitude=1.2)
        self.exposure = 40e-9
        self.window = select_first_pulse(self.t, self.y, self.exposure)
        self.assertTrue(self.window["valid"])

    @staticmethod
    def signal(t, delay=0., amplitude=1.):
        return -5.25 - amplitude * 3 * np.maximum(1 - np.abs(t - (200e-9 + delay)) / 100e-9, 0)

    def bundle(self, pt=None, p=None, y=None, **kwargs):
        return metric_bundle(self.t, self.y if y is None else y,
                             self.t if pt is None else pt, self.p if p is None else p,
                             exposure_s=self.exposure, **kwargs)

    def assertScore(self, actual, expected):
        if expected is None:
            self.assertIsNone(actual)
        else:
            self.assertAlmostEqual(actual, expected, delta=max(1e-18, abs(expected) * 1e-12))

    def test_full_pulse_and_descriptor_canonical_parity(self):
        result = self.bundle(trigger_verified=True)
        full = gui_metrics(self.t, self.y, self.p, trigger_verified=True)
        pulse = first_pulse_voltage_metrics(self.t, self.y, self.t, self.p,
                                           self.exposure, window=self.window, trigger_verified=True)
        for group, canonical in (("full_record", full), ("complete_first_pulse", pulse)):
            for key in ("nrmse_pct", "r2", "peak_error_pct", "rms_error_pct"):
                self.assertScore(result[group][key], canonical[key])
            self.assertEqual(result[group]["samples"], canonical["samples"])
            self.assertScore(result[group]["historical_phase_lag_ns"], canonical["phase_lag_ns"])
        full_extra = voltage_metrics(self.t, self.y, self.p, peak_timing_valid=True)
        for source, target in (("rmse_V", "rmse_v"), ("mae_V", "mae_v"),
                               ("peak_magnitude_error_V", "peak_magnitude_error_v"),
                               ("signed_area_error_V_s", "signed_area_error_v_s"),
                               ("area_error_V_s", "area_error_v_s")):
            self.assertScore(result["full_record"][target], full_extra[source])
        selected = (self.t >= self.window["onset_s"]) & (self.t <= self.window["end_s"])
        extra_pulse = voltage_metrics(self.t[selected], self.y[selected], self.p[selected], peak_timing_valid=True)
        self.assertScore(result["complete_first_pulse"]["rmse_v"], extra_pulse["rmse_V"])
        self.assertScore(result["complete_first_pulse"]["signed_area_error_v_s"], extra_pulse["signed_area_error_V_s"])
        descriptors = pulse_metrics(self.t, self.y, self.p, peak_timing_valid=True)
        for key in GROUP_METRICS["descriptors"]:
            self.assertScore(result["descriptors"][key], descriptors[key])
        self.assertEqual(result["descriptors"]["pulse_polarity_match"], descriptors["pulse_polarity_match"])
        self.assertEqual(result["descriptors"]["requested_window_s"], [-.2e-6, 2e-6])
        self.assertEqual(result["pulse_window"], self.window)
        json.dumps(result, allow_nan=False)

    def test_onset_uses_original_different_native_grids_once(self):
        pt = self.t[::100]
        p = self.signal(pt, delay=40e-9, amplitude=1.2)
        result = self.bundle(pt, p)
        original = onset_delay(self.t, self.y, pt, p)
        self.assertIsNone(original["phase_lag_ns"])
        self.assertIn("insufficient_onset_resolution", original["phase_status"])
        self.assertEqual(result["onset"]["phase_status"], original["phase_status"])
        for group in ("full_record", "supported_record", "complete_first_pulse"):
            self.assertIsNone(result[group]["phase_lag_ns"])
        # Interpolation gives paired-grid historical onset a different result;
        # it must not replace the shared original-grid onset policy.
        paired = gui_metrics(self.t, self.y, np.interp(self.t, pt, p))
        self.assertIsNotNone(paired["phase_lag_ns"])
        self.assertScore(result["full_record"]["historical_phase_lag_ns"], paired["phase_lag_ns"])

    def test_partial_support_is_not_full_record_or_fixed_window(self):
        selected = self.t <= 1e-6
        result = self.bundle(self.t[selected], self.p[selected])
        self.assertEqual(result["coverage"]["status"], "partial")
        self.assertEqual(result["full_record"]["status"], "incomplete_prediction_support")
        self.assertTrue(all(result["full_record"][key] is None for key in GROUP_METRICS["full_record"]))
        supported = gui_metrics(self.t[selected], self.y[selected], self.p[selected])
        self.assertScore(result["supported_record"]["nrmse_pct"], supported["nrmse_pct"])
        self.assertEqual(result["supported_record"]["samples"], int(selected.sum()))
        self.assertIsNotNone(result["complete_first_pulse"]["nrmse_pct"])
        self.assertEqual(result["descriptors"]["support_status"], "incomplete_descriptor_prediction_support")
        self.assertIsNone(result["descriptors"]["derivative_nrmse"])

    def test_incomplete_pulse_remains_unavailable_and_explicit_exception_separate(self):
        window = {"valid": False, "reason": "record_ends_before_completed_recovery", "onset_s": 100e-9}
        result = self.bundle(pulse_window=window)
        self.assertEqual(result["complete_first_pulse"]["status"], window["reason"])
        self.assertTrue(all(result["complete_first_pulse"][key] is None for key in GROUP_METRICS["complete_first_pulse"]))
        self.assertIsNotNone(result["full_record"]["nrmse_pct"])
        exception = score_window(self.t, self.y, self.t, self.p, [100e-9, 1e-6])
        canonical = gui_metrics(self.t, self.y, self.p, window_s=[100e-9, 1e-6])
        self.assertScore(exception["nrmse_pct"], canonical["nrmse_pct"])
        self.assertIsNotNone(exception["mae_v"])
        self.assertIn("not a completed-first-pulse", exception["scope"])
        self.assertEqual(window, {"valid": False, "reason": "record_ends_before_completed_recovery", "onset_s": 100e-9})
        outside = score_window(self.t, self.y, self.t[:1000], self.p[:1000], [100e-9, 1e-6])
        self.assertEqual(outside["status"], "window_outside_prediction_domain")
        self.assertIsNone(outside["nrmse_pct"])

    def test_flat_denominators_do_not_turn_into_perfect_scores(self):
        zero = np.zeros_like(self.t)
        result = self.bundle(p=zero, y=zero)
        full = result["full_record"]
        expected = {"nrmse_pct": "flat_measured_reference", "r2": "constant_measured_reference",
                    "peak_error_pct": "zero_measured_peak", "rms_error_pct": "zero_measured_rms"}
        for key, reason in expected.items():
            self.assertIsNone(full[key])
            self.assertEqual(full["metric_status"][key], reason)
        self.assertEqual(full["rmse_v"], 0.)
        self.assertEqual(full["mae_v"], 0.)
        self.assertIsNone(result["descriptors"]["derivative_nrmse"])
        self.assertEqual(result["descriptors"]["metric_status"]["derivative_nrmse"], "flat_measured_reference")

    def test_unverified_trigger_retains_signed_descriptors_only(self):
        unverified, verified = self.bundle(), self.bundle(trigger_verified=True)
        for group in ("full_record", "complete_first_pulse", "supported_record"):
            self.assertIsNone(unverified[group]["peak_time_error_s"])
            self.assertEqual(unverified[group]["metric_status"]["peak_time_error_s"], "unverified_trigger")
            self.assertEqual(unverified[group]["phase_status"], "descriptive_unverified_trigger")
            self.assertScore(unverified[group]["phase_lag_ns"], 40.)
            self.assertIsNotNone(verified[group]["peak_time_error_s"])
        self.assertIsNone(unverified["descriptors"]["half_height_midpoint_error_s"])
        self.assertScore(unverified["descriptors"]["half_height_midpoint_offset_s"], 40e-9)
        self.assertScore(verified["descriptors"]["half_height_midpoint_error_s"], 40e-9)

    def test_nonfinite_inputs_and_overflow_are_json_safe_with_reasons(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            p = self.p.copy()
            p[100] = value
            result = self.bundle(p=p)
            self.assertEqual(result["full_record"]["status"], "nonfinite_samples")
            self.assertIsNone(result["full_record"]["nrmse_pct"])
            json.dumps(result, allow_nan=False)
        result = self.bundle(p=np.full_like(self.t, 1e308), pulse_window={"valid": False, "reason": "fixture"})
        self.assertIsNone(result["full_record"]["nrmse_pct"])
        self.assertEqual(result["full_record"]["metric_status"]["nrmse_pct"], "nonfinite_result")
        json.dumps(result, allow_nan=False)

    def test_only_endpoint_roundoff_is_accepted_without_mutating_arrays(self):
        pt = self.t.copy()
        pt[0] = np.nextafter(pt[0], pt[-1])
        pt[-1] = np.nextafter(pt[-1], pt[0])
        saved = pt.copy()
        result = self.bundle(pt)
        self.assertTrue(result["coverage"]["full_record"])
        np.testing.assert_array_equal(pt, saved)
        shortened = self.bundle(self.t[1:], self.p[1:])
        self.assertFalse(shortened["coverage"]["full_record"])
        self.assertIsNone(shortened["full_record"]["nrmse_pct"])

    def test_aggregate_has_each_metrics_own_count_and_null_reasons(self):
        good = self.bundle()
        zero = np.zeros_like(self.t)
        flat = self.bundle(p=zero, y=zero)
        partial = self.bundle(self.t[:1500], self.p[:1500])
        result = aggregate([good, flat, partial, None], expected=5)
        full = result["full_record"]["nrmse_pct"]
        self.assertEqual(full["count"], 1)
        self.assertEqual(full["expected"], 5)
        self.assertEqual(full["mean"], good["full_record"]["nrmse_pct"])
        self.assertEqual(full["null_reasons"], {"flat_measured_reference": 1, "incomplete_prediction_support": 1, "prediction_unavailable": 2})
        self.assertEqual(result["supported_record"]["nrmse_pct"]["count"], 2)
        self.assertEqual(result["full_record"]["mae_v"]["count"], 2)
        self.assertEqual(result["descriptors"]["half_height_midpoint_error_s"]["count"], 0)
        json.dumps(result, allow_nan=False)
        extreme = aggregate([{"full_record": {"mae_v": 1e308}}, {"full_record": {"mae_v": 1e308}}])
        self.assertEqual(extreme["full_record"]["mae_v"]["mean"], 1e308)
        self.assertEqual(extreme["full_record"]["mae_v"]["median"], 1e308)
        json.dumps(extreme, allow_nan=False)

    def test_malformed_time_order_and_shapes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self.bundle(self.t[::-1], self.p[::-1])
        with self.assertRaisesRegex(ValueError, "paired one-dimensional"):
            self.bundle(p=self.p[:-1])
        with self.assertRaisesRegex(ValueError, "valid flag"):
            self.bundle(pulse_window={"reason": "missing flag"})
        with self.assertRaisesRegex(ValueError, "Expected count"):
            aggregate([self.bundle()], expected=0)

    def test_first_event_completed_record_is_an_exact_copy(self):
        result = self.bundle()
        event = result["first_event"]
        self.assertEqual(event["window_source"], "complete_first_pulse")
        self.assertEqual(event["policy_id"], FIRST_EVENT_POLICY_ID)
        for key, value in result["complete_first_pulse"].items():
            self.assertEqual(event[key], value, key)
        event["metric_status"]["nrmse_pct"] = "changed"
        self.assertEqual(result["complete_first_pulse"]["metric_status"]["nrmse_pct"], "ok")

    def test_step_fallback_is_200_ns_from_reference_onset(self):
        onset = -40e-9
        window = {"valid": False, "reason": "no_completed_recovery_before_duration_cap", "onset_s": onset}
        step = -5.25 - 3 * np.clip((self.t - onset) / 40e-9, 0, 1)
        result = self.bundle(y=step, p=step + .2, pulse_window=window)
        event = result["first_event"]
        self.assertEqual(event["window_s"], [onset, onset + 200e-9])
        self.assertAlmostEqual(event["window_s"][1], 160e-9)
        self.assertEqual(event["window_source"], "declared_step_fallback")
        self.assertIsNone(result["complete_first_pulse"]["nrmse_pct"])
        self.assertIsNotNone(event["nrmse_pct"])
        expected = score_window(self.t, step, self.t, step + .2, event["window_s"])
        for key, value in expected.items():
            self.assertEqual(event[key], value, key)
        self.assertEqual(window["onset_s"], onset)

    def test_prediction_changes_cannot_change_first_event_window(self):
        window = {"valid": False, "reason": "record_ends_before_completed_recovery", "onset_s": 100e-9}
        a = self.bundle(pulse_window=window)["first_event"]
        b = self.bundle(p=self.p * 10, pulse_window=window)["first_event"]
        self.assertEqual(a["window_s"], b["window_s"])
        self.assertNotEqual(a["nrmse_pct"], b["nrmse_pct"])

    def test_short_support_never_shortens_or_extrapolates_step_window(self):
        window = {"valid": False, "reason": "record_ends_before_completed_recovery", "onset_s": 100e-9}
        short = self.t < 250e-9
        event = self.bundle(self.t[short], self.p[short], pulse_window=window)["first_event"]
        self.assertEqual(event["window_s"], [100e-9, 100e-9 + 200e-9])
        self.assertEqual(event["status"], "window_outside_prediction_domain")
        self.assertIsNone(event["nrmse_pct"])
        self.assertEqual(event["window_source"], "unavailable")
        self.assertEqual(event["requested_window_source"], "declared_step_fallback")
        late = dict(window, onset_s=2400e-9)
        event = self.bundle(pulse_window=late)["first_event"]
        self.assertEqual(event["status"], "window_outside_measurement_domain")
        self.assertIsNone(event["nrmse_pct"])

    def test_other_detector_failures_never_receive_a_fallback(self):
        for reason in ("no_onset", "insufficient_baseline", "insufficient_resolution", "nonfinite_samples"):
            window = {"valid": False, "reason": reason, "onset_s": 100e-9}
            event = self.bundle(pulse_window=window)["first_event"]
            self.assertEqual(event["status"], reason)
            self.assertEqual(event["window_source"], "unavailable")
            self.assertIsNone(event["window_s"])
            self.assertIsNone(event["nrmse_pct"])
        for onset in (None, float("nan"), float("inf"), True):
            window = {"valid": False, "reason": "record_ends_before_completed_recovery", "onset_s": onset}
            selected = first_event_window(window)
            self.assertEqual(selected["status"], "missing_reference_onset")
            self.assertEqual(selected["window_source"], "unavailable")

    def test_flat_step_reference_stays_unavailable_for_nrmse(self):
        window = {"valid": False, "reason": "record_ends_before_completed_recovery", "onset_s": 100e-9}
        flat = np.zeros_like(self.t)
        result = self.bundle(y=flat, p=flat, pulse_window=window)
        event = result["first_event"]
        self.assertIsNone(event["nrmse_pct"])
        self.assertEqual(event["metric_status"]["nrmse_pct"], "flat_measured_reference")
        self.assertEqual(event["window_source"], "unavailable")
        self.assertEqual(event["rmse_v"], 0.)

    def test_first_event_counts_keep_complete_step_and_unavailable_separate(self):
        window = {"valid": False, "reason": "record_ends_before_completed_recovery", "onset_s": 100e-9}
        complete = self.bundle()
        step = self.bundle(pulse_window=window)
        short = self.t < 250e-9
        unsupported = self.bundle(self.t[short], self.p[short], pulse_window=window)
        result = aggregate([complete, step, unsupported, None], expected=5)
        self.assertEqual(result["first_event"]["window_counts"], {
            "complete_first_pulse": 1, "declared_step_fallback": 1, "unavailable": 3, "expected": 5})
        event = result["first_event"]["nrmse_pct"]
        self.assertEqual(event["count"], 2)
        self.assertScore(event["mean"], (complete["first_event"]["nrmse_pct"] + step["first_event"]["nrmse_pct"]) / 2)
        self.assertEqual(result["complete_first_pulse"]["nrmse_pct"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
