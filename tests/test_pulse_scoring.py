"""Completed-pulse scoring preserves raw voltages and ignores later artifacts."""
import json
import unittest

import numpy as np

from radiation_pinn.pulse_scoring import select_first_pulse, score_first_pulse


class PulseScoringTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(-200, 1001, .5) * 1e-9
        self.exposure = 40e-9

    def waveform(self, baseline=-5.25, end_level=0.):
        # The 180 ns flat bottom exceeds the old three-exposure plateau test.
        phase = self.time * 1e9
        excursion = np.interp(phase, [-200, -20, 0, 180, 230, 1001],
                              [0, 0, -4, -4, end_level, end_level])
        return baseline + excursion

    def test_full_flat_bottom_and_first_recovery_are_retained(self):
        measured = self.waveform()
        window = select_first_pulse(self.time, measured, self.exposure)
        self.assertTrue(window["valid"], window)
        self.assertAlmostEqual(window["onset_s"], -20e-9, delta=1e-9)
        self.assertAlmostEqual(window["end_s"], 230e-9, delta=2e-9)
        self.assertEqual(window["reason"], "first_return_to_baseline")
        self.assertLess(window["peak_s"], 180e-9)

    def test_scores_original_absolute_voltages_without_tail_dilution(self):
        measured = self.waveform()
        predicted = measured + .4  # DC errors are intentionally retained.
        original = [array.copy() for array in (self.time, measured, predicted)]
        score = score_first_pulse(self.time, measured, predicted, self.exposure)
        self.assertAlmostEqual(score["rmse_v"], .4)
        self.assertAlmostEqual(score["normalizer_v"], 4.)
        self.assertAlmostEqual(score["nrmse_pct"], 10.)
        self.assertLess(score["n_samples"], len(measured) / 2)
        for array, before in zip((self.time, measured, predicted), original):
            np.testing.assert_array_equal(array, before)
        json.dumps(score, allow_nan=False)

    def test_prediction_cannot_choose_window_and_later_errors_are_excluded(self):
        measured = self.waveform()
        window = select_first_pulse(self.time, measured, self.exposure)
        before = json.dumps(window, sort_keys=True)
        predicted = measured.copy()
        predicted[(self.time < -50e-9) | (self.time > 300e-9)] = 1e9
        score = score_first_pulse(self.time, measured, predicted, self.exposure, window)
        self.assertEqual(score["nrmse_pct"], 0.)
        self.assertEqual(json.dumps(window, sort_keys=True), before)
        self.assertEqual(score["window"], window)

    def test_recovered_plateau_is_excluded_but_initial_plateau_is_kept(self):
        measured = self.waveform(end_level=-1.)
        window = select_first_pulse(self.time, measured, self.exposure)
        self.assertTrue(window["valid"], window)
        self.assertEqual(window["reason"], "settled_plateau_after_recovery")
        self.assertGreater(window["end_s"], 225e-9)
        self.assertLess(window["end_s"], 240e-9)

    def test_first_recovery_valley_excludes_larger_reflection(self):
        phase = self.time * 1e9
        measured = np.interp(phase, [-200, -20, 0, 60, 120, 150, 200, 300, 1001],
                             [0, 0, -4, -4, -1, -1, -20, 0, 0])
        window = select_first_pulse(self.time, measured, self.exposure)
        self.assertTrue(window["valid"], window)
        self.assertEqual(window["reason"], "first_recovery_then_rebound")
        self.assertGreater(window["end_s"], 115e-9)
        self.assertLess(window["end_s"], 155e-9)

    def test_step_without_recovery_is_unavailable(self):
        measured = np.where(self.time >= 0, -4., 0.)
        score = score_first_pulse(self.time, measured, measured, self.exposure)
        self.assertFalse(score["valid"])
        self.assertIsNone(score["nrmse_pct"])
        self.assertIsNone(score["window"]["end_s"])
        self.assertEqual(score["reason"], "no_completed_recovery_before_duration_cap")

    def test_truncated_recovery_is_unavailable(self):
        keep = self.time <= 210e-9
        score = score_first_pulse(self.time[keep], self.waveform()[keep],
                                  self.waveform()[keep], self.exposure)
        self.assertFalse(score["valid"])
        self.assertIsNone(score["rmse_v"])
        self.assertEqual(score["reason"], "record_ends_before_completed_recovery")

    def test_noisy_flat_bottom_does_not_end_the_pulse(self):
        rng = np.random.default_rng(5)
        measured = self.waveform() + rng.normal(0, .003, len(self.time))
        window = select_first_pulse(self.time, measured, self.exposure)
        self.assertTrue(window["valid"], window)
        self.assertGreater(window["end_s"], 225e-9)

    def test_initial_shoulder_is_kept_with_the_main_pulse(self):
        phase = self.time * 1e9
        measured = np.interp(phase, [-200, -40, -30, -20, -10, 20, 40, 140, 1001],
                             [0, 0, -1.6, -1.5, -.4, -5, -5, 0, 0])
        window = select_first_pulse(self.time, measured, self.exposure)
        self.assertTrue(window["valid"], window)
        self.assertGreater(window["end_s"], 135e-9)
        self.assertLess(window["onset_s"], -30e-9)

    def test_no_pulse_no_baseline_and_coarse_samples_are_unavailable(self):
        window = select_first_pulse(self.time, np.zeros_like(self.time), self.exposure)
        self.assertEqual(window["reason"], "no_sustained_excursion")
        keep = self.time >= 0
        window = select_first_pulse(self.time[keep], self.waveform()[keep], self.exposure)
        self.assertEqual(window["reason"], "insufficient_pretrigger_baseline")
        coarse = np.arange(-200, 1001, 30) * 1e-9
        window = select_first_pulse(coarse, np.interp(coarse, self.time, self.waveform()), self.exposure)
        self.assertEqual(window["reason"], "insufficient_first_pulse_time_resolution")

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            select_first_pulse(self.time[::-1], self.waveform(), self.exposure)
        with self.assertRaises(ValueError):
            score_first_pulse(self.time, self.waveform(), [1.], self.exposure)
        with self.assertRaises(ValueError):
            select_first_pulse(self.time, self.waveform(), 0.)


if __name__ == "__main__":
    unittest.main()
