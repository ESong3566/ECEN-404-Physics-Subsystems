"""Meaningful first-pulse target tests; no experimental files are modified."""
import json
import unittest

import numpy as np

from radiation_pinn.first_pulse import FirstPulsePolicy, extract_first_pulse


class FirstPulseTests(unittest.TestCase):
    def setUp(self):
        self.time = np.linspace(-200e-9, 900e-9, 2201)
        self.exposure = 40e-9

    def apply(self, voltage, time=None):
        return extract_first_pulse(self.time if time is None else time,
                                   voltage, self.exposure)

    def test_keeps_first_pulse_not_later_larger_pulse(self):
        first = (self.time >= -10e-9) & (self.time < 70e-9)
        later = (self.time >= 200e-9) & (self.time < 300e-9)
        voltage = np.where(first, 1., np.where(later, 100., 0.))
        original = voltage.copy()
        result, audit = self.apply(voltage)
        np.testing.assert_array_equal(voltage, original)
        self.assertTrue(audit["detected"])
        self.assertLess(audit["onset_s"], 0.)
        self.assertAlmostEqual(audit["end_s"], 70e-9, delta=1e-9)
        np.testing.assert_array_equal(result[first], voltage[first])
        self.assertTrue(np.all(result[later] == 0))
        self.assertEqual(audit["reason"], "first_return_to_baseline")
        json.dumps(audit, allow_nan=False)

    def test_short_opposite_precursor_does_not_replace_main_pulse(self):
        precursor = (self.time >= -40e-9) & (self.time < -33e-9)
        main = (self.time >= -20e-9) & (self.time < 80e-9)
        voltage = np.where(precursor, -.4, np.where(main, 2., 0.))
        result, audit = self.apply(voltage)
        self.assertEqual(audit["source_polarity"], 1.)
        self.assertAlmostEqual(audit["onset_s"], -20e-9, delta=1e-9)
        self.assertTrue(np.all(result[precursor] == 0))
        np.testing.assert_array_equal(result[main], voltage[main])
    def test_negative_pulse_and_nonzero_absolute_baseline(self):
        first = (self.time >= 0) & (self.time < 90e-9)
        voltage = np.where(first, -8.25, -5.25)
        result, audit = self.apply(voltage)
        self.assertEqual(audit["baseline_v"], -5.25)
        self.assertEqual(audit["source_polarity"], -1.)
        np.testing.assert_array_equal(result[first], voltage[first])
        self.assertTrue(np.all(result[self.time > 100e-9] == -5.25))

    def test_opposite_sign_ring_is_excluded_at_first_crossing(self):
        voltage = np.zeros_like(self.time)
        main = (self.time >= 0) & (self.time < 100e-9)
        ring = (self.time >= 100e-9) & (self.time < 200e-9)
        voltage[main] = np.sin(np.pi * self.time[main] / 100e-9)
        voltage[ring] = -2 * np.sin(np.pi * (self.time[ring] - 100e-9) / 100e-9)
        result, audit = self.apply(voltage)
        self.assertAlmostEqual(audit["end_s"], 100e-9, delta=1e-9)
        self.assertTrue(np.all(result[ring] == 0))

    def test_settled_offset_removed_instead_of_kept_forever(self):
        voltage = np.zeros_like(self.time)
        main = (self.time >= 0) & (self.time < 100e-9)
        voltage[main] = 2 + np.sin(np.pi * self.time[main] / 100e-9)
        voltage[self.time >= 100e-9] = 1.5
        result, audit = self.apply(voltage)
        self.assertEqual(audit["reason"], "settled_offset_plateau")
        self.assertAlmostEqual(audit["end_s"], 100e-9, delta=2e-9)
        self.assertTrue(np.all(result[self.time > 230e-9] == 0))
        self.assertGreater(result[np.argmin(abs(self.time - 50e-9))], 2)

    def test_rebound_removes_larger_second_pulse_without_baseline_return(self):
        voltage = np.interp(self.time,
            [-200e-9, 0., 20e-9, 80e-9, 150e-9, 220e-9, 300e-9, 900e-9],
            [0., 0., 3., 3., .6, .6, 30., 30.])
        result, audit = self.apply(voltage)
        self.assertEqual(audit["reason"], "first_recovery_then_rebound")
        self.assertGreater(audit["end_s"], 140e-9)
        self.assertLess(audit["end_s"], 230e-9)
        self.assertAlmostEqual(result[np.argmin(abs(self.time - 50e-9))], 3.)
        self.assertTrue(np.all(result[self.time >= 230e-9] == 0))
        self.assertLess(audit["first_peak_excursion_v"], 4.)

    def test_noisy_main_pulse_is_not_cut_at_small_wiggles(self):
        rng = np.random.default_rng(37)
        voltage = np.interp(self.time,
            [-200e-9, 0., 20e-9, 80e-9, 120e-9, 900e-9],
            [0., 0., -2., -2., -1.5, -1.5])
        voltage += rng.normal(0., .015, len(self.time))
        voltage[np.argmin(abs(self.time - 50e-9))] += 1.
        result, audit = self.apply(voltage)
        self.assertEqual(audit["reason"], "settled_offset_plateau")
        self.assertGreater(audit["end_s"], 80e-9)
        self.assertLess(audit["end_s"], 180e-9)
        self.assertLess(result[np.argmin(abs(self.time - 70e-9))], -1.9)
    def test_noise_and_isolated_spike_do_not_choose_wrong_onset(self):
        rng = np.random.default_rng(12)
        voltage = rng.normal(0, .005, len(self.time))
        voltage[np.argmin(abs(self.time + 30e-9))] = 5.
        main = (self.time >= 20e-9) & (self.time < 100e-9)
        voltage[main] += 1.
        result, audit = self.apply(voltage)
        self.assertAlmostEqual(audit["onset_s"], 20e-9, delta=1e-9)
        self.assertLess(audit["end_s"], 105e-9)
        self.assertEqual(result[np.argmin(abs(self.time + 30e-9))], audit["baseline_v"])

    def test_irregular_time_uses_duration_not_sample_count(self):
        rng = np.random.default_rng(23)
        time = np.sort(np.r_[-200e-9, rng.uniform(-190e-9, 900e-9, 3000)])
        voltage = np.where((time >= 10e-9) & (time < 100e-9), 1., 0.)
        result, audit = self.apply(voltage, time)
        self.assertTrue(audit["detected"])
        self.assertAlmostEqual(audit["onset_s"], 10e-9, delta=3e-9)
        self.assertAlmostEqual(audit["end_s"], 100e-9, delta=3e-9)
        self.assertTrue(np.all(result[time > 110e-9] == 0))

    def test_duration_cap_documented_when_never_settles(self):
        voltage = np.where(self.time >= 0, 1 + np.maximum(self.time, 0) / 100e-9, 0.)
        result, audit = self.apply(voltage)
        self.assertEqual(audit["reason"], "maximum_first_pulse_duration")
        self.assertAlmostEqual(audit["end_s"] - audit["onset_s"], 500e-9)
        self.assertTrue(np.all(result[self.time > 510e-9] == 0))

    def test_no_excursion_returns_baseline_without_false_detection(self):
        result, audit = self.apply(np.full_like(self.time, -5.25))
        self.assertFalse(audit["detected"])
        self.assertEqual(audit["reason"], "no_sustained_excursion")
        np.testing.assert_array_equal(result, -5.25)

    def test_no_pretrigger_is_explicit_and_does_not_invent_baseline(self):
        time = np.linspace(0, 1e-6, 100)
        voltage = np.ones_like(time)
        result, audit = self.apply(voltage, time)
        self.assertEqual(audit["reason"], "insufficient_pretrigger_baseline")
        np.testing.assert_array_equal(result, voltage)

    def test_underresolved_waveform_is_not_interpolated_into_fake_pulse(self):
        time = np.r_[np.linspace(-1e-6, -10e-9, 100), 800e-9, 1600e-9]
        voltage = np.r_[np.zeros(100), 1., 2.]
        result, audit = self.apply(voltage, time)
        self.assertFalse(audit["detected"])
        self.assertEqual(audit["reason"], "insufficient_first_pulse_time_resolution")
        np.testing.assert_array_equal(result, voltage)

    def test_invalid_inputs_are_rejected(self):
        for time, voltage in [([0, 0], [1, 2]), ([0, 1], [1, np.nan]),
                              ([0, 1], [1]), ([[0, 1]], [[1, 2]])]:
            with self.assertRaises(ValueError):
                self.apply(voltage, time)
        with self.assertRaises(ValueError):
            extract_first_pulse(self.time, self.time, 0.)
        with self.assertRaises(ValueError):
            FirstPulsePolicy(settling_sigma=10.)


if __name__ == "__main__":
    unittest.main()


