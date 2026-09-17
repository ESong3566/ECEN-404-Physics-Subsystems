"""Tests of input-only bounded grids, including long acquisition records."""
import unittest
import numpy as np
from radiation_pinn.sampling import select_time_indices


class SamplingTests(unittest.TestCase):
    def test_small_grid_is_unchanged_including_negative_times(self):
        times = np.array([-3.0, -1.0, 0.0, 1.0, 7.0])
        np.testing.assert_array_equal(select_time_indices(times, 1.0, 10), np.arange(5))

    def test_huge_grid_has_strict_budget_and_full_support(self):
        times = np.linspace(-1e-4, 9e-4, 2_500_000)
        indices = select_time_indices(times, 40e-9, 4096)
        self.assertLessEqual(len(indices), 4096)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], len(times) - 1)
        self.assertTrue(np.all(np.diff(indices) > 0))
        selected = times[indices]
        self.assertTrue(np.any(selected < 0))
        self.assertTrue(np.any((selected >= 0) & (selected <= 40e-9)))
        self.assertTrue(np.any((selected > 40e-9) & (selected < 200e-9)))
        self.assertTrue(np.any(selected > 1e-5))
        np.testing.assert_array_equal(indices, select_time_indices(times.copy(), 40e-9, 4096))

    def test_small_budgets_always_keep_endpoints(self):
        time = np.linspace(-10, 100, 1001)
        for budget in range(2, 31):
            chosen = select_time_indices(time, 0.1, budget)
            self.assertLessEqual(len(chosen), budget)
            self.assertEqual(chosen[0], 0)
            self.assertEqual(chosen[-1], len(time) - 1)

    def test_event_outside_record_is_not_fabricated(self):
        for time in (np.linspace(-100, -20, 1000), np.linspace(20, 100, 1000)):
            chosen = select_time_indices(time, 0.01, 32)
            self.assertLessEqual(len(chosen), 32)
            self.assertGreaterEqual(chosen.min(), 0)
            self.assertLess(chosen.max(), len(time))
            self.assertEqual(time[chosen[0]], time[0])
            self.assertEqual(time[chosen[-1]], time[-1])

    def test_irregular_grid_maps_only_to_original_points(self):
        time = np.unique(np.concatenate((np.linspace(-2, 0, 100), np.geomspace(1e-9, 1e3, 900))))
        selected = select_time_indices(time, 1e-4, 128)
        self.assertTrue(np.issubdtype(selected.dtype, np.integer))
        self.assertLessEqual(len(selected), 128)
        self.assertEqual(len(np.unique(selected)), len(selected))

    def test_invalid_inputs_fail_clearly(self):
        for times in ([0], [0, 0], [1, 0], [0, np.nan], [[0, 1]]):
            with self.assertRaisesRegex(ValueError, "time_s"):
                select_time_indices(times, 1)
        for budget in (0, 1, 2.5, True):
            with self.assertRaisesRegex(ValueError, "max_points"):
                select_time_indices([0, 1, 2], 1, budget)
        for exposure in (0, -1, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "exposure_s"):
                select_time_indices([0, 1, 2], exposure)


if __name__ == "__main__":
    unittest.main()
