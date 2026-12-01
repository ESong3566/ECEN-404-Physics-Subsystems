"""Checks for synthetic labeling, grouped design and the reused forward physics."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from validation.physics.synthetic_data import (
    BIASES, LOADS, ROOT, GeneratorConfig, condition_bounds, gaussian_profile,
    make_design, integration_grid, simulate_family, refinement_check, run,
)


class SyntheticDesignTests(unittest.TestCase):
    @staticmethod
    def conditions():
        return [SimpleNamespace(diode='SMAJ400A', bias_v=bias, load_ohm=load,
                                dose_rate_rad_s=dose, exposure_s=width)
                for bias in BIASES for load in LOADS
                for dose, width in ((1e10, 38e-9), (5e11, 45e-9))]

    def test_reproducible_balanced_grouped_design_and_bounds(self):
        config = GeneratorConfig()
        bounds = condition_bounds(self.conditions())
        families = make_design(config, bounds)
        self.assertEqual(families, make_design(config, bounds))
        self.assertNotEqual(families, make_design(replace(config, seed=4), bounds))
        self.assertEqual(len(families), 100)
        self.assertEqual(len({f['family_id'] for f in families}), 100)
        for bias in BIASES:
            selected = [f for f in families if f['bias_v'] == bias]
            self.assertEqual(len(selected), 50)
            self.assertEqual([sum(f['split'] == s for f in selected)
                              for s in ('train', 'validation', 'test')], [40, 5, 5])
        for family in families:
            self.assertTrue(1e10 <= family['dose_rate_rad_s'] <= 5e11)
            self.assertTrue(38e-9 <= family['exposure_s'] <= 45e-9)
        # One family has one split before two load cases are ever constructed.
        expanded = [(f['family_id'], load, f['split']) for f in families for load in LOADS]
        for family in families:
            self.assertEqual({r[2] for r in expanded if r[0] == family['family_id']}, {family['split']})

    def test_intersection_not_union_and_missing_stratum_rejected(self):
        shots = self.conditions()
        for shot in shots:
            if shot.load_ohm == 1e6 and shot.dose_rate_rad_s == 1e10:
                shot.dose_rate_rad_s = 2e10
        bounds = condition_bounds(shots)
        self.assertEqual(bounds['0.0']['dose_rate_rad_s'], [2e10, 5e11])
        with self.assertRaises(ValueError):
            condition_bounds([s for s in shots if s.load_ohm == 81.3])

    def test_gaussian_fwhm_time_reference_and_truncated_support(self):
        width = 40e-9
        (time, fraction), origin = gaussian_profile(width)
        self.assertEqual(time[0], 0.)
        self.assertEqual(fraction[0], 0.)
        self.assertEqual(fraction[-1], 0.)
        self.assertAlmostEqual(float(time[np.argmax(fraction)] + origin), 0., delta=1e-20)
        np.testing.assert_allclose(np.interp(np.array([-.5, .5])*width-origin, time, fraction), .5,
                                   rtol=1e-13, atol=1e-13)
        self.assertAlmostEqual(float(np.trapezoid(fraction, time)),
                               width*np.sqrt(np.pi/(4*np.log(2))), delta=width*1e-7)

    def test_config_and_destination_protection(self):
        for options in ({'count': 3}, {'count': 100.}, {'points': True}, {'area_cm2': 0},
                        {'seed': -1}, {'step_ns': 2}, {'end_us': 0}, {'cells': 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                GeneratorConfig(**options)
        for name in ('../data', '/tmp/a', 'nested/path', ''):
            with self.assertRaises(ValueError):
                run(name)
        parent = ROOT/'results/_checks/synthetic_data_tests'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            existing = Path(temporary)/'results/existing'
            existing.mkdir(parents=True)
            (existing/'sentinel').write_text('preserve')
            with self.assertRaises(FileExistsError):
                run('existing', root=temporary)
            self.assertEqual((existing/'sentinel').read_text(), 'preserve')

    def test_internal_grid_preserves_output_and_resolution(self):
        config = GeneratorConfig()
        output = np.linspace(-.2e-6, 12e-6, config.points)
        grid = integration_grid(config, output)
        self.assertTrue(np.all(np.diff(grid) > 0))
        np.testing.assert_array_equal(grid[np.searchsorted(grid, output)], output)
        self.assertLessEqual(float(np.max(np.diff(grid[grid <= 1e-6]))), .5e-9*(1+1e-10))
        self.assertLessEqual(float(np.max(np.diff(grid))), 5e-9*(1+1e-10))


class SyntheticForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = GeneratorConfig(count=4, points=501, end_us=1., cells=40, step_ns=.5)
        cls.family = {'family_id': 'family0001', 'split': 'train', 'bias_v': 0.,
                      'dose_rate_rad_s': 1.3e10, 'exposure_s': 40e-9}

    def test_no_measured_response_access_and_paired_current_identity(self):
        with (patch('pandas.read_csv', side_effect=AssertionError('No measured CSV access')),
              patch('radiation_pinn.data.load_response', side_effect=AssertionError('No measured target'))):
            result = simulate_family(self.family, self.config)
        low, high = (result['samples'][load] for load in LOADS)
        self.assertEqual(low.shape, (501, 4))
        np.testing.assert_array_equal(low[:, [0, 2, 3]], high[:, [0, 2, 3]])
        self.assertGreater(float(np.max(abs(low[:, 1]-high[:, 1]))), 1e-3)
        self.assertTrue(np.isfinite(low).all())
        self.assertTrue(np.isfinite(high).all())
        self.assertLess(float(low[:, 1].min()), -.1)
        self.assertLess(result['carrier']['carrier_balance_relative_error'], 1e-4)
        for audit in result['circuits'].values():
            self.assertFalse(audit['xyce_used'])
            self.assertEqual(audit['fitted_parameters'], 0)
            self.assertLess(audit['max_kcl_residual_a'], 1e-8)

    def test_no_radiation_limit_and_reverse_bias_reference(self):
        family = {**self.family, 'dose_rate_rad_s': 0., 'bias_v': -5.25}
        # No generation has no relative carrier-balance denominator; the
        # existing circuit's DC limit is checked directly without inventing one.
        from validation.physics.barephysics.setup_model import calculate
        t = np.linspace(-.2e-6, 1e-6, 501)
        for load in LOADS:
            voltage, audit = calculate(t, np.zeros_like(t), load_ohm=load, bias_v=family['bias_v'])
            np.testing.assert_allclose(voltage, voltage[0], rtol=0, atol=1e-8)
            self.assertLess(abs(float(voltage[0])), .005)
        result = simulate_family({**self.family, 'bias_v': -5.25}, self.config)
        self.assertGreater(float(result['samples'][81.3][:, 1].max()), .1)

    def test_fixed_numerical_refinement(self):
        family2 = {**self.family, 'family_id': 'family0002', 'bias_v': -5.25}
        result = refinement_check([self.family, family2], self.config)
        self.assertEqual(len(result['rows']), 4)
        self.assertTrue(result['passed'], result)


if __name__ == '__main__':
    unittest.main()
