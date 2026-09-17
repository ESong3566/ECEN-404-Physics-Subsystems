"""Independent-grid, no-response, deterministic checkpoint audit tests."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from radiation_pinn.diagnostics import diagnose_checkpoint, SPATIAL_POINTS, PULSE_TIME_POINTS, TAIL_TIME_POINTS
from radiation_pinn.physics import ModelConfig, RadiationPINN


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        config = ModelConfig(hidden=6, depth=1)
        model = RadiationPINN(config).double()
        conditions = [{"shot_id": "train_a", "diode": "SMAJ400A", "dose_rate_rad_s": 1e9,
                       "exposure_s": 1e-7, "bias_v": 0, "load_ohm": 81.3},
                      {"shot_id": "train_b", "diode": "SMAJ400A", "dose_rate_rad_s": 2e9,
                       "exposure_s": 2e-7, "bias_v": -5.25, "load_ohm": 1e6}]
        self.checkpoint = {"model_config": config.to_dict(), "model_state": model.state_dict(),
                           "training_conditions": conditions, "training_shots": ["train_a", "train_b"],
                           "preprocessing": {"feature_center": [9, -7, 0, 2], "feature_scale": [1, 1, 1, 1]},
                           "run_config": {"grad_clip": 10}, "completed_epochs": 3,
                           "history": [{"loss": 5.0, "data_loss": 4.0, "pde_loss": 10.0, "gradient_norm_before_clip": 15},
                                       {"loss": 3.0, "data_loss": 2.0, "pde_loss": 10.0, "gradient_norm_before_clip": 20},
                                       {"loss": 2.0, "data_loss": 1.0, "pde_loss": 10.0, "gradient_norm_before_clip": 2}]}

    def test_no_response_access_and_json_safe_determinism(self):
        rng = torch.get_rng_state().clone()
        weights = {key: value.clone() for key, value in self.checkpoint['model_state'].items()}
        # No heldout inputs or requested grid exist: the diagnostic must depend
        # exclusively on its saved training conditions and model.
        with patch('radiation_pinn.pipeline.load_response', side_effect=AssertionError('response read')):
            with patch('radiation_pinn.pipeline.load_time_grid', side_effect=AssertionError('grid read')):
                first = diagnose_checkpoint(self.checkpoint)
                second = diagnose_checkpoint(self.checkpoint)
        self.assertEqual(first, second)
        self.assertFalse(first['uses_heldout_response'])
        json.dumps(first, allow_nan=False)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, value in self.checkpoint['model_state'].items():
            self.assertTrue(torch.equal(weights[key], value))
        self.assertEqual(first['aggregate_residual']['all']['samples'],
                         2 * SPATIAL_POINTS * (PULSE_TIME_POINTS + TAIL_TIME_POINTS))
        self.assertTrue(first['aggregate_residual']['all']['all_finite'])
        self.assertTrue(first['area']['inside_bounds'])
        self.assertAlmostEqual(first['training_history']['clipping_fraction'], 2/3)
        self.assertAlmostEqual(first['training_history']['recent_data_loss_relative_change'], -.75)

    def test_relative_normalization_against_manufactured_constant_residual(self):
        config = ModelConfig.from_dict(self.checkpoint['model_config'])
        observed = []

        class ManufacturedModel:
            area_cm2 = torch.tensor(config.area_initial_cm2, dtype=torch.float64)

            def residual_terms(self, xi, t, features, dose, width):
                observed.append((xi, t, width))
                physical = 2 * dose * config.generation_per_rad_cm3
                return {'physical': physical, 'temporal': physical, 'diffusion': 0*physical,
                        'drift': 0*physical, 'recombination': 0*physical, 'generation': 0*physical}

        model = ManufacturedModel()
        model.config = config
        with patch('radiation_pinn.pipeline.model_from_checkpoint', return_value=model):
            report = diagnose_checkpoint(self.checkpoint)
        for section in ('all', 'pulse', 'tail'):
            self.assertAlmostEqual(report['aggregate_residual'][section]['rms'], 2)
            self.assertAlmostEqual(report['aggregate_residual'][section]['max_abs'], 2)
        for xi, t, width in observed:
            self.assertTrue(((xi > 0) & (xi < 1)).all())
            self.assertTrue((t > 0).all())
            self.assertFalse((t == width).any())
        self.assertTrue(any('residual RMS exceeds' in message for message in report['warnings']))

    def test_nonfinite_audit_returns_explicit_json_failure(self):
        config = ModelConfig.from_dict(self.checkpoint['model_config'])

        class BrokenModel:
            area_cm2 = torch.tensor(float('nan'))

            def residual_terms(self, xi, t, features, dose, width):
                return {'physical': torch.full_like(t, float('nan'))}

        model = BrokenModel()
        model.config = config
        self.checkpoint['history'][-1]['loss'] = float('nan')
        with patch('radiation_pinn.pipeline.model_from_checkpoint', return_value=model):
            report = diagnose_checkpoint(self.checkpoint)
        json.dumps(report, allow_nan=False)
        self.assertIsNone(report['aggregate_residual']['all']['rms'])
        self.assertFalse(report['aggregate_residual']['all']['all_finite'])
        self.assertFalse(report['area']['inside_bounds'])
        self.assertIsNone(report['training_history']['final']['loss'])
        self.assertGreaterEqual(len(report['warnings']), 3)

    def test_conditions_must_match_training_identity_and_positive_dose(self):
        bad = deepcopy(self.checkpoint)
        bad['training_shots'] = ['train_a', 'heldout']
        with self.assertRaisesRegex(ValueError, 'do not match'):
            diagnose_checkpoint(bad)
        bad = deepcopy(self.checkpoint)
        bad['training_conditions'][0]['dose_rate_rad_s'] = 0
        with self.assertRaisesRegex(ValueError, 'positive finite'):
            diagnose_checkpoint(bad)


if __name__ == '__main__':
    unittest.main()
