"""Synthetic-only tests for the post-freeze circuit evaluation barrier."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from radiation_pinn import circuit_evaluation as ce
from radiation_pinn import xyce
from radiation_pinn.data import Shot
from radiation_pinn.pipeline import known_shot


class CircuitEvaluationTests(unittest.TestCase):
    def setUp(self):
        scratch = xyce.PROJECT_ROOT / 'artifacts' / 'test_xyce'
        scratch.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='circuit-', dir=scratch)
        self.root = Path(self.tmp.name)
        self.fold = self.root / 'runs' / 'shot1'
        self.fold.mkdir(parents=True)
        (self.root / 'netlists').mkdir()
        (self.root / 'netlists' / '3Diodes.lib').write_bytes((xyce.PROJECT_ROOT / 'netlists' / '3Diodes.lib').read_bytes())
        response = self.root / 'shot.csv'
        response.write_text('t,v\n-1e-6,-5\n0,-4\n1e-6,-5\n')
        self.shot = Shot('shot1', 'SMAJ400A', response, 't', 'v', 1e10, 4e-8, -5.25, 81.3,
                         trigger_verified=True)
        np.savez(self.fold / 'prediction.npz', time_s=[-1e-6, 0, 1e-6], current_a=[0, 1e-3, 0])
        self.meta = xyce.export_pwl([-1e-6, 0, 1e-6], [0, 1e-3, 0], self.fold / 'pulse.txt', repository_root=self.root)
        xyce.prepare_circuit(self.fold, load_ohm=81.3, bias_v=-5.25, repository_root=self.root)
        self.freeze()
        def fake_simulation(*args, **kwargs):
            (self.fold / 'simulation.csv').write_text('TIME,V(TRIG),I(IDR)\n0,-5,0\n1e-6,-4,0.001\n2e-6,-5,0\n')
            return subprocess.CompletedProcess(args[0], 0, 'synthetic output', '')
        with patch.object(xyce, 'resolve_executable', return_value='/external/Xyce'), patch.object(xyce.subprocess, 'run', side_effect=fake_simulation):
            xyce.run_xyce(self.fold, repository_root=self.root)

    def freeze(self):
        names = ('prediction.npz', 'pulse.txt', 'pulse.metadata.json', 'circuit.cir', '3Diodes.lib')
        self.frozen = {'heldout_id': self.shot.shot_id, 'prediction_inputs': known_shot(self.shot),
                       'training_shots': ['shot2'], 'pwl_metadata': self.meta,
                       'files': {name: hashlib.sha256((self.fold / name).read_bytes()).hexdigest() for name in names}}
        (self.fold / 'frozen.json').write_text(json.dumps(self.frozen))

    def tearDown(self):
        self.tmp.cleanup()

    def test_correct_physical_time_raw_voltage_metrics_and_plot(self):
        result = ce.evaluate_circuit(self.fold, self.shot, self.root / 'images', repository_root=self.root)
        self.assertEqual(result['xyce']['rmse_V'], 0)
        self.assertEqual(result['xyce']['area_error_V_s'], 0)
        self.assertEqual(result['xyce']['window_start_s'], -1e-6)
        self.assertEqual(result['xyce']['peak_time_error_s'], 0)
        self.assertNotIn('rmse_A', result['xyce'])
        self.assertTrue((self.root / 'images' / 'shot1_xyce.png').is_file())
        self.assertTrue((self.fold / 'xyce_metrics.json').is_file())
        self.assertIn('unverified', result['circuit_reference_caveat'])

    def test_changed_frozen_artifact_blocks_response_access(self):
        (self.fold / 'pulse.txt').write_text('0 999\n1 0\n')
        with patch.object(ce, 'load_response') as read, self.assertRaisesRegex(ValueError, 'Frozen prediction artifact changed'):
            ce.evaluate_circuit(self.fold, self.shot, repository_root=self.root)
        read.assert_not_called()

    def test_changed_simulation_blocks_response_access(self):
        (self.fold / 'simulation.csv').write_text('TIME,V(TRIG)\n0,9\n1,9\n')
        with patch.object(ce, 'load_response') as read, self.assertRaisesRegex(ValueError, 'CSV changed'):
            ce.evaluate_circuit(self.fold, self.shot, repository_root=self.root)
        read.assert_not_called()

    def test_skipped_simulation_blocks_response_access(self):
        xyce.run_xyce(self.fold, skip=True, repository_root=self.root)
        with patch.object(ce, 'load_response') as read, self.assertRaisesRegex(ValueError, 'completed Xyce run'):
            ce.evaluate_circuit(self.fold, self.shot, repository_root=self.root)
        read.assert_not_called()

    def test_changed_known_polarity_blocks_response_access(self):
        from dataclasses import replace
        with patch.object(ce, 'load_response') as read, self.assertRaisesRegex(ValueError, 'conditions/polarity changed'):
            ce.evaluate_circuit(self.fold, replace(self.shot, polarity=-1), repository_root=self.root)
        read.assert_not_called()

    def test_voltage_metrics_zero_range_and_area_units(self):
        metrics = ce.voltage_metrics([0, 1], [0, 0], [1, 1])
        self.assertEqual(metrics['rmse_V'], 1)
        self.assertEqual(metrics['area_error_V_s'], 1)
        self.assertIsNone(metrics['nrmse_range'])
        self.assertIsNone(metrics['peak_time_error_s'])


if __name__ == '__main__':
    unittest.main()
