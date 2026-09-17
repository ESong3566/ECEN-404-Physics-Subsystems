"""PWL and optional simulation checks; subprocess execution is mocked."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from radiation_pinn import xyce


class XyceTests(unittest.TestCase):
    def setUp(self):
        scratch = xyce.PROJECT_ROOT / 'artifacts' / 'test_xyce'
        scratch.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='pinn-xyce-', dir=scratch)
        self.root = Path(self.tmp.name)
        self.fold = self.root / 'runs' / 'fold'
        self.fold.mkdir(parents=True)
        (self.root / 'netlists').mkdir()
        (self.root / 'netlists' / '3Diodes.lib').write_bytes((xyce.PROJECT_ROOT / 'netlists' / '3Diodes.lib').read_bytes())

    def tearDown(self):
        self.tmp.cleanup()

    def export(self, t=(-1e-6, 0, 1e-6), i=(0, 1e-3, 0), **kwargs):
        return xyce.export_pwl(t, i, self.fold / 'pulse.txt', repository_root=self.root, **kwargs)

    def circuit(self):
        self.export()
        return xyce.prepare_circuit(self.fold, load_ohm=81.3, repository_root=self.root)

    def test_pwl_roundtrip_negative_time_and_sign(self):
        meta = self.export(current_sign=-1)
        values = np.loadtxt(self.fold / 'pulse.txt')
        np.testing.assert_allclose(values[:, 0] - meta['export_offset_s'], [-1e-6, 0, 1e-6])
        np.testing.assert_allclose(values[:, 1], [0, -1e-3, 0])
        self.assertTrue(np.all(np.diff(values[:, 0]) > 0))
        self.assertEqual(json.loads((self.fold / 'pulse.metadata.json').read_text()), meta)
        self.assertEqual(meta['source_direction'], '0 -> TRIG')

    def test_positive_start_gets_zero_simulation_origin(self):
        meta = self.export(t=(1e-6, 2e-6), i=(1e-3, 0))
        self.assertTrue(meta['prepended_zero_origin'])
        self.assertEqual(np.loadtxt(self.fold / 'pulse.txt')[0].tolist(), [0, 0])

    def test_pwl_rejects_bad_arrays_and_fitted_scales(self):
        for t, i in [([0, 0], [0, 1]), ([1, 0], [0, 1]), ([0, float('nan')], [0, 1]),
                     ([0, 1], [0, float('inf')]), ([0, 1], [0]), ([[0], [1]], [[0], [1]])]:
            with self.subTest(t=t, i=i), self.assertRaises(ValueError):
                self.export(t=t, i=i)
        with self.assertRaises(ValueError):
            self.export(current_sign=0.03)

    def test_export_confines_absolute_relative_protected_and_symlink_paths(self):
        for target in [self.root.parent / 'escaped-pulse.txt', '../escaped.txt', 'data/pulse.txt', 'references/pulse.txt']:
            with self.subTest(target=target), self.assertRaises(ValueError):
                xyce.export_pwl([0, 1], [0, 0], target, repository_root=self.root)
        (self.root / 'escape').symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            xyce.export_pwl([0, 1], [0, 0], self.root / 'escape' / 'pulse.txt', repository_root=self.root)

    def test_netlist_correct_diode_load_and_local_paths(self):
        circuit = self.circuit()
        self.assertIn('XD1 TRIG 0 SMAJ400A', circuit.read_text())
        deps = xyce.validate_netlist(circuit, fold_dir=self.fold, repository_root=self.root)
        self.assertIn(self.fold / '3Diodes.lib', deps)
        self.assertIn(self.fold / 'pulse.txt', deps)

    def test_netlist_rejects_unsafe_include_output_and_directives(self):
        circuit = self.circuit()
        for statement in ['.include "../../outside.lib"', '.include "/etc/passwd"',
                          '.print tran file=../../escape.csv V(TRIG)',
                          '.print tran file="C:\\outside.csv" V(TRIG)',
                          '.exec command', '.options output rawfile=/tmp/escape']:
            with self.subTest(statement=statement):
                circuit.write_text('* test\n' + statement + '\n.end\n')
                with self.assertRaises((ValueError, FileNotFoundError)):
                    xyce.validate_netlist(circuit, fold_dir=self.fold, repository_root=self.root)

    def test_netlist_cannot_overwrite_frozen_input_or_log(self):
        circuit = self.circuit()
        for name in ('pulse.txt', '3Diodes.lib', 'circuit.cir', 'xyce.log', 'pulse.metadata.json'):
            with self.subTest(name=name):
                self.circuit()
                circuit.write_text(circuit.read_text().replace('file=simulation.csv', 'file=' + name))
                with self.assertRaises(ValueError):
                    xyce.validate_netlist(circuit, fold_dir=self.fold, repository_root=self.root)

    def test_no_stale_simulation_claimed_after_zero_exit(self):
        self.circuit()
        (self.fold / 'simulation.csv').write_text('stale output')
        with patch.object(xyce, 'resolve_executable', return_value='/external/Xyce'), patch.object(xyce.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')):
            result = xyce.run_xyce(self.fold, repository_root=self.root)
        self.assertEqual(result['status'], 'completed')
        self.assertIsNone(result['simulation_csv'])
        self.assertFalse(result['simulation_output_updated'])

    def test_recursive_include_rejects_symlink_escape(self):
        circuit = self.circuit()
        (self.fold / 'outside.lib').symlink_to(self.root.parent / 'secret.lib')
        (self.fold / 'nested.lib').write_text('.include "outside.lib"\n')
        circuit.write_text('* test\n.include "nested.lib"\n.end\n')
        with self.assertRaises(ValueError):
            xyce.validate_netlist(circuit, fold_dir=self.fold, repository_root=self.root)

    def test_explicit_then_environment_executable_precedence(self):
        one, two = self.root / 'one', self.root / 'two'
        one.touch(); two.touch()
        with patch.dict('os.environ', {'XYCE_EXE': str(two)}), patch.object(xyce.shutil, 'which', return_value=None):
            self.assertEqual(xyce.resolve_executable(one), str(one))
            self.assertEqual(xyce.resolve_executable(), str(two))
            with self.assertRaises(xyce.XyceUnavailable):
                xyce.resolve_executable(self.root / 'missing')

    def test_skip_does_not_resolve_or_execute(self):
        with patch.object(xyce, 'resolve_executable') as resolve, patch.object(xyce.subprocess, 'run') as run:
            result = xyce.run_xyce(self.fold, skip=True, repository_root=self.root)
        self.assertEqual(result['status'], 'skipped')
        resolve.assert_not_called(); run.assert_not_called()
        self.assertTrue((self.fold / 'xyce.log').exists())

    def test_missing_executable_status_is_actionable(self):
        with patch.object(xyce, 'resolve_executable', side_effect=xyce.XyceUnavailable('Set XYCE_EXE')):
            result = xyce.run_xyce(self.fold, repository_root=self.root)
        self.assertEqual(result['status'], 'unavailable')
        self.assertIn('XYCE_EXE', (self.fold / 'xyce.log').read_text())

    def test_nonzero_exit_keeps_both_streams_and_uses_list_arguments(self):
        self.circuit()
        completed = subprocess.CompletedProcess([], 3, 'stdout detail', 'stderr detail')
        with patch.object(xyce, 'resolve_executable', return_value='/external/Xyce'), patch.object(xyce.subprocess, 'run', return_value=completed) as run:
            result = xyce.run_xyce(self.fold, repository_root=self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['returncode'], 3)
        self.assertEqual(run.call_args.args[0], ['/external/Xyce', 'circuit.cir'])
        self.assertEqual(run.call_args.kwargs['cwd'], str(self.fold))
        log = (self.fold / 'xyce.log').read_text()
        self.assertIn('stdout detail', log); self.assertIn('stderr detail', log)

    def test_timeout_and_oserror_are_logged(self):
        self.circuit()
        for error in [subprocess.TimeoutExpired(['Xyce'], 1, output=b'partial output', stderr=b'partial error'), OSError('failed to launch')]:
            with self.subTest(error=error), patch.object(xyce, 'resolve_executable', return_value='/external/Xyce'), patch.object(xyce.subprocess, 'run', side_effect=error):
                result = xyce.run_xyce(self.fold, timeout_s=1, repository_root=self.root)
                self.assertIn(result['status'], ('timeout', 'failed'))
                self.assertTrue((self.fold / 'xyce.log').exists())
                if isinstance(error, subprocess.TimeoutExpired):
                    self.assertIn('partial output', (self.fold / 'xyce.log').read_text())
                    self.assertIn('partial error', (self.fold / 'xyce.log').read_text())

    def test_custom_netlist_is_staged_with_only_local_dependencies(self):
        self.export()
        template = self.root / 'netlists' / 'local.cir'
        template.write_text('* local\n.lib "3Diodes.lib" normal\nIDR 0 TRIG PWL FILE "pulse.txt"\n.end\n')
        with patch.object(xyce, 'resolve_executable', return_value='/external/Xyce'), patch.object(xyce.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')):
            result = xyce.run_xyce(self.fold, netlist_path=template, repository_root=self.root)
        self.assertEqual(result['status'], 'completed')
        self.assertTrue((self.fold / 'local.cir').exists())
        self.assertTrue((self.fold / '3Diodes.lib').exists())

    def test_load_simulation_inverse_offset_and_common_finite_mask(self):
        self.export()
        path = self.fold / 'simulation.csv'
        path.write_text('TIME,V(TRIG),I(IDR)\n0,0,0\n1e-6,2,1\n1e-6,3,1\n2e-6,4,0\n3e-6,nan,0\nEnd of Xyce(TM) Simulation\n')
        t, v = xyce.load_simulation(path, self.fold / 'pulse.metadata.json', repository_root=self.root)
        np.testing.assert_allclose(t, [-1e-6, 0, 1e-6])
        np.testing.assert_allclose(v, [0, 2, 4])


if __name__ == '__main__':
    unittest.main()
