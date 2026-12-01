import ast
import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch

from radiation_pinn.inference_accounting import ArithmeticCounter, _Instrument, NeuralCounter, instrument_native
from radiation_pinn.voltage_circuit import SMAJ400ACircuit, CircuitConfig
from radiation_pinn.inference_cost import _safe, array_identity, same_array


class AccountingTests(unittest.TestCase):
    def test_shapes_specials_and_integer_exclusion(self):
        counter = ArithmeticCounter()
        np.testing.assert_array_equal(counter.binary('x', 'Mult', np.ones((3, 2)), 2.), np.full((3, 2), 2.))
        self.assertEqual(counter.basic['x:Mult'], 6)
        self.assertEqual(counter.binary('x', 'Add', 2, 3), 5)
        self.assertEqual(counter.basic['x:Add'], 0)
        counter.binary('x', 'Pow', np.ones(4), 2)
        counter.call('x', np.log1p, np.ones(4))
        self.assertEqual(sum(counter.special.values()), 8)
        counter.call('x', np.mean, np.ones(5))
        counter.call('x', np.diff, np.ones(5))
        self.assertEqual(counter.basic['x:mean'], 5)
        self.assertEqual(counter.basic['x:diff'], 4)

    def test_ast_preserves_inplace_array_and_branch_values(self):
        source = 'def f(x):\n x[1:] += 2. * x[:-1]\n return x / 3., -x\n'
        original = {}
        exec(source, original)
        counter = ArithmeticCounter()
        modified = {'_cost_counter': counter}
        tree = ast.fix_missing_locations(_Instrument('x').visit(ast.parse(source)))
        exec(compile(tree, '<test>', 'exec'), modified)
        a, b = np.arange(5.), np.arange(5.)
        expected, actual = original['f'](a), modified['f'](b)
        for left, right in zip(expected, actual):
            self.assertEqual(left.tobytes(), right.tobytes())
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(sum(counter.basic.values()), 18)

    def test_compiler_constant_folding_is_not_runtime_work(self):
        counter = ArithmeticCounter()
        namespace = {'_cost_counter': counter}
        tree = ast.fix_missing_locations(_Instrument('x').visit(ast.parse('answer = (2. * 3.) + 4. / 2.')))
        exec(compile(tree, '<test>', 'exec'), namespace)
        self.assertEqual(namespace['answer'], 8.)
        self.assertEqual(sum(counter.basic.values()), 0)

    def test_torch_registered_and_unsupported_counts(self):
        a, b = torch.ones((3, 4)), torch.ones((4, 2))
        with NeuralCounter() as counter:
            result = torch.tanh(a @ b)
        self.assertEqual(counter.get_total_flops(), 48)
        self.assertEqual(counter.unsupported['aten.tanh'], 1)
        self.assertTrue(torch.isfinite(result).all())

    def test_circuit_instrumentation_replays_and_restores(self):
        from radiation_pinn import voltage_circuit
        before = voltage_circuit._Laws
        time = np.linspace(-10e-9, 100e-9, 30)
        source = np.r_[0., np.full(29, .001)]
        circuit = SMAJ400ACircuit(CircuitConfig(measurement_mode='report-node'))
        expected = circuit.simulate(time, source, load_ohm=81.3).numpy()
        with instrument_native() as (counter, _):
            observed = SMAJ400ACircuit(CircuitConfig(measurement_mode='report-node')).simulate(
                time, source, load_ohm=81.3).numpy()
        self.assertEqual(expected.tobytes(), observed.tobytes())
        self.assertIs(voltage_circuit._Laws, before)
        self.assertGreater(sum(counter.basic.values()), 1000)
        self.assertGreater(sum(counter.special.values()), 100)
        with self.assertRaisesRegex(RuntimeError, 'test'):
            with instrument_native():
                raise RuntimeError('test')
        self.assertIs(voltage_circuit._Laws, before)

    def test_carrier_sparse_solver_replays(self):
        from validation.physics import deterministic_physics as module
        time = np.linspace(-1e-9, 5e-9, 15)
        config = module.SolverConfig(cells=8, rtol=1e-5, pulse='pinn')
        kwargs = dict(dose_rate_rad_s=1e8, exposure_s=2e-9, area_cm2=1e-4, current_sign=1.)
        expected = module.CarrierSolver(solver=config).solve(time, **kwargs)
        with instrument_native(carrier=True) as (counter, solver):
            actual = module.CarrierSolver(solver=config).solve(time, **kwargs)
        for name in ('current_a', 'prompt_a', 'delayed_a'):
            self.assertEqual(expected[name].tobytes(), actual[name].tobytes())
        self.assertEqual(expected['audit'], actual['audit'])
        self.assertGreater(solver.factors, 0)
        self.assertGreater(solver.solves, 0)
        self.assertEqual(sum(s['nlu'] for s in solver.segments), solver.factors)
        self.assertGreater(counter.result()['basic_flops'], 0)

    def test_replay_requires_dtype_shape_and_exact_bytes(self):
        same_array(np.array([1.]), np.array([1.]), 'exact')
        for changed in (np.array([1.], dtype=np.float32), np.array([[1.]]),
                        np.array([np.nextafter(1., 2.)])):
            with self.assertRaisesRegex(ValueError, 'differs'):
                same_array(changed, np.array([1.]), 'changed')
        self.assertNotEqual(array_identity(np.array([0.])), array_identity(np.array([-0.])))

    def test_paths_reject_outside_results_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            study = root/'results'/'study'
            study.mkdir(parents=True)
            self.assertEqual(_safe(study, root), study)
            with self.assertRaises(ValueError):
                _safe(root/'data', root)
            (root/'results'/'alias').symlink_to(study, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'Symlink'):
                _safe(root/'results'/'alias', root)


if __name__ == '__main__':
    unittest.main()
