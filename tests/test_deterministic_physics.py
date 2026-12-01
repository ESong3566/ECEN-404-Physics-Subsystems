"""Numerical physics checks independent of the measured experimental response."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from radiation_pinn.deterministic_physics import CarrierSolver, SolverConfig
from radiation_pinn.physics import ELEMENTARY_CHARGE_C, ModelConfig, RadiationPINN


class DeterministicPhysicsTests(unittest.TestCase):
    def test_numpy_coefficients_match_existing_physics(self):
        config = replace(ModelConfig(), electric_field_V_cm=7.)
        numerical = CarrierSolver(config)
        model = RadiationPINN(config).double()
        density = np.r_[0., np.geomspace(1., 1e21, 80)]
        diffusion, drift, loss = numerical.coefficients(density)
        values = torch.tensor(density, dtype=torch.float64)
        np.testing.assert_allclose(diffusion, model.diffusion(values).detach(), rtol=2e-15)
        np.testing.assert_allclose(drift, model.drift_velocity(values).detach(), rtol=2e-15)
        np.testing.assert_allclose(loss, model.recombination(values)["total"].detach(), rtol=2e-15)

    def test_nonlinear_diffusion_primitive_has_correct_derivative(self):
        solver = CarrierSolver()
        density = np.geomspace(1e7, 1e20, 40)
        step = density*1e-4
        derivative = (solver.diffusion_primitive(density+step)-solver.diffusion_primitive(density-step))/(2*step)
        np.testing.assert_allclose(derivative, solver.coefficients(density)[0], rtol=1e-8)

    def test_original_rounded_generation_matches_pinn(self):
        config = ModelConfig()
        time = np.linspace(-1e-9, 42e-9, 200)
        solver = CarrierSolver(config, SolverConfig(pulse="pinn"))
        model = RadiationPINN(config).double()
        actual = model.generation(torch.tensor(time), torch.full((len(time),), 1e10, dtype=torch.float64),
                                  torch.full((len(time),), 40e-9, dtype=torch.float64)).detach().numpy().ravel()
        np.testing.assert_allclose(actual, solver.pulse_fraction(time, 40e-9)*config.generation_per_rad_cm3*1e10, rtol=1e-14)

    def test_linear_diffusion_agrees_with_slab_series(self):
        config = replace(ModelConfig(), majority_n_cm3=1e30, srh_tau_n_s=1e20,
                         srh_tau_p_s=1e20, auger_n_cm6_s=0., auger_p_cm6_s=0.)
        time = np.r_[-1e-9, 0., 10e-9, 30e-9, 60e-9, 100e-9, 300e-9]
        dose, duration, area = 1e9, 40e-9, .01
        result = CarrierSolver(config, SolverConfig(cells=120)).solve(time,
            dose_rate_rad_s=dose, exposure_s=duration, area_cm2=area, current_sign=1.)
        odd = np.arange(1, 2000, 2)
        rate = config.diffusion_p_cm2_s*(odd*np.pi/config.length_cm)**2
        flux = []
        for value in time:
            if value <= 0:
                flux.append(0.)
            elif value < duration:
                flux.append(1.-8/np.pi**2*np.sum(np.exp(-rate*value)/odd**2))
            else:
                flux.append(8/np.pi**2*np.sum((np.exp(-rate*(value-duration))-np.exp(-rate*value))/odd**2))
        expected = np.array(flux)*ELEMENTARY_CHARGE_C*area*config.generation_per_rad_cm3*dose*config.length_cm
        np.testing.assert_allclose(result["delayed_a"], expected, rtol=.003, atol=expected.max()*1e-7)
        self.assertLess(result["audit"]["carrier_balance_relative_error"], 1e-8)

    def test_zero_generation_pretrigger_and_area_scaling(self):
        solver = CarrierSolver(solver=SolverConfig(cells=24))
        time = np.linspace(-20e-9, 300e-9, 130)
        options = dict(dose_rate_rad_s=2e10, exposure_s=40e-9, area_cm2=.01)
        first = solver.solve(time, **options)
        second = solver.solve(time, **(options | {"area_cm2": .02}))
        np.testing.assert_array_equal(first["current_a"][time <= 0], 0.)
        np.testing.assert_array_equal(second["current_a"], first["current_a"]*2)
        self.assertLess(first["audit"]["carrier_balance_relative_error"], 1e-6)
        empty = solver.solve(time, **(options | {"dose_rate_rad_s": 0.}))
        np.testing.assert_array_equal(empty["current_a"], 0.)

    def test_bad_inputs_fail_before_solving(self):
        with self.assertRaises(ValueError):
            SolverConfig(cells=3)
        with self.assertRaises(ValueError):
            SolverConfig(pulse="fit")
        with self.assertRaises(ValueError):
            CarrierSolver().solve([0., 0.], dose_rate_rad_s=1., exposure_s=1., area_cm2=1.)


if __name__ == "__main__":
    unittest.main()
