"""Analytic/numerical tests of units, limits, conservation terms, and gradients."""
from dataclasses import replace
import json
import unittest

import torch

from radiation_pinn.physics import ELEMENTARY_CHARGE_C, ModelConfig, RadiationPINN


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.config = ModelConfig(hidden=8, depth=2)
        self.model = RadiationPINN(self.config).double()
        self.t = torch.tensor([[-2e-8], [0.0], [1e-8], [8e-8], [1.5e-7], [1e-6]], dtype=torch.float64)
        self.features = torch.zeros(len(self.t), 4, dtype=torch.float64)
        self.dose = torch.full_like(self.t, 1e9)
        self.exposure = torch.full_like(self.t, 1e-7)

    def test_current_and_residual_have_finite_parameter_gradients(self):
        current = self.model(self.t, self.features, self.dose, self.exposure)
        xi = torch.linspace(0.05, 0.95, len(self.t), dtype=torch.float64)[:, None]
        residual = self.model.residual(xi, self.t, self.features, self.dose, self.exposure)
        self.assertTrue(torch.isfinite(current).all())
        self.assertTrue(torch.isfinite(residual).all())
        self.assertTrue((current >= 0).all())
        (current.square().mean() + residual.square().mean()).backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.model.net.parameters()), 0)

    def test_hard_zero_pretrigger_and_zero_generation_solution(self):
        current = self.model(self.t, self.features, self.dose, self.exposure)
        self.assertTrue(torch.equal(current[:2], torch.zeros_like(current[:2])))
        xi = torch.full_like(self.t, 0.5)
        for dose, exposure in ((torch.zeros_like(self.dose), self.exposure),
                               (self.dose, torch.zeros_like(self.exposure))):
            self.assertTrue(torch.equal(self.model(self.t, self.features, dose, exposure), torch.zeros_like(self.t)))
            self.assertTrue(torch.equal(self.model.residual(xi, self.t, self.features, dose, exposure), torch.zeros_like(self.t)))

    def test_vanishing_exposure_has_vanishing_postpulse_response(self):
        xi = torch.full_like(self.t, 0.5)
        t = torch.full_like(self.t, 1e-7)
        a = self.model.fields(xi, t, self.features, self.dose, torch.full_like(t, 1e-13))
        b = self.model.fields(xi, t, self.features, self.dose, torch.full_like(t, 1e-14))
        torch.testing.assert_close(b, a/10, rtol=2e-6, atol=0)

    def test_absorbing_boundary_and_initial_conditions(self):
        for xi in (torch.zeros_like(self.t), torch.ones_like(self.t)):
            u = self.model.fields(xi, self.t, self.features, self.dose, self.exposure)
            self.assertTrue(torch.equal(u, torch.zeros_like(u)))
        u = self.model.fields(torch.full_like(self.t, 0.5), torch.zeros_like(self.t), self.features, self.dose, self.exposure)
        self.assertTrue(torch.equal(u, torch.zeros_like(u)))

    def test_diffusivity_low_and_high_injection_limits(self):
        u = torch.tensor([[0.0], [1e27]], dtype=torch.float64)
        d = self.model.diffusion(u)
        dn, dp = self.config.diffusion_n_cm2_s, self.config.diffusion_p_cm2_s
        self.assertAlmostEqual(float(d[0]), dp, places=7)
        self.assertAlmostEqual(float(d[1]), 2 * dn * dp / (dn + dp), places=9)
        grid = self.model.diffusion(torch.logspace(0, 25, 100, dtype=torch.float64))
        self.assertTrue((grid >= min(dn, dp)).all())
        self.assertTrue((grid <= max(dn, dp)).all())
        self.assertGreater(float(grid[-1] - grid[0]), 1)

    def test_recombination_zero_and_high_injection_units(self):
        losses = self.model.recombination(torch.tensor([[0.0], [1e25]], dtype=torch.float64))
        self.assertEqual(float(losses['total'][0]), 0)
        u = 1e25
        expected_srh = u / (self.config.srh_tau_n_s + self.config.srh_tau_p_s)
        expected_auger = (self.config.auger_n_cm6_s + self.config.auger_p_cm6_s) * u**3
        self.assertAlmostEqual(float(losses['srh'][1]) / expected_srh, 1, places=8)
        self.assertAlmostEqual(float(losses['auger'][1]) / expected_auger, 1, places=8)
        low = self.model.recombination(torch.tensor([[1e3]], dtype=torch.float64))['srh']
        self.assertAlmostEqual(float(low) / (1e3 / self.config.srh_tau_p_s), 1, places=4)

    def test_divergence_contains_carrier_derivative_and_inverse_length_squared(self):
        xi = torch.tensor([[0.2], [0.6]], dtype=torch.float64, requires_grad=True)
        scale = 1e15
        u = scale * (1 + xi).square()
        calculated = self.model.diffusion_divergence(u, xi)
        c = self.config
        dn, dp = c.diffusion_n_cm2_s, c.diffusion_p_cm2_s
        n, p = c.majority_n_cm3 + u, c.intrinsic_cm3**2 / c.majority_n_cm3 + u
        denominator = dn*n + dp*p
        ddu = dn*dp * (2*denominator - (n+p)*(dn+dp)) / denominator.square()
        expected = (self.model.diffusion(u) * 2*scale + ddu * (2*scale*(1+xi)).square()) / c.length_cm**2
        torch.testing.assert_close(calculated, expected, rtol=1e-12, atol=1)
        incomplete = self.model.diffusion(u) * 2*scale / c.length_cm**2
        self.assertGreater(float(((calculated - incomplete) / calculated).abs().min().detach()), 0.01)
        long = RadiationPINN(replace(c, length_cm=2*c.length_cm)).double()
        torch.testing.assert_close(long.diffusion_divergence(u, xi), calculated / 4, rtol=1e-12, atol=1)

    def test_boundary_flux_scales_with_inverse_physical_length(self):
        other = RadiationPINN(replace(self.config, length_cm=2*self.config.length_cm)).double()
        other.load_state_dict(self.model.state_dict())
        a = self.model.current(self.t, self.features, self.dose, self.exposure)
        b = other.current(self.t, self.features, self.dose, self.exposure)
        torch.testing.assert_close(b['delayed'], a['delayed']/2)
        torch.testing.assert_close(b['prompt'], a['prompt'])
        self.assertGreater(float(a['delayed'][4].detach()), 0)  # physical relaxation after pulse
        self.assertEqual(float(a['prompt'][4].detach()), 0)

    def test_prompt_generation_units_and_compact_pulse(self):
        g = self.model.generation(self.t, self.dose, self.exposure)
        self.assertTrue(torch.equal(g[[0, 1, 4, 5]], torch.zeros_like(g[[0, 1, 4, 5]])))
        expected_g = 0.01 * 2.33e-3 / (3.6 * ELEMENTARY_CHARGE_C) * 1e9
        self.assertAlmostEqual(float(g[2]) / expected_g, 1)
        prompt = self.model.current(self.t, self.features, self.dose, self.exposure)['prompt']
        expected_i = ELEMENTARY_CHARGE_C * self.config.area_initial_cm2 * self.config.depletion_width_cm * expected_g
        self.assertAlmostEqual(float(prompt[2].detach()) / expected_i, 1, places=6)

    def test_effective_field_and_tail_limits(self):
        zero = self.model.drift_velocity(torch.tensor([[1e16]], dtype=torch.float64))
        self.assertEqual(float(zero), 0)
        field_model = RadiationPINN(replace(self.config, electric_field_V_cm=10)).double()
        velocities = field_model.drift_velocity(torch.tensor([[0.0], [1e27]], dtype=torch.float64))
        self.assertGreater(float(velocities[0]), 0)
        self.assertLess(abs(float(velocities[1])), abs(float(velocities[0]))*1e-10)
        later = torch.full_like(self.t, 1e-3)
        tail = self.model(later, self.features, self.dose, self.exposure)
        self.assertTrue(torch.equal(tail, torch.zeros_like(tail)))

    def test_no_grad_prediction_and_config_round_trip(self):
        with torch.no_grad():
            prediction = self.model(self.t, self.features, self.dose, self.exposure)
        self.assertFalse(prediction.requires_grad)
        self.assertTrue(torch.isfinite(prediction).all())
        restored = ModelConfig.from_dict(json.loads(json.dumps(self.config.to_dict())))
        self.assertEqual(restored, self.config)
        with torch.no_grad():
            self.model.area_raw.fill_(100)
        self.assertLessEqual(float(self.model.area_cm2.detach()), self.config.area_max_cm2*(1+1e-12))
        with torch.no_grad():
            self.model.area_raw.fill_(-100)
        self.assertGreaterEqual(float(self.model.area_cm2.detach()), self.config.area_min_cm2)
        with self.assertRaises(ValueError):
            ModelConfig(length_cm=0)


if __name__ == '__main__':
    unittest.main()
