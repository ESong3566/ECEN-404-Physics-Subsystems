"""Check the full measured-voltage objective against numerical derivatives.

These synthetic checks join the carrier field, boundary-flux current, circuit
adjoint and normalized measured-sample loss. They do not establish experimental
measurement mapping or convergence on the real dataset.
"""
from types import SimpleNamespace
import unittest

import torch

from radiation_pinn.physics import ModelConfig, RadiationPINN
from radiation_pinn.voltage_circuit import SMAJ400ACircuit
from radiation_pinn.voltage_training import VoltageBatch, voltage_loss


class EndToEndGradientTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(260026)
        self.model = RadiationPINN(ModelConfig(
            hidden=6, depth=2, area_initial_cm2=1e-5)).double()
        self.time = torch.tensor(
            [-20., -2., 0., .7, 2., 5., 10., 17., 29., 40., 44., 55., 90., 160., 320.],
            dtype=torch.float64) * 1e-9
        features = torch.stack([
            torch.sin(self.time / 1e-7), torch.full_like(self.time, -.2),
            torch.zeros_like(self.time), torch.full_like(self.time, .1)], dim=1)
        dose = torch.full((len(self.time), 1), 1e8, dtype=torch.float64)
        exposure = torch.full_like(dose, 40e-9)
        self.inputs = self.time[:, None], features, dose, exposure
        self.parameters = list(self.model.parameters())
        self.original = [p.detach().clone() for p in self.parameters]
        directions = [torch.randn_like(p) for p in self.parameters]
        norm = sum(float(d.square().sum()) for d in directions) ** .5
        self.directions = [d / norm for d in directions]

    def move(self, step):
        with torch.no_grad():
            for parameter, original, direction in zip(
                    self.parameters, self.original, self.directions):
                parameter.copy_(original + step * direction)

    def check_derivative(self, objective, *, area_expected):
        self.move(0.)
        gradients = torch.autograd.grad(
            objective(), self.parameters, allow_unused=True)
        # A finite overall directional derivative could hide a disconnected
        # parameter, so check the area and every neural layer separately too.
        if area_expected:
            self.assertIsNotNone(gradients[0])
            self.assertGreater(float(gradients[0].abs()), 0.)
        else:
            self.assertIsNone(gradients[0])
        for parameter, gradient in zip(self.parameters[1:], gradients[1:]):
            self.assertIsNotNone(gradient)
            self.assertEqual(gradient.shape, parameter.shape)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.)
        analytic = sum(float((g * d).sum())
                       for g, d in zip(gradients, self.directions) if g is not None)
        self.assertGreater(abs(analytic), 1e-6)
        discrepancies = []
        try:
            # Several central-difference steps separate solver roundoff from a
            # real derivative disagreement; no training or fitting is involved.
            for step in (1e-4, 3e-5, 1e-5):
                self.move(step)
                plus = float(objective().detach())
                self.move(-step)
                minus = float(objective().detach())
                numerical = (plus - minus) / (2 * step)
                discrepancies.append(abs(analytic - numerical)
                    / max(abs(analytic), abs(numerical), 1e-8))
        finally:
            self.move(0.)
        self.assertLess(min(discrepancies), 3e-4, discrepancies)

    def test_measured_voltage_loss_reaches_network_and_collection_area(self):
        circuit = SMAJ400ACircuit()
        indices = torch.tensor([0, 2, 4, 6, 8, 11, 14], dtype=torch.long)
        for load in (81.3, 1e6):
            for bias in (0., -5.25):
                for sign in (-1., 1.):
                    with self.subTest(load=load, bias=bias, sign=sign):
                        # Targets are independent synthetic functions, not the
                        # circuit's own output or a recorded held-out response.
                        measured = bias + .04 * torch.sin(self.time[indices] / 25e-9)
                        batch = VoltageBatch(
                            shot=SimpleNamespace(load_ohm=load, bias_v=bias),
                            inputs=self.inputs, time_s=self.time,
                            measured_v=measured, measured_indices=indices,
                            scale_v=1.7, end_s=320e-9)
                        self.check_derivative(lambda: voltage_loss(
                            sign * self.model(*self.inputs), batch, circuit),
                            area_expected=True)

    def test_pde_residual_reaches_network_but_not_collection_area(self):
        xi = torch.linspace(.07, .93, 13, dtype=torch.float64)[:, None]
        time = torch.linspace(1.1e-9, 150e-9, 13, dtype=torch.float64)[:, None]
        features = torch.zeros((13, 4), dtype=torch.float64)
        dose = torch.full_like(time, 1e8)
        exposure = torch.full_like(time, 40e-9)
        self.check_derivative(lambda: self.model.residual(
            xi, time, features, dose, exposure).square().mean(),
            area_expected=False)


if __name__ == '__main__':
    unittest.main()
