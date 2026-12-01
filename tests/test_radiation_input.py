"""PCD-conditioned PINN: physical input, derivatives, and checkpoint isolation."""
from dataclasses import FrozenInstanceError, replace
import io
import json
import unittest

import torch

from radiation_pinn.physics import ELEMENTARY_CHARGE_C, ModelConfig, RadiationPINN
from radiation_pinn.radiation_input import RadiationProfile


def example_profile(fraction=None):
    return RadiationProfile([0., 20e-9, 40e-9, 80e-9],
                            fraction or [0., 1., .5, 0.], -40e-9,
                            {'input_columns': ['time2', 'PCD3_B'], 'nested': {'fitted': False}})


class RadiationProfileTests(unittest.TestCase):
    def test_piecewise_linear_values_exact_integral_and_negative_physical_time(self):
        profile = example_profile()
        time = torch.tensor([-50., -40., -30., -10., 10., 40., 50.], dtype=torch.float64)*1e-9
        expected = torch.tensor([0., 0., .5, .75, .375, 0., 0.], dtype=torch.float64)
        torch.testing.assert_close(profile.fraction(time), expected, rtol=1e-14, atol=1e-15)
        integral = torch.tensor([0., 0., 2.5, 18.75, 29.375, 35., 35.], dtype=torch.float64)*1e-9
        torch.testing.assert_close(profile.cumulative(time), integral, rtol=1e-14, atol=1e-22)
        self.assertEqual(profile.origin_s, -40e-9)
        self.assertEqual(profile.end_s, 40e-9)

    def test_time_derivatives_and_integral_derivative_match_radiation_fraction(self):
        profile = example_profile()
        nanoseconds = torch.tensor([-50., -30., -10., 10., 50.], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: profile.fraction(x*1e-9),
                                                (nanoseconds,), eps=1e-5, atol=1e-7))
        self.assertTrue(torch.autograd.gradcheck(lambda x: profile.cumulative(x*1e-9)/1e-9,
                                                (nanoseconds,), eps=1e-5, atol=1e-7))
        time = (nanoseconds*1e-9).detach().requires_grad_(True)
        derivative = torch.autograd.grad(profile.cumulative(time).sum(), time)[0]
        torch.testing.assert_close(derivative, profile.fraction(time), rtol=1e-14, atol=1e-15)

    def test_profile_and_provenance_are_immutable_and_json_replayable(self):
        original = example_profile().to_dict()
        profile = RadiationProfile.from_dict(original)
        original['fraction'][1] = 0.
        original['audit']['nested']['fitted'] = True
        profile.audit['nested']['fitted'] = True
        self.assertEqual(profile.to_dict()['fraction'][1], 1.)
        self.assertFalse(profile.audit['nested']['fitted'])
        with self.assertRaises(FrozenInstanceError):
            profile.origin_s = 0.
        restored = RadiationProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
        self.assertEqual(restored, profile)

    def test_float32_columns_preserve_dtype_shape_and_finite_gradients(self):
        time = torch.tensor([[-50e-9], [-30e-9], [10e-9], [60e-9]], requires_grad=True)
        profile = example_profile()
        value = profile.fraction(time)+profile.cumulative(time)/40e-9
        self.assertEqual(value.shape, time.shape)
        self.assertEqual(value.dtype, time.dtype)
        value.sum().backward()
        self.assertTrue(torch.isfinite(time.grad).all())

    def test_invalid_profiles_fail_before_use(self):
        for times, fractions in (([0., 0.], [0., 0.]), ([1., 2.], [0., 0.]),
                                 ([0., 1., 2.], [0., 1.1, 0.]), ([0., 1.], [.1, 0.])):
            with self.subTest(times=times, fractions=fractions), self.assertRaises(ValueError):
                RadiationProfile(times, fractions)


class PCDPhysicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)
        torch.set_num_threads(1)
        self.config = ModelConfig(hidden=8, depth=2, radiation_input='pcd')
        self.model = RadiationPINN(self.config).double()
        self.profile = example_profile()
        self.time = torch.tensor([[-50e-9], [-40e-9], [-30e-9], [-10e-9], [10e-9], [30e-9], [80e-9]], dtype=torch.float64)
        self.features = torch.zeros(len(self.time), 4, dtype=torch.float64)
        self.dose = torch.full_like(self.time, 1e10)
        self.exposure = torch.full_like(self.time, 40e-9)
        self.xi = torch.full_like(self.time, .4)

    def test_profile_is_explicit_and_legacy_mode_rejects_it(self):
        with self.assertRaisesRegex(ValueError, 'explicit immutable RadiationProfile'):
            self.model(self.time, self.features, self.dose, self.exposure)
        legacy = RadiationPINN(replace(self.config, radiation_input='rounded')).double()
        with self.assertRaisesRegex(ValueError, 'does not accept'):
            legacy(self.time, self.features, self.dose, self.exposure, radiation_profile=self.profile)
        with self.assertRaises(ValueError):
            ModelConfig(radiation_input='fit-from-diode')

    def test_generation_and_prompt_use_the_actual_profile(self):
        generation = self.model.generation(self.time, self.dose, self.exposure, radiation_profile=self.profile)
        expected = self.config.generation_per_rad_cm3*self.dose*self.profile.fraction(self.time)
        torch.testing.assert_close(generation, expected)
        current = self.model.current(self.time, self.features, self.dose, self.exposure, radiation_profile=self.profile)
        expected_prompt = ELEMENTARY_CHARGE_C*self.model.area_cm2*self.config.depletion_width_cm*expected
        torch.testing.assert_close(current['prompt'], expected_prompt)
        self.assertGreater(float(current['prompt'][2].detach()), 0.)  # Before the 10% display anchor.
        self.assertGreater(float(current['delayed'][-1].detach()), 0.)
        torch.testing.assert_close(current['total'][:2], torch.zeros_like(self.time[:2]))

    def test_profile_changes_physics_and_network_not_only_plotted_source(self):
        second = example_profile([0., .2, .9, 0.])
        first_terms = self.model.residual_terms(self.xi, self.time, self.features, self.dose, self.exposure,
                                               radiation_profile=self.profile)
        second_terms = self.model.residual_terms(self.xi, self.time, self.features, self.dose, self.exposure,
                                                radiation_profile=second)
        self.assertFalse(torch.equal(first_terms['generation'], second_terms['generation']))
        self.assertFalse(torch.equal(first_terms['temporal'], second_terms['temporal']))
        first_field = self.model.fields(self.xi, self.time, self.features, self.dose, self.exposure,
                                       radiation_profile=self.profile)
        second_field = self.model.fields(self.xi, self.time, self.features, self.dose, self.exposure,
                                        radiation_profile=second)
        self.assertFalse(torch.equal(first_field, second_field))
        self.assertEqual(self.model.net[0].in_features, self.model.feature_dim+4)

    def test_cumulative_history_conditions_network_after_radiation_ends(self):
        config = replace(self.config, depth=1, hidden=2)
        model = RadiationPINN(config).double()
        with torch.no_grad():
            for parameter in model.net.parameters():
                parameter.zero_()
            model.net[0].weight[0, -1] = 1.
            model.net[-1].weight[0, 0] = 1.
        time = torch.full_like(self.time, 80e-9)
        second = example_profile([0., .2, .1, 0.])
        a = model.fields(self.xi, time, self.features, self.dose, self.exposure, radiation_profile=self.profile)
        b = model.fields(self.xi, time, self.features, self.dose, self.exposure, radiation_profile=second)
        torch.testing.assert_close(self.profile.fraction(time), second.fraction(time))  # Both zero now.
        self.assertTrue((a > b).all())  # Different independently known radiation history.

    def test_gate_and_decay_follow_profile_support_not_nominal_fwhm(self):
        model = RadiationPINN(replace(self.config, depth=1)).double()
        with torch.no_grad():
            for parameter in model.net.parameters():
                parameter.zero_()
        early = torch.full_like(self.time, -30e-9)
        value = model.fields(self.xi, early, self.features, self.dose, self.exposure,
                             radiation_profile=self.profile)
        self.assertTrue((value > 0).all())
        shorter_nominal = self.exposure/2
        unchanged = model.fields(self.xi, early, self.features, self.dose, shorter_nominal,
                                 radiation_profile=self.profile)
        torch.testing.assert_close(value, unchanged)  # Network disabled; gate uses actual support.
        time = torch.full_like(self.time, 80e-9)
        later = time+self.config.tail_time_s
        first = model.fields(self.xi, time, self.features, self.dose, self.exposure,
                             radiation_profile=self.profile)
        second = model.fields(self.xi, later, self.features, self.dose, self.exposure,
                              radiation_profile=self.profile)
        torch.testing.assert_close(second, first/torch.exp(torch.tensor(1., dtype=first.dtype)))

    def test_time_space_and_parameter_derivatives_remain_finite(self):
        for dtype in (torch.float32, torch.float64):
            model = RadiationPINN(self.config).to(dtype)
            time = self.time.to(dtype).requires_grad_(True)
            xi, features, dose, exposure = (v.to(dtype) for v in (self.xi, self.features, self.dose, self.exposure))
            current = model(time, features, dose, exposure, radiation_profile=self.profile)
            terms = model.residual_terms(xi, time, features, dose, exposure, radiation_profile=self.profile)
            for name, values in terms.items():
                self.assertTrue(torch.isfinite(values).all(), (dtype, name))
            time_gradient = torch.autograd.grad(current.sum(), time, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(time_gradient).all())
            loss = (current/.01).square().mean()+terms['normalized'].square().mean()
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), (dtype, name))

    def test_checkpoint_and_profile_roundtrip_exact_replay(self):
        with torch.no_grad():
            expected = self.model(self.time, self.features, self.dose, self.exposure, radiation_profile=self.profile)
        buffer = io.BytesIO()
        torch.save({'config': self.config.to_dict(), 'state_dict': self.model.state_dict(),
                    'profile': self.profile.to_dict()}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = RadiationPINN(ModelConfig.from_dict(saved['config'])).double()
        restored.load_state_dict(saved['state_dict'])
        profile = RadiationProfile.from_dict(saved['profile'])
        with torch.no_grad():
            actual = restored(self.time, self.features, self.dose, self.exposure, radiation_profile=profile)
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        self.assertFalse(actual.requires_grad)

    def test_legacy_config_state_layout_and_equations_remain_unchanged(self):
        old_config = self.config.to_dict()
        old_config.pop('radiation_input')
        model = RadiationPINN(ModelConfig.from_dict(old_config)).double()
        self.assertEqual(model.config.radiation_input, 'rounded')
        self.assertEqual(model.net[0].in_features, model.feature_dim+2)
        self.assertEqual(set(model.state_dict()), set(self.model.state_dict()))
        time = self.time.clamp_min(0.)
        rise = -torch.expm1(-torch.minimum(time, self.exposure)/model.config.time_scale_s)
        decay = torch.exp(-(time-self.exposure).clamp_min(0.)/model.config.tail_time_s)
        shape = torch.nn.functional.softplus(model.net(torch.cat((2*self.xi-1, self.time/model.config.time_scale_s, self.features), dim=1)))
        expected = (model.config.carrier_scale_cm3*self.dose/model.config.dose_reference_rad_s
                    *rise*decay*(self.time > 0)*4*self.xi*(1-self.xi)*shape)
        actual = model.fields(self.xi, self.time, self.features, self.dose, self.exposure)
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
