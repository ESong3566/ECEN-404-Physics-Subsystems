import torch
import torch.nn as nn
import torch.nn.functional as F

from diode_db import DIODE_ORDER


class HybridRadiationSourceModel(nn.Module):
    """
    Hybrid behavioral radiation current source.

    Output:
        I_total(t) = I_prompt(t) + I_delay(t) + I_corr(t)

    Philosophy:
        - prompt branch gives the main fast pulse
        - delay branch gives a causal decay / memory effect
        - correction branch learns the remaining mismatch
        - ordinary diode IV behavior should still be handled by Xyce/SPICE
    """

    def __init__(self, n_diode_types=3, hidden=32):
        super().__init__()
        self.n_diode_types = n_diode_types

        # Prompt pulse parameters (all per diode)
        self.log_prompt_amp = nn.Parameter(torch.full((n_diode_types,), -3.5))   # ~15 mA initial
        self.log_g_scale = nn.Parameter(torch.full((n_diode_types,), 0.0))
        self.pulse_delay = nn.Parameter(torch.full((n_diode_types,), 40e-9))
        self.log_steepness = nn.Parameter(torch.full((n_diode_types,), -19.0))   # ~5.6 ns

        # Single-state delayed branch parameters
        self.log_tau_delay = nn.Parameter(torch.full((n_diode_types,), -15.5))   # ~185 ns
        self.log_delay_gain = nn.Parameter(torch.full((n_diode_types,), -0.8))

        # Small correction branch
        self.log_corr_scale = nn.Parameter(torch.tensor(-4.0))

        # Delay-drive net
        delay_in_dim = 6 + n_diode_types  # t, prompt, bias, load, dose, expo, diode_oh
        self.delay_net = nn.Sequential(
            nn.Linear(delay_in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )

        # Correction net
        corr_in_dim = 5 + n_diode_types   # t, bias, load, dose, expo, diode_oh
        self.corr_net = nn.Sequential(
            nn.Linear(corr_in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )

        nn.init.normal_(self.delay_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.delay_net[-1].bias)
        nn.init.normal_(self.corr_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.corr_net[-1].bias)

    def _select_param(self, param_vec, diode_oh):
        return torch.sum(diode_oh * param_vec.unsqueeze(0), dim=1, keepdim=True)

    def _prompt_current(self, t_s, dose_rate, exposure_s, diode_oh):
        delay = self._select_param(self.pulse_delay, diode_oh)

        steepness = torch.clamp(
            torch.exp(self._select_param(self.log_steepness, diode_oh)),
            min=0.5e-9,
            max=30e-9
        )

        pulse_on = torch.sigmoid((t_s - delay) / steepness)
        pulse_off = torch.sigmoid((t_s - delay - exposure_s) / steepness)
        pulse_shape = pulse_on - pulse_off

        prompt_amp = torch.exp(self._select_param(self.log_prompt_amp, diode_oh))
        g_scale = torch.exp(self._select_param(self.log_g_scale, diode_oh))

        # dose normalization: keeps dose-rate influence bounded
        dose_n = torch.log10(torch.clamp(dose_rate, min=1.0)) / 12.0
        dose_factor = 1.0 + g_scale * dose_n

        # radiation source polarity: negative current injection was what you were using
        I_prompt = -prompt_amp * dose_factor * pulse_shape
        return I_prompt, pulse_shape

    def _delay_inputs(self, t_s, prompt_abs, bias_V, load_ohm, dose_rate, exposure_s, diode_oh):
        t_n = t_s / 1e-7
        prompt_n = prompt_abs / 1e-2
        bias_n = bias_V / 5.0
        load_n = torch.log10(torch.clamp(load_ohm, min=1.0)) / 6.0
        dose_n = torch.log10(torch.clamp(dose_rate, min=1.0)) / 12.0
        expo_n = exposure_s / 1e-7
        return torch.cat([t_n, prompt_n, bias_n, load_n, dose_n, expo_n, diode_oh], dim=1)

    def _corr_inputs(self, t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh):
        t_n = t_s / 1e-7
        bias_n = bias_V / 5.0
        load_n = torch.log10(torch.clamp(load_ohm, min=1.0)) / 6.0
        dose_n = torch.log10(torch.clamp(dose_rate, min=1.0)) / 12.0
        expo_n = exposure_s / 1e-7
        return torch.cat([t_n, bias_n, load_n, dose_n, expo_n, diode_oh], dim=1)

    def _single_state_delay(self, t_s, drive, diode_oh):
        """
        Simple causal first-order memory state.
        Still sequential, but much cheaper and more stable than the earlier two-state setup.
        """
        idx = torch.argsort(t_s[:, 0])
        inv_idx = torch.empty_like(idx)
        inv_idx[idx] = torch.arange(idx.shape[0], device=idx.device)

        t_sorted = t_s[idx]
        d_sorted = drive[idx]
        diode_sorted = diode_oh[idx]

        tau = torch.clamp(
            torch.exp(self._select_param(self.log_tau_delay, diode_sorted)),
            min=1e-10,
            max=50e-6
        )
        gain = torch.exp(self._select_param(self.log_delay_gain, diode_sorted))

        z = torch.zeros((1, 1), dtype=t_s.dtype, device=t_s.device)
        prev_t = t_sorted[0:1]
        out = []

        for k in range(t_sorted.shape[0]):
            tk = t_sorted[k:k+1]
            dt = torch.clamp(tk - prev_t, min=0.0)
            prev_t = tk

            a = torch.exp(-dt / tau[k:k+1])
            u = d_sorted[k:k+1]

            z = a * z + (1.0 - a) * u
            out.append(gain[k:k+1] * z)

        i_sorted = torch.cat(out, dim=0)
        return i_sorted[inv_idx]

    def forward(self, t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh, return_parts=False):
        I_prompt, pulse_shape = self._prompt_current(
            t_s=t_s,
            dose_rate=dose_rate,
            exposure_s=exposure_s,
            diode_oh=diode_oh
        )

        delay_in = self._delay_inputs(
            t_s=t_s,
            prompt_abs=torch.abs(I_prompt),
            bias_V=bias_V,
            load_ohm=load_ohm,
            dose_rate=dose_rate,
            exposure_s=exposure_s,
            diode_oh=diode_oh
        )

        delay_drive = F.softplus(self.delay_net(delay_in))
        delay_drive = delay_drive * torch.clamp(pulse_shape, min=0.0)

        I_delay = self._single_state_delay(t_s, delay_drive, diode_oh)

        corr_in = self._corr_inputs(
            t_s=t_s,
            bias_V=bias_V,
            load_ohm=load_ohm,
            dose_rate=dose_rate,
            exposure_s=exposure_s,
            diode_oh=diode_oh
        )

        I_corr = torch.exp(self.log_corr_scale) * self.corr_net(corr_in)

        # keep correction mostly local to pulse region
        I_corr = I_corr * torch.clamp(pulse_shape + 0.25, min=0.0)

        I_total = I_prompt + I_delay + I_corr

        if return_parts:
            return {
                "total": I_total,
                "prompt": I_prompt,
                "delay": I_delay,
                "corr": I_corr,
                "pulse_shape": pulse_shape,
                "delay_drive": delay_drive,
            }

        return I_total


model = HybridRadiationSourceModel(n_diode_types=len(DIODE_ORDER), hidden=32)


def i_hat(t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh):
    return model(t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh)


def predict_parts(t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh):
    return model(
        t_s=t_s,
        bias_V=bias_V,
        load_ohm=load_ohm,
        dose_rate=dose_rate,
        exposure_s=exposure_s,
        diode_oh=diode_oh,
        return_parts=True,
    )


def save_model(path):
    torch.save(model.state_dict(), path)


def load_model(path, map_location="cpu"):
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state)