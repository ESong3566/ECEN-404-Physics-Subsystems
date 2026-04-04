from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from diode_db import DIODE_ORDER, DIODE_DB

FEATURE_KEYS = len(DIODE_DB[DIODE_ORDER[0]].feature_vector())

def build_spice_feature_tensor(diode_oh: torch.Tensor) -> torch.Tensor:
    rows = []
    for i, name in enumerate(DIODE_ORDER):
        rows.append(DIODE_DB[name].feature_vector())
    table = torch.tensor(rows, dtype=diode_oh.dtype, device=diode_oh.device)  # [n_diodes, n_feat]
    return diode_oh @ table  # [batch, n_feat]

def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        allow_unused=False,
    )[0]


def ensure_column(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        return x.unsqueeze(1)
    return x


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 96, depth: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(depth)])
        self.out_proj = nn.Linear(hidden, out_dim)

        nn.init.xavier_normal_(self.in_proj.weight)
        nn.init.zeros_(self.in_proj.bias)

        for layer in self.blocks:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

        nn.init.xavier_normal_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.in_proj(x))
        for layer in self.blocks:
            h = h + 0.5 * torch.tanh(layer(h))
        return self.out_proj(h)


class TrueRadiationPINN(nn.Module):
    """
    Stricter PINN:
    - predicts phi_n(x,t) and phi_p(x,t)
    - enforces PDE residuals
    - uses boundary and initial conditions
    - derives delayed current from boundary fluxes
    """

    def __init__(self, n_diode_types: int = 3, hidden: int = 96, depth: int = 4):
        super().__init__()
        self.n_diode_types = n_diode_types

        # inputs: x, t, bias, load, dose, exposure, diode_onehot
        self.net = ResidualMLP(6 + n_diode_types + FEATURE_KEYS, 2, hidden=hidden, depth=depth)

        # pulse / generation parameters per diode
        self.pulse_delay_raw = nn.Parameter(torch.full((n_diode_types,), 0.0))
        self.log_steepness = nn.Parameter(torch.full((n_diode_types,), math.log(8e-9)))
        self.log_prompt_scale = nn.Parameter(torch.full((n_diode_types,), math.log(8e-3)))
        self.log_g_scale = nn.Parameter(torch.zeros(n_diode_types))

        # effective low-injection PDE parameters per diode
        self.log_Dn = nn.Parameter(torch.full((n_diode_types,), math.log(0.08)))
        self.log_Dp = nn.Parameter(torch.full((n_diode_types,), math.log(0.03)))
        self.log_tau_n = nn.Parameter(torch.full((n_diode_types,), math.log(120e-9)))
        self.log_tau_p = nn.Parameter(torch.full((n_diode_types,), math.log(120e-9)))

        # learned current scales from gradients
        self.log_flux_scale_n = nn.Parameter(torch.full((n_diode_types,), math.log(2e-3)))
        self.log_flux_scale_p = nn.Parameter(torch.full((n_diode_types,), math.log(2e-3)))

    def _select_param(self, param_vec: torch.Tensor, diode_oh: torch.Tensor) -> torch.Tensor:
        return torch.sum(diode_oh * param_vec.unsqueeze(0), dim=1, keepdim=True)

    def _normalize_inputs(
        self,
        x: torch.Tensor,
        t_s: torch.Tensor,
        bias_V: torch.Tensor,
        load_ohm: torch.Tensor,
        dose_rate: torch.Tensor,
        exposure_s: torch.Tensor,
        diode_oh: torch.Tensor,
    ) -> torch.Tensor:
        x = ensure_column(x)
        t_s = ensure_column(t_s)
        bias_V = ensure_column(bias_V)
        load_ohm = ensure_column(load_ohm)
        dose_rate = ensure_column(dose_rate)
        exposure_s = ensure_column(exposure_s)

        t_n = t_s / 1e-7
        bias_n = bias_V / 5.0
        load_n = torch.log10(torch.clamp(load_ohm, min=1.0)) / 6.0
        dose_n = torch.log10(torch.clamp(dose_rate, min=1.0)) / 12.0
        expo_n = exposure_s / 1e-7

        spice_feat = build_spice_feature_tensor(diode_oh)

        return torch.cat([x, t_n, bias_n, load_n, dose_n, expo_n, diode_oh, spice_feat], dim=1)

    def generation(
        self,
        t_s: torch.Tensor,
        dose_rate: torch.Tensor,
        exposure_s: torch.Tensor,
        diode_oh: torch.Tensor,
    ) -> torch.Tensor:
        t_s = ensure_column(t_s)
        dose_rate = ensure_column(dose_rate)
        exposure_s = ensure_column(exposure_s)

        max_delay = 200e-9
        delay = max_delay * torch.sigmoid(self._select_param(self.pulse_delay_raw, diode_oh))
        steep = torch.clamp(torch.exp(self._select_param(self.log_steepness, diode_oh)), 0.5e-9, 30e-9)

        pulse_on = torch.sigmoid((t_s - delay) / steep)
        pulse_off = torch.sigmoid((t_s - delay - exposure_s) / steep)
        pulse = pulse_on - pulse_off

        g_scale = torch.exp(self._select_param(self.log_g_scale, diode_oh))
        dose_n = torch.log10(torch.clamp(dose_rate, min=1.0)) / 12.0

        return pulse * dose_n * g_scale

    def fields(
        self,
        x: torch.Tensor,
        t_s: torch.Tensor,
        bias_V: torch.Tensor,
        load_ohm: torch.Tensor,
        dose_rate: torch.Tensor,
        exposure_s: torch.Tensor,
        diode_oh: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        inp = self._normalize_inputs(x, t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh)
        out = self.net(inp)

        phi_n = F.softplus(out[:, 0:1])
        phi_p = F.softplus(out[:, 1:2])
        #phi_n = F.softplus(out[:, 0:1]) - math.log(2.0)
        #phi_p = F.softplus(out[:, 1:2]) - math.log(2.0)

        #phi_n = torch.clamp(phi_n, min=0.0)
        #phi_p = torch.clamp(phi_p, min=0.0)

        return {"phi_n": phi_n, "phi_p": phi_p}

    def pde_residuals(
        self,
        x: torch.Tensor,
        t_s: torch.Tensor,
        bias_V: torch.Tensor,
        load_ohm: torch.Tensor,
        dose_rate: torch.Tensor,
        exposure_s: torch.Tensor,
        diode_oh: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x = ensure_column(x).requires_grad_(True)
        t_s = ensure_column(t_s).requires_grad_(True)

        fields = self.fields(x, t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh)
        phi_n = fields["phi_n"]
        phi_p = fields["phi_p"]

        phi_n_t = grad(phi_n, t_s)
        phi_p_t = grad(phi_p, t_s)
        phi_n_x = grad(phi_n, x)
        phi_p_x = grad(phi_p, x)
        phi_n_xx = grad(phi_n_x, x)
        phi_p_xx = grad(phi_p_x, x)

        Dn = torch.clamp(torch.exp(self._select_param(self.log_Dn, diode_oh)), 1e-4, 1.0)
        Dp = torch.clamp(torch.exp(self._select_param(self.log_Dp, diode_oh)), 1e-4, 1.0)
        tau_n = torch.clamp(torch.exp(self._select_param(self.log_tau_n, diode_oh)), 1e-10, 50e-6)
        tau_p = torch.clamp(torch.exp(self._select_param(self.log_tau_p, diode_oh)), 1e-10, 50e-6)

        g = 1e6 * self.generation(t_s, dose_rate, exposure_s, diode_oh)

        # low-injection 1D PDE
        r_n = phi_n_t - Dn * phi_n_xx + phi_n / tau_n - g
        r_p = phi_p_t - Dp * phi_p_xx + phi_p / tau_p - g

        return {
            "phi_n": phi_n,
            "phi_p": phi_p,
            "phi_n_x": phi_n_x,
            "phi_p_x": phi_p_x,
            "r_n": r_n,
            "r_p": r_p,
            "g": g,
        }

    def current(
        self,
        t_s: torch.Tensor,
        bias_V: torch.Tensor,
        load_ohm: torch.Tensor,
        dose_rate: torch.Tensor,
        exposure_s: torch.Tensor,
        diode_oh: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        t_s = ensure_column(t_s).requires_grad_(True)
        n = t_s.shape[0]

        zeros = torch.zeros((n, 1), dtype=t_s.dtype, device=t_s.device, requires_grad=True)
        ones = torch.ones((n, 1), dtype=t_s.dtype, device=t_s.device, requires_grad=True)

        left = self.fields(zeros, t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh)
        right = self.fields(ones, t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh)

        phi_p_x_left = grad(left["phi_p"], zeros)
        phi_n_x_right = grad(right["phi_n"], ones)

        g = 1e6 * self.generation(t_s, dose_rate, exposure_s, diode_oh)

        prompt_scale = torch.exp(self._select_param(self.log_prompt_scale, diode_oh))
        flux_scale_p = torch.exp(self._select_param(self.log_flux_scale_p, diode_oh))
        flux_scale_n = torch.exp(self._select_param(self.log_flux_scale_n, diode_oh))

        I_prompt = -prompt_scale * g
        I_delay_p = -flux_scale_p * phi_p_x_left
        I_delay_n = flux_scale_n * phi_n_x_right
        I_total = I_prompt + I_delay_p + I_delay_n

        return {
            "total": I_total,
            "prompt": I_prompt,
            "delay_p": I_delay_p,
            "delay_n": I_delay_n,
            "g": g,
            "phi_p_x_left": phi_p_x_left,
            "phi_n_x_right": phi_n_x_right,
        }

    def prompt_only_current(
        self,
        t_s: torch.Tensor,
        dose_rate: torch.Tensor,
        exposure_s: torch.Tensor,
        diode_oh: torch.Tensor,
        ) -> torch.Tensor:
        t_s = ensure_column(t_s)
        dose_rate = ensure_column(dose_rate)
        exposure_s = ensure_column(exposure_s)

        max_delay = 200e-9
        delay = max_delay * torch.sigmoid(self._select_param(self.pulse_delay_raw, diode_oh))
        steep = torch.clamp(
            torch.exp(self._select_param(self.log_steepness, diode_oh)),
            0.5e-9,
            30e-9,
        )

        pulse_on = torch.sigmoid((t_s - delay) / steep)
        pulse_off = torch.sigmoid((t_s - delay - exposure_s) / steep)
        pulse = pulse_on - pulse_off

        prompt_scale = torch.exp(self._select_param(self.log_prompt_scale, diode_oh))

        # keep dose influence bounded and dimensionless
        dose_n = torch.log10(torch.clamp(dose_rate, min=1.0)) / 12.0

        return prompt_scale * dose_n * pulse
    def prompt_only_i_hat(
        self,
        t_s: torch.Tensor,
        bias_V: torch.Tensor,
        load_ohm: torch.Tensor,
        dose_rate: torch.Tensor,
        exposure_s: torch.Tensor,
        diode_oh: torch.Tensor,
    ) -> torch.Tensor:
        del bias_V, load_ohm
        return self.prompt_only_current(t_s, dose_rate, exposure_s, diode_oh)

model = TrueRadiationPINN(n_diode_types=len(DIODE_ORDER), hidden=96, depth=4)


def i_hat(t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh):
    return model.current(t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh)["total"]


def predict_parts(t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh):
    return model.current(t_s, bias_V, load_ohm, dose_rate, exposure_s, diode_oh)


def save_model(path: str) -> None:
    torch.save(model.state_dict(), path)


def load_model(path: str, map_location: str = "cpu") -> None:
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state)