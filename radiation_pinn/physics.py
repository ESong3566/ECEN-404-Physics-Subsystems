"""Nonlinear, dimensionally explicit excess-carrier ADE (cm, s, A).

All device dimensions and transport constants are effective priors, not measured
SMAJ400A properties. Feature scaling and current polarity belong to the training
pipeline. See docs/PHYSICS.md for the equations and limitations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ELEMENTARY_CHARGE_C = 1.602176634e-19


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 24
    depth: int = 2
    time_scale_s: float = 1e-7
    dose_reference_rad_s: float = 1e9
    length_cm: float = 1e-3
    depletion_width_cm: float = 1e-4
    area_initial_cm2: float = 1e-2
    area_min_cm2: float = 1e-6
    area_max_cm2: float = 1.0
    diffusion_n_cm2_s: float = 35.0
    diffusion_p_cm2_s: float = 12.0
    thermal_voltage_V: float = 0.02585
    majority_n_cm3: float = 1e15
    intrinsic_cm3: float = 1e10
    srh_tau_n_s: float = 2e-7
    srh_tau_p_s: float = 2e-7
    auger_n_cm6_s: float = 2.8e-31
    auger_p_cm6_s: float = 9.9e-32
    electric_field_V_cm: float = 0.0
    pulse_edge_s: float = 2e-9
    tail_time_s: float = 2e-7
    silicon_density_kg_cm3: float = 2.33e-3
    pair_creation_eV: float = 3.6

    def __post_init__(self) -> None:
        positive = (
            "time_scale_s", "dose_reference_rad_s", "length_cm", "depletion_width_cm",
            "area_initial_cm2", "area_min_cm2", "area_max_cm2", "diffusion_n_cm2_s",
            "diffusion_p_cm2_s", "thermal_voltage_V", "majority_n_cm3", "intrinsic_cm3",
            "srh_tau_n_s", "srh_tau_p_s", "pulse_edge_s", "tail_time_s",
            "silicon_density_kg_cm3", "pair_creation_eV",
        )
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"ModelConfig.{name} must be finite and positive; got {value}")
        for name in ("auger_n_cm6_s", "auger_p_cm6_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"ModelConfig.{name} must be finite and nonnegative")
        if not math.isfinite(self.electric_field_V_cm):
            raise ValueError("electric_field_V_cm must be finite")
        if abs(self.electric_field_V_cm) > 100:
            raise ValueError("This low-field effective ADE requires |electric_field_V_cm| <= 100")
        if not self.area_min_cm2 < self.area_initial_cm2 < self.area_max_cm2:
            raise ValueError("Require area_min_cm2 < area_initial_cm2 < area_max_cm2")
        if self.hidden < 1 or self.depth < 1:
            raise ValueError("hidden and depth must be positive integers")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        return cls(**values)

    @property
    def generation_per_rad_cm3(self) -> float:
        # 1 rad = 0.01 J/kg; eV to J uses elementary charge.
        return 0.01 * self.silicon_density_kg_cm3 / (self.pair_creation_eV * ELEMENTARY_CHARGE_C)

    @property
    def carrier_scale_cm3(self) -> float:
        return self.generation_per_rad_cm3 * self.dose_reference_rad_s * self.time_scale_s


def _column(value: Tensor) -> Tensor:
    if value.ndim == 1:
        return value[:, None]
    if value.ndim != 2 or value.shape[1] != 1:
        raise ValueError(f"Expected a tensor of shape (N,) or (N,1); got {tuple(value.shape)}")
    return value


def _grad(value: Tensor, coordinate: Tensor) -> Tensor:
    return torch.autograd.grad(value, coordinate, torch.ones_like(value),
                               create_graph=True, retain_graph=True)[0]


def _smoothstep(value: Tensor) -> Tensor:
    z = value.clamp(0.0, 1.0)
    return z.square() * (3.0 - 2.0 * z)


class RadiationPINN(nn.Module):
    """One carrier field with exact pre-trigger/absorbing-boundary conditions.

    t_s: physical seconds relative to independent trigger; xi: x/length_cm.
    features: (N, feature_dim), externally standardized on training shots only.
    dose_rate: rad(Si)/s; exposure_s: seconds. Current is positive A before the
    externally saved instrumentation/current-source sign convention is applied.
    """

    def __init__(self, config: ModelConfig | None = None, feature_dim: int = 4):
        super().__init__()
        self.config = config or ModelConfig()
        self.feature_dim = feature_dim
        layers: list[nn.Module] = []
        width = feature_dim + 2
        for _ in range(self.config.depth):
            layers.extend((nn.Linear(width, self.config.hidden), nn.Tanh()))
            width = self.config.hidden
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        c = self.config
        fraction = math.log(c.area_initial_cm2 / c.area_min_cm2) / math.log(c.area_max_cm2 / c.area_min_cm2)
        self.area_raw = nn.Parameter(torch.tensor(math.log(fraction / (1.0 - fraction))))

    @property
    def area_cm2(self) -> Tensor:
        c = self.config
        return c.area_min_cm2 * torch.exp(math.log(c.area_max_cm2 / c.area_min_cm2) * self.area_raw.sigmoid())

    def generation(self, t_s: Tensor, dose_rate: Tensor, exposure_s: Tensor) -> Tensor:
        t_s, dose_rate, exposure_s = map(_column, (t_s, dose_rate, exposure_s))
        edge = torch.minimum(torch.full_like(exposure_s, self.config.pulse_edge_s), exposure_s.clamp_min(0) / 4)
        safe_edge = edge.clamp_min(torch.finfo(t_s.dtype).tiny)
        pulse = _smoothstep(t_s / safe_edge) * _smoothstep((exposure_s - t_s) / safe_edge)
        valid = (t_s > 0) & (t_s < exposure_s) & (dose_rate > 0) & (exposure_s > 0)
        return torch.where(valid, self.config.generation_per_rad_cm3 * dose_rate.clamp_min(0) * pulse, torch.zeros_like(t_s))

    def fields(self, xi: Tensor, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor) -> Tensor:
        xi, t_s, dose_rate, exposure_s = map(_column, (xi, t_s, dose_rate, exposure_s))
        if features.ndim != 2 or features.shape != (len(t_s), self.feature_dim):
            raise ValueError(f"features must have shape ({len(t_s)}, {self.feature_dim})")
        c = self.config
        time = t_s.clamp_min(0)
        irradiated_time = torch.minimum(time, exposure_s.clamp_min(0))
        rise = -torch.expm1(-irradiated_time / c.time_scale_s)
        decay = torch.exp(-(time - exposure_s.clamp_min(0)).clamp_min(0) / c.tail_time_s)
        shape = F.softplus(self.net(torch.cat((2.0 * xi - 1.0, t_s / c.time_scale_s, features), dim=1)))
        support = ((t_s > 0) & (dose_rate > 0) & (exposure_s > 0)).to(t_s.dtype)
        return (c.carrier_scale_cm3 * dose_rate.clamp_min(0) / c.dose_reference_rad_s
                * rise * decay * support * 4.0 * xi * (1.0 - xi) * shape)

    def diffusion(self, excess_cm3: Tensor) -> Tensor:
        """D_a(u), cm²/s; minority-hole limit Dp, high-injection harmonic limit."""
        c = self.config
        # Ratios in concentration-scale units avoid unnecessarily large products.
        n = c.majority_n_cm3 / c.carrier_scale_cm3 + excess_cm3 / c.carrier_scale_cm3
        p = (c.intrinsic_cm3**2 / c.majority_n_cm3) / c.carrier_scale_cm3 + excess_cm3 / c.carrier_scale_cm3
        dn, dp = c.diffusion_n_cm2_s, c.diffusion_p_cm2_s
        return dn * dp * (n + p) / (dn * n + dp * p)

    def drift_velocity(self, excess_cm3: Tensor) -> Tensor:
        """Excess drift-flux coefficient, cm/s, for fixed through-current.

        E0 is the dark quasi-neutral field: J0/q=(mu_n*n0+mu_p*p0)*E0.
        Subtracting dark hole flux gives F_excess=v(u)*u. It recovers
        positive minority-hole drift for n-type material, E0 > 0.
        """
        c = self.config
        n = c.majority_n_cm3 / c.carrier_scale_cm3 + excess_cm3 / c.carrier_scale_cm3
        p = (c.intrinsic_cm3**2 / c.majority_n_cm3) / c.carrier_scale_cm3 + excess_cm3 / c.carrier_scale_cm3
        mn = c.diffusion_n_cm2_s / c.thermal_voltage_V
        mp = c.diffusion_p_cm2_s / c.thermal_voltage_V
        imbalance = (c.majority_n_cm3 - c.intrinsic_cm3**2 / c.majority_n_cm3) / c.carrier_scale_cm3
        return mn * mp * imbalance / (mn * n + mp * p) * c.electric_field_V_cm

    def recombination(self, excess_cm3: Tensor) -> dict[str, Tensor]:
        """Return excess SRH and Auger pair-loss rates, cm^-3 s^-1.

        n0*p0=ni² and np-ni²=u*(n0+p0+u); the latter expression avoids
        cancellation at small u. Multiplication order avoids squaring large n.
        """
        c = self.config
        u = excess_cm3
        n0 = c.majority_n_cm3
        p0 = c.intrinsic_cm3**2 / n0
        n, p = n0 + u, p0 + u
        srh = u * ((n0 + p0 + u) / (c.srh_tau_p_s * (n + c.intrinsic_cm3) + c.srh_tau_n_s * (p + c.intrinsic_cm3)))
        auger = ((c.auger_n_cm6_s * n + c.auger_p_cm6_s * p) * (n0 + p0 + u)) * u
        return {"srh": srh, "auger": auger, "total": srh + auger}

    def diffusion_divergence(self, excess_cm3: Tensor, xi: Tensor) -> Tensor:
        """Physical (D(u) u_x)_x, including D'(u) u_x², cm^-3 s^-1."""
        return _grad(self.diffusion(excess_cm3) * _grad(excess_cm3, xi), xi) / self.config.length_cm**2

    def particle_flux(self, excess_cm3: Tensor, xi: Tensor) -> Tensor:
        """Signed +x particle flux -D u_x + v u, cm^-2 s^-1."""
        return -self.diffusion(excess_cm3) * _grad(excess_cm3, xi) / self.config.length_cm + self.drift_velocity(excess_cm3) * excess_cm3

    def residual_terms(self, xi: Tensor, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor) -> dict[str, Tensor]:
        with torch.enable_grad():
            xi, t_s = map(_column, (xi, t_s))
            xi = xi if xi.requires_grad else xi.detach().clone().requires_grad_(True)
            t_s = t_s if t_s.requires_grad else t_s.detach().clone().requires_grad_(True)
            u = self.fields(xi, t_s, features, dose_rate, exposure_s)
            temporal = _grad(u, t_s)
            diffusion = self.diffusion_divergence(u, xi)
            drift = _grad(self.drift_velocity(u) * u, xi) / self.config.length_cm
            recombination = self.recombination(u)["total"]
            generation = self.generation(t_s, dose_rate, exposure_s)
            physical = temporal - diffusion + drift + recombination - generation
            return {"temporal": temporal, "diffusion": diffusion, "drift": drift,
                    "recombination": recombination, "generation": generation,
                    "physical": physical, "normalized": physical * (self.config.time_scale_s / self.config.carrier_scale_cm3)}

    def residual(self, xi: Tensor, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor) -> Tensor:
        return self.residual_terms(xi, t_s, features, dose_rate, exposure_s)["normalized"]

    def current(self, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor) -> dict[str, Tensor]:
        keep_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            t_s = _column(t_s)
            left = torch.zeros_like(t_s, requires_grad=True)
            right = torch.ones_like(t_s, requires_grad=True)
            u_left = self.fields(left, t_s, features, dose_rate, exposure_s)
            u_right = self.fields(right, t_s, features, dose_rate, exposure_s)
            outward = self.particle_flux(u_right, right) - self.particle_flux(u_left, left)
            delayed = ELEMENTARY_CHARGE_C * self.area_cm2 * outward
            prompt = ELEMENTARY_CHARGE_C * self.area_cm2 * self.config.depletion_width_cm * self.generation(t_s, dose_rate, exposure_s)
            parts = {"total": prompt + delayed, "prompt": prompt, "delayed": delayed}
        return parts if keep_graph else {key: value.detach() for key, value in parts.items()}

    def forward(self, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor) -> Tensor:
        return self.current(t_s, features, dose_rate, exposure_s)["total"]
