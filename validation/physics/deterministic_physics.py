"""Solve the PINN's carrier conservation law without a neural network.

Units: cm, s, pairs/cm^3, A. A conservative finite-volume spatial grid and
SciPy BDF solve u_t = -F_x - R + G, F = -D(u)*u_x + v(u)*u.
The two absorbing surfaces collect carriers. No response data enter this file.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from radiation_pinn.physics import ELEMENTARY_CHARGE_C, ModelConfig


@dataclass(frozen=True)
class SolverConfig:
    cells: int = 80
    rtol: float = 1e-7
    atol: float = 1e-10
    pulse: str = "rectangular"

    def __post_init__(self):
        if isinstance(self.cells, bool) or not isinstance(self.cells, int) or self.cells < 8:
            raise ValueError("Use at least eight finite-volume cells")
        if not np.isfinite([self.rtol, self.atol]).all() or min(self.rtol, self.atol) <= 0:
            raise ValueError("Solver tolerances must be positive and finite")
        if self.pulse not in ("rectangular", "pinn"):
            raise ValueError("Pulse must be rectangular or pinn (original rounded edges)")


def _radiation_profile(values):
    """Validate an independent normalized PWL input starting at the trigger."""
    time, fraction = (np.asarray(v, dtype=float) for v in values)
    if (time.ndim != 1 or len(time) < 2 or fraction.shape != time.shape
            or not np.isfinite(time).all() or not np.isfinite(fraction).all()
            or time[0] != 0 or np.any(np.diff(time) <= 0)
            or np.any((fraction < 0) | (fraction > 1))):
        raise ValueError("Radiation profile needs increasing time from zero and fractions in [0, 1]")
    return time.copy(), fraction.copy()


def _profile_integral(time, fraction, end):
    """Exact integral of the prescribed PWL fraction through a requested time."""
    stop = min(max(0., end), float(time[-1]))
    if stop == 0:
        return 0.
    keep = time < stop
    knots = np.r_[time[keep], stop]
    values = np.r_[fraction[keep], np.interp(stop, time, fraction)]
    return float(np.sum(np.diff(knots)*(values[:-1]+values[1:])/2))


class CarrierSolver:
    def __init__(self, model=None, solver=None):
        self.model = model or ModelConfig()
        self.solver = solver or SolverConfig()

    def coefficients(self, excess):
        """Independent NumPy implementation of the existing ADE coefficients."""
        c = self.model
        u = np.asarray(excess, dtype=float)
        n0, p0 = c.majority_n_cm3, c.intrinsic_cm3**2 / c.majority_n_cm3
        n, p = n0 + u, p0 + u
        dn, dp = c.diffusion_n_cm2_s, c.diffusion_p_cm2_s
        diffusion = dn * dp * (n + p) / (dn*n + dp*p)
        mn, mp = dn/c.thermal_voltage_V, dp/c.thermal_voltage_V
        velocity = mn*mp*(n0-p0)/(mn*n+mp*p)*c.electric_field_V_cm
        srh = u*(n0+p0+u)/(c.srh_tau_p_s*(n+c.intrinsic_cm3)
                              + c.srh_tau_n_s*(p+c.intrinsic_cm3))
        auger = (c.auger_n_cm6_s*n+c.auger_p_cm6_s*p)*(n0+p0+u)*u
        return diffusion, velocity, srh+auger

    def diffusion_primitive(self, excess):
        """Integral of D(u) du; its face differences conserve nonlinear flux."""
        c = self.model
        n0, p0 = c.majority_n_cm3, c.intrinsic_cm3**2/c.majority_n_cm3
        dn, dp = c.diffusion_n_cm2_s, c.diffusion_p_cm2_s
        a, b = dn*n0+dp*p0, dn+dp
        limit = 2*dn*dp/b
        coefficient = dn*dp*((n0+p0)-2*a/b)/b
        u = np.asarray(excess, dtype=float)
        return limit*u + coefficient*np.log1p(b*u/a)

    def pulse_fraction(self, time, exposure):
        t = np.asarray(time, dtype=float)
        inside = (t > 0) & (t < exposure)
        if self.solver.pulse == "rectangular":
            return inside.astype(float)
        edge = min(self.model.pulse_edge_s, exposure/4)
        left, right = np.clip(t/edge, 0, 1), np.clip((exposure-t)/edge, 0, 1)
        return inside * left**2*(3-2*left) * right**2*(3-2*right)

    def _faces(self, density):
        dx = self.model.length_cm/self.solver.cells
        primitive = self.diffusion_primitive(density)
        flux = np.empty(len(density)+1)
        flux[0], flux[-1] = -primitive[0]/(dx/2), primitive[-1]/(dx/2)
        flux[1:-1] = -np.diff(primitive)/dx
        if self.model.electric_field_V_cm:
            velocity = self.coefficients((density[:-1]+density[1:])/2)[1]
            flux[1:-1] += velocity*np.where(velocity >= 0, density[:-1], density[1:])
        return flux

    def solve(self, time_s, *, dose_rate_rad_s, exposure_s, area_cm2, current_sign=-1.,
              radiation_profile=None):
        """Predict current; conditions/grid only, with zero pre-trigger state.

        Area and source direction are explicit inputs, never inferred here.
        Two extra ODE states integrate collected and recombined carriers to
        verify the generation = storage + collection + recombination balance.
        Optional radiation_profile=(times, fractions) supplies independently
        measured radiation, not diode response. Its support overrides the
        rectangular/rounded forcing duration; exposure remains the known FWHM
        controlling numerical step size. Outside the profile, generation is zero.
        """
        t = np.asarray(time_s, dtype=float)
        parameters = [dose_rate_rad_s, exposure_s, area_cm2]
        if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
                or np.any(np.diff(t) <= 0)):
            raise ValueError("Time must be finite, sorted and distinct")
        if (not np.isfinite(parameters).all() or dose_rate_rad_s < 0
                or exposure_s <= 0 or area_cm2 <= 0 or current_sign not in (-1., 1.)):
            raise ValueError("Invalid known source conditions, area or direction")
        c, n = self.model, self.solver.cells
        scale, ts, dx = c.carrier_scale_cm3, c.time_scale_s, c.length_cm/n
        generation = c.generation_per_rad_cm3*dose_rate_rad_s
        profile = None if radiation_profile is None else _radiation_profile(radiation_profile)
        support_end = exposure_s if profile is None else float(profile[0][-1])
        states = np.zeros((n+2, len(t)))
        sparsity = lil_matrix((n+2, n+2), dtype=int)
        for i in range(n):
            sparsity[i, max(0, i-1):min(n, i+2)] = 1
        sparsity[n:, :n] = 1
        evaluations = 0

        def integrate(start, end, initial, irradiated):
            nonlocal evaluations
            def rhs(tau, y):
                density = np.maximum(y[:n], 0)*scale
                faces = self._faces(density)
                loss = self.coefficients(density)[2]
                # Segmenting exactly at exposure avoids stepping over a jump.
                if profile is None:
                    fraction = (1. if self.solver.pulse == "rectangular" else
                                float(self.pulse_fraction(tau*ts, exposure_s))) if irradiated else 0.
                else:
                    fraction = float(np.interp(tau*ts, *profile, left=0., right=0.)) if irradiated else 0.
                cell_rhs = generation*fraction-loss-np.diff(faces)/dx
                outward = (faces[-1]-faces[0])/c.length_cm
                return ts/scale*np.r_[cell_rhs, outward, np.mean(loss)]
            result = solve_ivp(rhs, (start/ts, end/ts), initial, method="BDF",
                rtol=self.solver.rtol, atol=self.solver.atol,
                max_step=(min(exposure_s/8, c.pulse_edge_s/2)/ts
                          if irradiated else np.inf),
                dense_output=True, jac_sparsity=sparsity.tocsr())
            evaluations += result.nfev
            if not result.success:
                raise RuntimeError(f"Carrier solve failed: {result.message}")
            selected = (t > start) & (t <= end)
            if selected.any():
                states[:, selected] = result.sol(t[selected]/ts)
            return result.y[:, -1]

        end = max(0., float(t[-1]))
        initial = np.zeros(n+2)
        if end > 0 and dose_rate_rad_s > 0:
            initial = integrate(0., min(end, support_end), initial, True)
            if end > support_end:
                initial = integrate(support_end, end, initial, False)
        density = np.maximum(states[:n], 0)*scale
        outward = np.array([self._faces(row)[-1]-self._faces(row)[0]
                            for row in density.T])
        factor = ELEMENTARY_CHARGE_C*area_cm2*current_sign
        if profile is None:
            fraction = self.pulse_fraction(t, exposure_s)
        else:
            fraction = np.interp(t, *profile, left=0., right=0.)
            fraction = fraction*((t > 0.) & (t < support_end))
        prompt = factor*c.depletion_width_cm*generation*fraction
        delayed = factor*outward
        duration = min(end, exposure_s)
        if self.solver.pulse == "pinn":
            # Final audit is exact only once the entire rounded pulse has ended.
            edge = min(c.pulse_edge_s, exposure_s/4)
            duration = exposure_s-edge if end >= exposure_s else None
        if profile is not None:
            duration = _profile_integral(*profile, end)
        generated = None if duration is None else generation*duration/scale
        balance = (None if generated is None or generated == 0 else
                   float(abs(np.mean(initial[:n])+initial[n]+initial[n+1]-generated)/generated))
        return {"time_s": t, "current_a": prompt+delayed,
            "prompt_a": prompt, "delayed_a": delayed,
            "audit": {"solver": "conservative finite volume + SciPy BDF",
                "settings": asdict(self.solver), "rhs_evaluations": evaluations,
                "minimum_normalized_density": float(states[:n].min()),
                "carrier_balance_relative_error": balance,
                "radiation_input": "independent normalized PWL profile" if profile is not None else self.solver.pulse,
                "radiation_support_end_s": float(support_end),
                "generation_integral_fraction_s": None if duration is None else float(duration),
                "area_cm2": float(area_cm2), "current_sign": float(current_sign),
                "tail_time_note": "PINN tail_time_s is an NN envelope, not an extra ADE loss; numerical decay follows transport and recombination."}}
