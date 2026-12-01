"""Immutable, serialized radiation input with differentiable PWL evaluation.

Times in saved profiles start at zero internally. Query times use the original
physical detector axis: display_time = internal_time + time_origin_s. The
profile is an independent experimental input, never a fitted diode response.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True, init=False)
class RadiationProfile:
    """Fixed PCD fractions; immutable tuples avoid shared mutable tensor state.

    ``fraction(t)`` is dimensionless. ``cumulative(t)`` is its exact time
    integral in seconds from the profile origin, and saturates after the end.
    PWL time derivatives exist within each segment; knot derivatives use the
    right segment. ADE requires a first time derivative, not a second one.
    """
    _times: tuple[float, ...]
    _fractions: tuple[float, ...]
    _integrals: tuple[float, ...]
    _audit_json: str
    origin_s: float

    def __init__(self, time_s, fraction, time_origin_s=0., audit=None):
        try:
            times = tuple(float(v) for v in time_s)
            fractions = tuple(float(v) for v in fraction)
            origin = float(time_origin_s)
        except (TypeError, ValueError) as exc:
            raise ValueError('Radiation profile times and fractions must be one-dimensional numbers') from exc
        if (len(times) < 2 or len(fractions) != len(times)
                or not all(math.isfinite(v) for v in (*times, *fractions, origin))
                or times[0] != 0. or any(b <= a for a, b in zip(times, times[1:]))
                or any(v < 0. or v > 1. for v in fractions)):
            raise ValueError('Require increasing profile times from zero and finite fractions in [0, 1]')
        if fractions[0] != 0. or fractions[-1] != 0.:
            raise ValueError('Radiation profile endpoints must be zero to avoid artificial source jumps')
        if not isinstance(audit, (dict, type(None))):
            raise ValueError('Radiation profile audit must be a JSON object')
        audit_json = json.dumps(audit or {}, sort_keys=True, allow_nan=False)
        integrals = [0.]
        for left, right, a, b in zip(times, times[1:], fractions, fractions[1:]):
            integrals.append(integrals[-1]+(right-left)*(a+b)/2)
        object.__setattr__(self, '_times', times)
        object.__setattr__(self, '_fractions', fractions)
        object.__setattr__(self, '_integrals', tuple(integrals))
        object.__setattr__(self, '_audit_json', audit_json)
        object.__setattr__(self, 'origin_s', origin)

    @property
    def end_s(self) -> float:
        return self.origin_s+self._times[-1]

    @property
    def duration_s(self) -> float:
        return self._times[-1]

    @property
    def total_integral_s(self) -> float:
        return self._integrals[-1]

    @property
    def audit(self) -> dict[str, Any]:
        # Return a new object so callers cannot mutate this profile's provenance.
        return json.loads(self._audit_json)

    def _segment(self, time_s: Tensor):
        if not isinstance(time_s, Tensor) or not time_s.is_floating_point():
            raise TypeError('Profile evaluation requires a floating Torch time tensor')
        times = torch.tensor(self._times, dtype=time_s.dtype, device=time_s.device)
        fractions = torch.tensor(self._fractions, dtype=time_s.dtype, device=time_s.device)
        query = time_s-self.origin_s
        # searchsorted selects a segment; the interpolation below retains the
        # gradient through query time. The profile knots themselves are fixed.
        index = (torch.searchsorted(times, query.contiguous(), right=True)-1).clamp(0, len(times)-2)
        elapsed = query-times[index]
        slope = (fractions[index+1]-fractions[index])/(times[index+1]-times[index])
        return query, index, elapsed, fractions[index], slope

    def fraction(self, time_s: Tensor) -> Tensor:
        query, _, elapsed, left, slope = self._segment(time_s)
        values = left+slope*elapsed
        inside = (query > 0.) & (query < self.duration_s)
        return torch.where(inside, values, torch.zeros_like(time_s))

    def cumulative(self, time_s: Tensor) -> Tensor:
        query, index, elapsed, left, slope = self._segment(time_s)
        integrals = torch.tensor(self._integrals, dtype=time_s.dtype, device=time_s.device)
        values = integrals[index]+left*elapsed+.5*slope*elapsed.square()
        return torch.where(query <= 0., torch.zeros_like(time_s),
                           torch.where(query >= self.duration_s,
                                       torch.full_like(time_s, self.total_integral_s), values))

    def to_dict(self) -> dict[str, Any]:
        return {'schema_version': 1, 'kind': 'independent_pcd_pwl',
                'time_s': list(self._times), 'fraction': list(self._fractions),
                'time_origin_s': self.origin_s, 'audit': self.audit}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> 'RadiationProfile':
        if not isinstance(values, dict):
            raise ValueError('Radiation profile snapshot must be an object')
        if values.get('schema_version', 1) != 1 or values.get('kind', 'independent_pcd_pwl') != 'independent_pcd_pwl':
            raise ValueError('Unsupported radiation profile snapshot')
        return cls(values['time_s'], values['fraction'], values['time_origin_s'], values.get('audit'))
