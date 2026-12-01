"""Deterministic bounded time-grid selection using known inputs only."""
from __future__ import annotations

import numpy as np


def _nearest_indices(time_s: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if not len(targets):
        return np.empty(0, dtype=np.int64)
    right = np.searchsorted(time_s, targets, side="left")
    right = np.clip(right, 0, len(time_s) - 1)
    left = np.maximum(right - 1, 0)
    # A tie chooses the earlier time; no platform-dependent sorting decisions.
    choose_left = np.abs(targets - time_s[left]) <= np.abs(time_s[right] - targets)
    return np.where(choose_left, left, right).astype(np.int64)


# This policy spends a bounded sample budget across the record, the pulse window,
# and the positive-time tail. It is chosen from time and exposure, never from peaks.
def select_time_indices(time_s: np.ndarray, exposure_s: float,
                        max_points: int = 4096) -> np.ndarray:
    """Select <=max_points sorted indices, retaining the full support endpoints.

    Half the budget spans original sample indices uniformly. One quarter samples
    physical time linearly in [-exposure, 5*exposure], clipped to recorded support.
    The remainder samples a logarithmic positive tail from exposure to the last
    recorded time. Targets map to their nearest available recorded timestamps.
    Duplicate choices are collapsed; missing event/tail support is not fabricated.

    This is a fixed resource policy, not fitted preprocessing. It accepts no
    response values. The caller can interpolate frozen predictions back onto all
    original evaluation times; training templates can use the same policy with
    a separately documented smaller budget.
    """
    time = np.asarray(time_s, dtype=np.float64)
    if time.ndim != 1 or len(time) < 2:
        raise ValueError("time_s must be one dimensional with at least two samples")
    if not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        raise ValueError("time_s must contain finite, strictly increasing unique times")
    if isinstance(max_points, (bool, np.bool_)) or not isinstance(max_points, (int, np.integer)) or max_points < 2:
        raise ValueError("max_points must be an integer >= 2 to retain both endpoints")
    if not np.isfinite(exposure_s) or exposure_s <= 0:
        raise ValueError("exposure_s must be finite and positive")
    if len(time) <= max_points:
        return np.arange(len(time), dtype=np.int64)

    uniform_budget = max(2, max_points // 2)
    event_budget = max_points // 4
    tail_budget = max_points - uniform_budget - event_budget
    uniform = np.rint(np.linspace(0, len(time) - 1, uniform_budget)).astype(np.int64)

    event_lo = max(time[0], -float(exposure_s))
    event_hi = min(time[-1], 5.0 * float(exposure_s))
    if event_budget and event_lo <= event_hi:
        targets = np.linspace(event_lo, event_hi, event_budget)
        # Include trigger and irradiation end when budget allows, inside the
        # allocated event budget. Their nearest samples may legitimately coincide.
        if event_budget >= 4:
            for known_time in (0.0, float(exposure_s)):
                if event_lo <= known_time <= event_hi:
                    targets[np.argmin(np.abs(targets - known_time))] = known_time
        event = _nearest_indices(time, targets)
    else:
        event = np.empty(0, dtype=np.int64)

    if tail_budget and time[-1] >= exposure_s:
        tail_start = max(float(exposure_s), float(time[0]))
        tail = _nearest_indices(time, np.geomspace(tail_start, time[-1], tail_budget))
    else:
        tail = np.empty(0, dtype=np.int64)
    # np.unique both removes duplicate nearest-neighbor choices and returns sorted
    # indices, which keeps later interpolation and plotting deterministic.
    indices = np.unique(np.concatenate((uniform, event, tail)))
    # The three budgets sum to max_points and uniform includes both endpoints.
    return indices.astype(np.int64)
