"""Bound presentation arrays only; never use this selection for fitting or scores.

Large raw recordings are scored on every actual finite measurement timestamp.
Only their plotted/exported display curves use this response-independent policy.
Ordinary <=12,000-point curves retain their existing samples unchanged.
"""
from __future__ import annotations

import numpy as np


DISPLAY_RULE = {
    "version": 1,
    "apply_above_points": 12000,
    "maximum_display_points": 6000,
    "fixed_pulse_window_s": [-0.2e-6, 2e-6],
    "maximum_pulse_points": 4500,
    "selection": "Time only: pulse points, uniform outside-record indices and logarithmic positive tail; endpoints retained.",
    "score_grid": "All actual finite supported measurement timestamps, before display selection.",
}


def display_indices(time_s):
    """Return sorted native indices with a dense fixed pulse view and long tail.

    All pulse timestamps survive when <=4,500. Denser pulse windows use uniform
    native indices within that fixed window. Half the remaining budget samples
    outside-window indices uniformly; half follows logarithmic positive tail
    times. No response values, peak detection, alignment or synthesis is used.
    """
    time = np.asarray(time_s, dtype=np.float64)
    if time.ndim != 1 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Display times must be finite, one-dimensional and strictly increasing")
    if len(time) <= DISPLAY_RULE["apply_above_points"]:
        return np.arange(len(time), dtype=np.int64)
    maximum = DISPLAY_RULE["maximum_display_points"]
    lo, hi = DISPLAY_RULE["fixed_pulse_window_s"]
    event = np.flatnonzero((time >= lo) & (time <= hi))
    budget = DISPLAY_RULE["maximum_pulse_points"]
    if len(event) > budget:
        event = event[np.rint(np.linspace(0, len(event)-1, budget)).astype(int)]
    anchors = np.unique(np.clip(np.searchsorted(time, [lo, 0., hi]), 0, len(time)-1))
    anchors = np.unique(np.r_[0, len(time)-1, anchors, np.maximum(anchors-1, 0)])
    selected = np.union1d(event, anchors)
    remaining = maximum - len(selected)
    outside = np.flatnonzero((time < lo) | (time > hi))
    uniform_budget = (remaining + 1) // 2
    if len(outside):
        uniform = outside[np.rint(np.linspace(0, len(outside)-1,
                                             min(len(outside), uniform_budget))).astype(int)]
        selected = np.union1d(selected, uniform)
    tail_budget = maximum - len(selected)
    if time[-1] > hi and tail_budget:
        targets = np.geomspace(max(hi, np.nextafter(0., 1.)), time[-1], tail_budget)
        right = np.clip(np.searchsorted(time, targets), 0, len(time)-1)
        left = np.maximum(right-1, 0)
        nearest = np.where(abs(targets-time[left]) <= abs(time[right]-targets), left, right)
        selected = np.union1d(selected, nearest)
    return selected.astype(np.int64)


def display_curve(time_s, values):
    """JSON-ready bounded curve; callers must compute metrics beforehand."""
    time, value = np.asarray(time_s), np.asarray(values)
    if time.ndim != 1 or value.shape != time.shape:
        raise ValueError("Display curve needs matching one-dimensional time and value arrays")
    indices = display_indices(time)
    return {"time_s": time[indices].tolist(), "voltage_v": value[indices].tolist()}
