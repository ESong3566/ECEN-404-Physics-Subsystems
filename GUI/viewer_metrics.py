"""Small post-freeze voltage metrics used by the results viewer.

Errors use the actual paired measurement samples, without changing either
trace. Window bounds are fixed reporting settings, never selected from a pulse.
"""
from __future__ import annotations

import numpy as np


ONSET_FRACTION = 0.1
ONSET_MIN_INTERVALS = 3
PHASE_DEFINITION = (
    "Predicted minus measured leading 10%-of-peak excursion crossing, in ns. "
    "Each trace uses its own pretrigger median; the contiguous dominant lobe "
    "must exceed six pretrigger MAD noise sigmas and have a resolved rise. "
    "This is an observed onset lag, not a fitted alignment or FWHM width."
)


def _onset(time, values, selected):
    """Describe the dominant lobe; do not alter the raw-voltage error arrays."""
    before = values[time < 0]
    if len(before) < 3:
        return None, "insufficient_pretrigger_baseline"
    baseline = float(np.median(before))
    noise = 1.4826 * float(np.median(np.abs(before - baseline)))
    t, excursion = time[selected], np.abs(values[selected] - baseline)
    peak = int(np.argmax(excursion))
    magnitude = float(excursion[peak])
    floor = max(1e-12, float(np.max(np.abs(values))) * 1e-12)
    if magnitude <= floor:
        return None, "flat_or_missing_pulse"
    if magnitude <= 6 * noise:
        return None, "no_pulse_above_baseline_noise"
    threshold = magnitude * ONSET_FRACTION
    left = peak
    while left > 0 and excursion[left] >= threshold:
        left -= 1
    if excursion[left] >= threshold:
        return None, "onset_before_window_or_record"
    crossing = float(t[left] + (threshold - excursion[left]) *
                     (t[left + 1] - t[left]) /
                     (excursion[left + 1] - excursion[left]))
    # A sampled spike has an interpolated crossing but no resolved onset.
    # Require three native intervals across the rise; fine interpolation must
    # not manufacture timing precision from a coarse or gapped acquisition.
    rise = float(t[peak] - crossing)
    largest_gap = float(np.max(np.diff(t[left:peak + 1])))
    if rise <= 0 or largest_gap * ONSET_MIN_INTERVALS > rise * (1 + 1e-8):
        return None, "insufficient_onset_resolution"
    return crossing, "ok"


def waveform_metrics(time_s, measured_v, predicted_v, *, window_s=None,
                     trigger_verified=False):
    """Return JSON-safe GUI scores on already aligned physical timestamps.

    NRMSE (%) = 100 RMSE / measured peak-to-peak range. Peak and RMS magnitude
    errors (%) divide the absolute magnitude difference by the corresponding
    measured magnitude. R² = 1 - SSE/SST and can be negative. Raw voltages,
    including DC offsets, are used for all four scores. RMS is sample RMS,
    matching the sample-based waveform RMSE; no resampling or time weighting.

    ``window_s=None`` scores the full record. Otherwise only native timestamps
    inside the inclusive, fixed bounds are scored, without synthetic endpoints.
    Phase is a signed descriptive onset lag: positive means predicted later.
    An unverified trigger retains that descriptor with an explicit caveat; it
    cannot establish calibrated physical delay. Pretrigger data outside the
    score window are used only for each trace's descriptive onset baseline.

    Undefined denominators, insufficient samples and nonfinite observations
    produce null values with statuses rather than apparent perfect scores.
    Unequal lengths and invalid time order/window bounds raise ValueError.
    FLOPs are provenance/cost data and deliberately do not enter this function.
    """
    t, y, p = [np.asarray(a, dtype=np.float64).reshape(-1)
               for a in (time_s, measured_v, predicted_v)]
    if not (len(t) == len(y) == len(p)):
        raise ValueError("Metrics require paired time, measurement and prediction lengths")
    if window_s is not None:
        bounds = np.asarray(window_s, dtype=float).reshape(-1)
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError("Metric window must contain two finite increasing bounds")
        window = [float(bounds[0]), float(bounds[1])]
    else:
        window = [float(t[0]), float(t[-1])] if len(t) and np.isfinite(t).all() else None
    result = {
        "nrmse_pct": None, "r2": None, "peak_error_pct": None,
        "rms_error_pct": None, "phase_lag_ns": None,
        "phase_status": "insufficient_window_samples", "samples": 0,
        "window_s": window, "status": "insufficient_window_samples",
        "metric_status": {}, "phase_definition": PHASE_DEFINITION,
        "trigger_verified": bool(trigger_verified),
        "phase_caveat": None if trigger_verified else
                        "Trigger/reference is unverified; onset lag is descriptive only.",
    }
    if not all(np.isfinite(a).all() for a in (t, y, p)):
        result.update(status="nonfinite_samples", phase_status="nonfinite_samples")
        return result
    if np.any(np.diff(t) <= 0):
        raise ValueError("Metric timestamps must be strictly increasing")
    selected = np.ones(len(t), dtype=bool) if window_s is None else (
        (t >= window[0]) & (t <= window[1]))
    result["samples"] = int(np.sum(selected))
    if result["samples"] < 2:
        return result

    ym, pm = y[selected], p[selected]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        residual = pm - ym
        mse = float(np.mean(residual ** 2))
        span = float(np.ptp(ym))
        peak_y, peak_p = float(np.max(np.abs(ym))), float(np.max(np.abs(pm)))
        rms_y, rms_p = float(np.sqrt(np.mean(ym ** 2))), float(np.sqrt(np.mean(pm ** 2)))
        variance = float(np.mean((ym - np.mean(ym)) ** 2))
        floor = max(1e-12, peak_y * 1e-12)
        scores = {
            "nrmse_pct": (100 * np.sqrt(mse) / span if span > floor else None,
                          "flat_measured_reference"),
            "r2": (1 - mse / variance if variance > floor ** 2 else None,
                   "constant_measured_reference"),
            "peak_error_pct": (100 * abs(peak_p - peak_y) / peak_y if peak_y > floor else None,
                               "zero_measured_peak"),
            "rms_error_pct": (100 * abs(rms_p - rms_y) / rms_y if rms_y > floor else None,
                              "zero_measured_rms"),
        }
    for key, (value, missing) in scores.items():
        finite = value is not None and np.isfinite(value)
        result[key] = float(value) if finite else None
        result["metric_status"][key] = "ok" if finite else (
            missing if value is None else "nonfinite_result")
    result["status"] = "ok"
    measured_onset, measured_status = _onset(t, y, selected)
    predicted_onset, predicted_status = _onset(t, p, selected)
    if measured_status == predicted_status == "ok":
        result["phase_lag_ns"] = float((predicted_onset - measured_onset) * 1e9)
        result["phase_status"] = "ok" if trigger_verified else "descriptive_unverified_trigger"
    else:
        result["phase_status"] = f"measured:{measured_status};predicted:{predicted_status}"
    return result
