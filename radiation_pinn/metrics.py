"""Metrics on the frozen prediction grid; no alignment or amplitude fitting."""
from __future__ import annotations
import numpy as np


def waveform_metrics(time_s, measured, predicted, *, peak_timing_valid=False):
    t, y, p = (np.asarray(a, dtype=np.float64).reshape(-1) for a in (time_s, measured, predicted))
    if not (len(t) == len(y) == len(p)) or len(t) < 2:
        raise ValueError("Metrics need at least two paired time/measurement/prediction samples")
    if not all(np.isfinite(a).all() for a in (t, y, p)) or np.any(np.diff(t) <= 0):
        raise ValueError("Metrics require finite arrays and strictly increasing physical times")
    error = p-y
    rmse = float(np.sqrt(np.mean(error**2)))
    span = float(np.ptp(y))
    threshold = max(1e-12, float(np.max(np.abs(y)))*1e-12)
    qy, qp = float(np.trapezoid(y, t)), float(np.trapezoid(p, t))
    peak_y, peak_p = float(np.max(np.abs(y))), float(np.max(np.abs(p)))
    return {
        "mae_A": float(np.mean(np.abs(error))),
        "rmse_A": rmse,
        "nrmse_range": rmse/span if span > threshold else None,
        "nrmse_denominator_A": span,
        "nrmse_defined": span > threshold,
        "peak_magnitude_error_A": abs(peak_p-peak_y),
        "peak_magnitude_signed_error_A": peak_p-peak_y,
        "measured_peak_magnitude_A": peak_y,
        "predicted_peak_magnitude_A": peak_p,
        "charge_error_C": abs(qp-qy),
        "signed_charge_error_C": qp-qy,
        "measured_charge_C": qy,
        "predicted_charge_C": qp,
        "peak_time_error_s": float(abs(t[np.argmax(np.abs(p))]-t[np.argmax(np.abs(y))])) if peak_timing_valid else None,
        "peak_timing_valid": bool(peak_timing_valid),
        "samples": int(len(t)), "window_start_s": float(t[0]), "window_end_s": float(t[-1]),
    }


def aggregate_metrics(folds):
    result = {}
    for model in ("pinn", "baseline"):
        result[model] = {}
        keys = sorted(set().union(*(f[model] for f in folds))) if folds else []
        for key in keys:
            if not (key.endswith('_A') or key.endswith('_C') or key in ('nrmse_range', 'peak_time_error_s')):
                continue
            values = [f[model][key] for f in folds if f[model].get(key) is not None]
            if values:
                a = np.asarray(values, dtype=float)
                result[model][key] = dict(mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()), max=float(a.max()), count=len(values))
    return result
