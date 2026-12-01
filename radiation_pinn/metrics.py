"""Metrics on the frozen prediction grid; no alignment or amplitude fitting."""
from __future__ import annotations
import numpy as np


# Fixed reporting choices, never fitted to a held-out waveform. The window is
# for the initial pulse/ringing, not the entire possibly millisecond record.
PULSE_WINDOW_S = (-0.2e-6, 2.0e-6)
DERIVATIVE_BIN_S = 10e-9
DERIVATIVE_FLAT_FRACTION = 0.01
FWHM_MIN_INTERVALS = 4


def _paired_arrays(time_s, measured, predicted):
    t, y, p = (np.asarray(a, dtype=np.float64).reshape(-1)
               for a in (time_s, measured, predicted))
    if not (len(t) == len(y) == len(p)) or len(t) < 2:
        raise ValueError("Metrics need at least two paired time/measurement/prediction samples")
    if not all(np.isfinite(a).all() for a in (t, y, p)) or np.any(np.diff(t) <= 0):
        raise ValueError("Metrics require finite arrays and strictly increasing physical times")
    return t, y, p


def _pulse_descriptor(t, values, lower, upper):
    """Measure one contiguous dominant lobe relative to its pretrigger median.

    This baseline is a post-freeze descriptor ONLY; it does not change raw
    voltage errors or any predicted/exported signal. Negative pulses work too.
    """
    result = {"status": "unavailable", "baseline": None, "peak_excursion": None,
              "polarity": None, "width_s": None, "left_s": None,
              "right_s": None, "midpoint_s": None, "native_gap_s": None}
    before = values[t < 0]
    if len(before) < 3:
        result["status"] = "insufficient_pretrigger_baseline"
        return result
    baseline = float(np.median(before))
    result["baseline"] = baseline
    if upper <= lower:
        result["status"] = "no_pulse_window_support"
        return result
    inside = (t > lower) & (t < upper)
    window_t = np.r_[lower, t[inside], upper]
    excursion = np.interp(window_t, t, values) - baseline
    peak = int(np.argmax(np.abs(excursion)))
    magnitude = float(abs(excursion[peak]))
    result["peak_excursion"] = magnitude
    floor = max(1e-12, float(np.max(np.abs(values))) * 1e-12)
    noise = 1.4826 * float(np.median(np.abs(before - baseline)))
    if magnitude <= floor:
        result["status"] = "flat_or_missing_pulse"
        return result
    if magnitude <= 6 * noise:
        result["status"] = "no_pulse_above_baseline_noise"
        return result
    polarity = 1 if excursion[peak] > 0 else -1
    result["polarity"] = polarity
    signed, half = polarity * excursion, magnitude / 2
    # Adjacent crossings define the dominant lobe, not an entire ringing train.
    left, right = peak, peak
    while left > 0 and signed[left] > half:
        left -= 1
    while right < len(signed) - 1 and signed[right] > half:
        right += 1
    lm, rm = signed[left] > half, signed[right] > half
    if lm or rm:
        result["status"] = ("both_half_height_crossings_censored" if lm and rm else
                            "left_half_height_crossing_censored" if lm else
                            "right_half_height_crossing_censored")
        return result

    def crossing(i, j):
        if signed[i] == half:
            return float(window_t[i])
        return float(window_t[i] + (half - signed[i]) *
                     (window_t[j] - window_t[i]) / (signed[j] - signed[i]))

    a, b = crossing(left, left + 1), crossing(right, right - 1)
    # A single sampled spike can have interpolated half-height crossings but
    # no resolved physical width. Require four native intervals across FWHM;
    # interpolating a coarsely resampled record cannot manufacture resolution.
    gaps = np.diff(t)[(t[:-1] < b) & (t[1:] > a)]
    result["native_gap_s"] = float(np.max(gaps))
    if result["native_gap_s"] * FWHM_MIN_INTERVALS > (b-a) * (1 + 1e-8):
        result["status"] = "insufficient_half_height_resolution"
        return result
    result.update(status="ok", left_s=a, right_s=b, width_s=b-a, midpoint_s=(a+b)/2)
    return result


def _bin_average(t, values, edges):
    """Exact bin means of a piecewise-linear waveform; no fine-grid invention."""
    dt = np.diff(t)
    slopes = np.diff(values) / dt
    integral = np.r_[0., np.cumsum(dt * (values[:-1] + values[1:]) / 2)]
    i = np.clip(np.searchsorted(t, edges, side="right") - 1, 0, len(t)-2)
    offset = edges - t[i]
    at_edges = integral[i] + values[i] * offset + .5 * slopes[i] * offset**2
    return np.diff(at_edges) / np.diff(edges)


def pulse_metrics(time_s, measured, predicted, *, peak_timing_valid=False,
                  window_s=PULSE_WINDOW_S, derivative_bin_s=DERIVATIVE_BIN_S,
                  derivative_flat_fraction=DERIVATIVE_FLAT_FRACTION):
    """Post-freeze pulse descriptors and slope errors, for either A or V.

    FWHM is a width, NOT phase: a shifted identical pulse has zero width error.
    The two half-height crossings' midpoint gives a separate timing diagnostic.
    Positive signed offset means the prediction is later. Trusted absolute
    timing error requires a verified independent trigger.

    Slope comparison uses complete, trigger-anchored 10 ns average bins in
    [-0.2, 2] us, clipped to recorded support. Derivative NRMSE divides by the
    measured derivative RMS. Both traces use a flat-slope threshold of 1% of
    the measured in-window binned range per bin: a fixed scoring definition,
    never a signal rescaling or a fitted smoothing choice. Direction error is
    the mean error rate over the measured decreasing/flat/increasing classes
    that occur, so many flat samples cannot dominate. Errors are lower-better.

    A width needs at least four native intervals across its FWHM; coarser
    observations cannot establish it merely by interpolating crossings.
    Missing/censored/flat pulse widths and timings are null with explicit
    status. A flat prediction still gets a slope error against a nonflat target.
    Scalar fields without A/V suffix use the input signal's units; derivatives
    labelled per_s use input units/second. Predictions are never changed here.
    """
    t, y, p = _paired_arrays(time_s, measured, predicted)
    if (len(window_s) != 2 or not np.isfinite(window_s).all() or
            window_s[0] >= window_s[1] or not np.isfinite(derivative_bin_s) or
            derivative_bin_s <= 0 or not np.isfinite(derivative_flat_fraction) or
            not 0 < derivative_flat_fraction < 1):
        raise ValueError("Pulse window, derivative bin, and flat fraction must be finite and valid")
    lower, upper = max(float(t[0]), window_s[0]), min(float(t[-1]), window_s[1])
    ym, pm = [_pulse_descriptor(t, values, lower, upper) for values in (y, p)]
    result = {
        "pulse_window_start_s": float(lower), "pulse_window_end_s": float(upper),
        "pulse_window_requested_start_s": float(window_s[0]),
        "pulse_window_requested_end_s": float(window_s[1]),
        "pulse_baseline_method": "Each trace's own pretrigger median, descriptive only; raw waveform metrics unchanged",
        "pulse_definition": "Dominant absolute excursion; contiguous half-height lobe; detection > 6 pretrigger MAD sigma",
        "fwhm_min_native_intervals": FWHM_MIN_INTERVALS,
        "fwhm_status": "ok" if ym["status"] == pm["status"] == "ok" else
                       f"measured:{ym['status']};predicted:{pm['status']}",
        "fwhm_width_error_s": None, "fwhm_relative_error": None,
        "half_height_midpoint_offset_s": None, "half_height_midpoint_error_s": None,
        "half_height_timing_valid": bool(peak_timing_valid), "pulse_polarity_match": None,
        "derivative_status": "insufficient_window_support",
        "derivative_bin_s": float(derivative_bin_s),
        "derivative_flat_fraction": float(derivative_flat_fraction),
        "derivative_flat_tolerance_per_s": None, "derivative_rmse_per_s": None,
        "derivative_nrmse": None, "derivative_direction_error": None,
        "derivative_direction_agreement": None, "derivative_decreasing_samples": 0,
        "derivative_flat_samples": 0, "derivative_increasing_samples": 0,
        "derivative_samples": 0, "derivative_native_max_gap_s": None,
        "derivative_resolution_caveat": None,
    }
    for name, desc in (("measured", ym), ("predicted", pm)):
        result.update({f"{name}_pulse_status": desc["status"],
                       f"{name}_pulse_baseline": desc["baseline"],
                       f"{name}_pulse_peak_excursion": desc["peak_excursion"],
                       f"{name}_pulse_polarity": desc["polarity"],
                       f"{name}_fwhm_native_max_gap_s": desc["native_gap_s"],
                       f"{name}_fwhm_s": desc["width_s"],
                       f"{name}_half_height_left_s": desc["left_s"],
                       f"{name}_half_height_right_s": desc["right_s"]})
    if ym["polarity"] is not None and pm["polarity"] is not None:
        result["pulse_polarity_match"] = bool(ym["polarity"] == pm["polarity"])
    if result["fwhm_status"] == "ok":
        error, offset = abs(pm["width_s"] - ym["width_s"]), pm["midpoint_s"] - ym["midpoint_s"]
        result.update(fwhm_width_error_s=float(error), fwhm_relative_error=float(error / ym["width_s"]),
                      half_height_midpoint_offset_s=float(offset),
                      half_height_midpoint_error_s=float(abs(offset)) if peak_timing_valid else None)
    first, last = int(np.ceil(lower / derivative_bin_s)), int(np.floor(upper / derivative_bin_s))
    if last - first < 3:
        return result
    edges = np.arange(first, last+1, dtype=float) * derivative_bin_s
    gaps = np.diff(t)[(t[:-1] < edges[-1]) & (t[1:] > edges[0])]
    maximum_gap = float(np.max(gaps))
    result["derivative_native_max_gap_s"] = maximum_gap
    if maximum_gap > derivative_bin_s * (1 + 1e-8):
        result["derivative_status"] = "native_time_grid_too_coarse_or_gapped"
        result["derivative_resolution_caveat"] = "Native gap exceeds one derivative bin; no interpolated fine-resolution score reported"
        return result
    yb, pb = (_bin_average(t, values, edges) for values in (y, p))
    dy, dp = np.diff(yb) / derivative_bin_s, np.diff(pb) / derivative_bin_s
    reference_range = float(np.ptp(yb))
    floor = max(1e-12, float(np.max(np.abs(yb))) * 1e-12)
    result["derivative_samples"] = int(len(dy))
    if reference_range <= floor:
        result["derivative_status"] = "flat_measured_reference"
        return result
    denominator = float(np.sqrt(np.mean(dy**2)))
    tolerance = derivative_flat_fraction * reference_range / derivative_bin_s
    error = float(np.sqrt(np.mean((dp-dy)**2)))
    ysign = np.where(np.abs(dy) <= tolerance, 0, np.sign(dy)).astype(int)
    psign = np.where(np.abs(dp) <= tolerance, 0, np.sign(dp)).astype(int)
    class_errors = []
    for label, name in ((-1, "decreasing"), (0, "flat"), (1, "increasing")):
        mask = ysign == label
        result[f"derivative_{name}_samples"] = int(mask.sum())
        if mask.any():
            class_errors.append(float(np.mean(psign[mask] != label)))
    result.update(derivative_status="ok", derivative_flat_tolerance_per_s=float(tolerance),
                  derivative_rmse_per_s=error, derivative_nrmse=error / denominator,
                  derivative_direction_error=float(np.mean(class_errors)),
                  derivative_direction_agreement=float(np.mean(ysign == psign)))
    return result


# This function compares paired samples on a fixed physical time grid. RMSE and
# MAE are in the signal's units; the range-normalized score is dimensionless.
def waveform_metrics(time_s, measured, predicted, *, peak_timing_valid=False):
    t, y, p = _paired_arrays(time_s, measured, predicted)
    # Prediction minus measurement gives the signed residual; absolute metrics
    # summarize its size while the integral terms summarize total waveform area.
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
        **pulse_metrics(t, y, p, peak_timing_valid=peak_timing_valid),
    }


# Aggregation is descriptive: it reports mean/median/min/max over available folds
# and does not choose a better epoch, hyperparameter, or model.
def aggregate_metrics(folds):
    result = {}
    for model in ("pinn", "baseline"):
        result[model] = {}
        keys = sorted(set().union(*(f[model] for f in folds))) if folds else []
        for key in keys:
            if not (key.endswith('_A') or key.endswith('_C') or key in (
                    'nrmse_range', 'peak_time_error_s', 'fwhm_width_error_s',
                    'fwhm_relative_error', 'half_height_midpoint_error_s',
                    'half_height_midpoint_offset_s', 'derivative_nrmse',
                    'derivative_direction_error')):
                continue
            values = [f[model][key] for f in folds if f[model].get(key) is not None]
            if values:
                a = np.asarray(values, dtype=float)
                result[model][key] = dict(mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()), max=float(a.max()), count=len(values))
    return result
