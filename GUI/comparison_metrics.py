"""Pure post-freeze voltage comparison; no file, model or simulator operations.

The presentation onset policy uses both original native grids. Historical
per-window GUI onset scores remain separately named. Shape descriptors retain
the existing fixed [-0.2, 2] microsecond policy; completed pulses never fall back.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

import numpy as np

from GUI.presentation_metrics import onset_delay
from GUI.viewer_metrics import waveform_metrics as gui_metrics
from radiation_pinn.circuit_evaluation import voltage_metrics
from radiation_pinn.evaluation_metrics import first_pulse_voltage_metrics
from radiation_pinn.metrics import PULSE_WINDOW_S, pulse_metrics
from radiation_pinn.pulse_scoring import select_first_pulse


WAVEFORM_METRICS = (
    "nrmse_pct", "r2", "peak_error_pct", "rms_error_pct", "phase_lag_ns",
    "historical_phase_lag_ns", "rmse_v", "mae_v", "peak_magnitude_error_v",
    "peak_magnitude_signed_error_v", "measured_peak_magnitude_v", "predicted_peak_magnitude_v",
    "area_error_v_s", "signed_area_error_v_s", "measured_area_v_s", "predicted_area_v_s",
    "peak_time_error_s",
)
DESCRIPTOR_METRICS = (
    "fwhm_width_error_s", "fwhm_relative_error", "measured_fwhm_s", "predicted_fwhm_s",
    "half_height_midpoint_offset_s", "half_height_midpoint_error_s",
    "derivative_rmse_per_s", "derivative_nrmse", "derivative_direction_error",
    "derivative_direction_agreement",
)
GROUP_METRICS = {name: WAVEFORM_METRICS for name in ("full_record", "complete_first_pulse", "supported_record")}
GROUP_METRICS["descriptors"] = DESCRIPTOR_METRICS
GROUP_METRICS["first_event"] = WAVEFORM_METRICS
FIRST_EVENT_POLICY_ID = "complete-pulse-or-onset-200ns-v1"
FIRST_EVENT_DURATION_S = 200e-9
_STEP_REASONS = frozenset(("no_completed_recovery_before_duration_cap",
                           "record_ends_before_completed_recovery"))
FIRST_EVENT_POLICY = {
    "id": FIRST_EVENT_POLICY_ID,
    "label": "First response (pulse or step)",
    "step_duration_s": FIRST_EVENT_DURATION_S,
    "step_reasons": sorted(_STEP_REASONS),
    "selection": "Use the unchanged completed-first-pulse window when valid; otherwise only missing recovery permits onset to onset + 200 ns.",
    "support": "Require the entire declared interval in both original records; no clipping or extrapolation.",
    "scope": "Post-training descriptive metric; initial step/transient does not claim completed recovery.",
}
_EXTRA_NAMES = {
    "rmse_V": "rmse_v", "mae_V": "mae_v", "peak_magnitude_error_V": "peak_magnitude_error_v",
    "peak_magnitude_signed_error_V": "peak_magnitude_signed_error_v",
    "measured_peak_magnitude_V": "measured_peak_magnitude_v", "predicted_peak_magnitude_V": "predicted_peak_magnitude_v",
    "area_error_V_s": "area_error_v_s", "signed_area_error_V_s": "signed_area_error_v_s",
    "measured_area_V_s": "measured_area_v_s", "predicted_area_V_s": "predicted_area_v_s",
    "peak_time_error_s": "peak_time_error_s",
}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _unavailable(group, reason, *, window=None, samples=0):
    result = {"status": reason, "window_s": window, "samples": int(samples),
            "metric_status": {key: reason for key in GROUP_METRICS[group]},
            **{key: None for key in GROUP_METRICS[group]}}
    if group == "descriptors":
        result.update(requested_window_s=list(PULSE_WINDOW_S), support_status=reason)
    return result


def _number(group, key, value, missing_reason="unavailable"):
    valid = isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value)
    group[key] = float(value) if valid else None
    group["metric_status"][key] = "ok" if valid else ("nonfinite_result" if value is not None else missing_reason)


def _onset(t, y, pt, pv, verified):
    output = {"phase_lag_ns": None, "phase_status": "insufficient_onset_window_support",
              "measured_onset_s": None, "predicted_onset_s": None,
              "onset_baseline_end_s": -.1e-6, "onset_search_window_s": [-.1e-6, 1e-6],
              "policy": "presentation_native_grid_onset_v1", "trigger_verified": bool(verified),
              "caveat": None if verified else "Unverified trigger: onset lag is descriptive, not calibrated physical delay."}
    if any(np.count_nonzero((grid >= -.1e-6) & (grid <= 1e-6)) < 2 for grid in (t, pt)):
        return output
    try:
        with np.errstate(all="ignore"):
            output.update(onset_delay(t, y, pt, pv))
    except (ArithmeticError, ValueError, IndexError) as error:
        output.update(phase_status="onset_exception:" + type(error).__name__)
        return output
    lag = output["phase_lag_ns"]
    if lag is not None and not np.isfinite(lag):
        output.update(phase_lag_ns=None, phase_status="nonfinite_result")
    elif lag is not None:
        output["detector_status"] = output["phase_status"]
        output["phase_status"] = "ok" if verified else "descriptive_unverified_trigger"
    return output


def _waveform(t, y, paired, onset, verified, *, bounds=None, pulse_result=None):
    """Canonical main scores plus scalar voltage/area errors on selected samples."""
    selected = np.ones(len(t), dtype=bool) if bounds is None else ((t >= bounds[0]) & (t <= bounds[1]))
    count = int(selected.sum())
    window = [float(t[0]), float(t[-1])] if bounds is None and len(t) else bounds
    if count < 2:
        return _unavailable("full_record", "insufficient_window_samples", window=window, samples=count)
    result = _unavailable("full_record", "ok", window=window, samples=count)
    try:
        with np.errstate(all="ignore"):
            canonical = gui_metrics(t, y, paired, window_s=bounds, trigger_verified=verified)
    except (ArithmeticError, ValueError, IndexError) as error:
        canonical = {"status": "metric_exception:" + type(error).__name__}
    result["status"] = canonical["status"]
    for key in ("nrmse_pct", "r2", "peak_error_pct", "rms_error_pct"):
        _number(result, key, canonical.get(key), canonical.get("metric_status", {}).get(key, canonical["status"]))
    if pulse_result is not None:
        # The shared completed-pulse scorer is authoritative for its exact mask.
        _number(result, "nrmse_pct", pulse_result["nrmse_pct"], pulse_result["status"])
    _number(result, "historical_phase_lag_ns", canonical.get("phase_lag_ns"), canonical.get("phase_status", canonical["status"]))
    result["historical_phase_status"] = canonical.get("phase_status", canonical["status"])
    _number(result, "phase_lag_ns", onset["phase_lag_ns"], onset["phase_status"])
    result["phase_status"] = onset["phase_status"]
    result["phase_policy"] = onset["policy"]
    result["trigger_verified"] = bool(verified)
    result["normalizer_v"] = float(np.ptp(y[selected]))
    try:
        with np.errstate(all="ignore"):
            additional = voltage_metrics(t[selected], y[selected], paired[selected], peak_timing_valid=verified)
        for source, target in _EXTRA_NAMES.items():
            reason = "unverified_trigger" if target == "peak_time_error_s" and not verified else "unavailable"
            _number(result, target, additional.get(source), reason)
    except (ArithmeticError, ValueError, IndexError) as error:
        for target in _EXTRA_NAMES.values():
            _number(result, target, None, "metric_exception:" + type(error).__name__)
    return result


def _descriptor_group(t, y, pt, paired, verified):
    bounds = [max(float(t[0]), PULSE_WINDOW_S[0]), min(float(t[-1]), PULSE_WINDOW_S[1])]
    if bounds[1] <= bounds[0]:
        return _unavailable("descriptors", "no_descriptor_window_support", window=bounds)
    if pt[0] > bounds[0] or pt[-1] < bounds[1]:
        return _unavailable("descriptors", "incomplete_descriptor_prediction_support", window=bounds)
    supported = (t >= pt[0]) & (t <= pt[-1])
    # Keep supported pretrigger context for baseline detection. Never extrapolate
    # outside the frozen source, including into the quiet-baseline interval.
    times, measured, predicted = t[supported], y[supported], paired[supported]
    if len(times) < 2:
        return _unavailable("descriptors", "insufficient_supported_samples", window=bounds)
    result = _unavailable("descriptors", "ok", window=bounds,
                          samples=int(np.sum((times >= bounds[0]) & (times <= bounds[1]))))
    try:
        with np.errstate(all="ignore"):
            values = pulse_metrics(times, measured, predicted, peak_timing_valid=verified)
    except (ArithmeticError, ValueError, IndexError) as error:
        return _unavailable("descriptors", "metric_exception:" + type(error).__name__, window=bounds)
    result.update(values)
    for key in DESCRIPTOR_METRICS:
        reason = values["derivative_status"] if key.startswith("derivative_") else values["fwhm_status"]
        if key == "half_height_midpoint_error_s" and not verified:
            reason = "unverified_trigger"
        elif key in ("measured_fwhm_s", "predicted_fwhm_s"):
            reason = values[key.split("_")[0] + "_pulse_status"]
        _number(result, key, values.get(key), reason)
    result["requested_window_s"] = list(PULSE_WINDOW_S)
    result["support_status"] = "complete_measured_descriptor_interval"
    result["resolution_policy"] = "Canonical descriptors on original supported measurement timestamps; prediction interpolated onto that grid."
    result["units"] = {"derivative_rmse_per_s": "V/s", "derivative_nrmse": "ratio",
                       "fwhm_relative_error": "ratio", "derivative_direction_error": "fraction",
                       "derivative_direction_agreement": "fraction"}
    result["direction_note"] = "Direction error is class-balanced; ordinary direction agreement is not its complement."
    return result


def first_event_window(pulse_window):
    """Choose the declared interval from reference-only pulse metadata.

    Duration is measured from onset, including negative onsets. Prediction
    values and prediction support never affect this choice.
    """
    if not isinstance(pulse_window, dict) or not isinstance(pulse_window.get("valid"), (bool, np.bool_)):
        raise ValueError("Pulse window requires an explicit valid flag")
    complete = bool(pulse_window["valid"])
    reason = pulse_window.get("reason") or "no_completed_pulse"
    source = "complete_first_pulse" if complete else "declared_step_fallback" if reason in _STEP_REASONS else "unavailable"
    onset = pulse_window.get("onset_s")
    finite_onset = isinstance(onset, (int, float, np.number)) and not isinstance(onset, (bool, np.bool_)) and np.isfinite(onset)
    end = pulse_window.get("end_s") if complete else float(onset) + FIRST_EVENT_DURATION_S if finite_onset else None
    bounds = [onset, end] if source != "unavailable" and finite_onset else None
    if bounds is not None and (end is None or not np.isfinite(end) or end <= onset):
        raise ValueError("First-response window requires finite increasing endpoints")
    if bounds is None:
        source = "unavailable"
    return _json_safe({"policy_id": FIRST_EVENT_POLICY_ID, "window_source": source,
                       "window_s": bounds, "fallback_reason": None if complete else reason,
                       "status": "ok" if bounds is not None else "missing_reference_onset" if reason in _STEP_REASONS else reason,
                       "label": "Complete first pulse" if complete else "Initial 200 ns step/transient; no completed recovery claimed."})


def _first_event(t, y, pt, pv, window, completed, verified):
    selected = first_event_window(window)
    source = selected["window_source"]
    if source == "complete_first_pulse":
        result = deepcopy(completed)
    elif source == "declared_step_fallback":
        result = score_window(t, y, pt, pv, selected["window_s"], trigger_verified=verified)
    else:
        result = _unavailable("first_event", selected["status"], window=selected["window_s"])
    value = result.get("nrmse_pct")
    scoreable = value is not None and np.isfinite(value)
    result.update(policy_id=FIRST_EVENT_POLICY_ID,
                  window_source=source if scoreable else "unavailable",
                  requested_window_source=source,
                  fallback_reason=selected["fallback_reason"],
                  label=selected["label"])
    return result


def first_event_metrics(time_s, measured_v, prediction_time_s, predicted_v, *, exposure_s,
                        trigger_verified=False, pulse_window=None):
    """Return the first-response group using the same canonical bundle logic."""
    return metric_bundle(time_s, measured_v, prediction_time_s, predicted_v,
                         exposure_s=exposure_s, trigger_verified=trigger_verified,
                         pulse_window=pulse_window)["first_event"]


def metric_bundle(time_s, measured_v, prediction_time_s, predicted_v, *, exposure_s,
                  trigger_verified=False, pulse_window=None):
    """JSON-safe metrics for one verified post-freeze voltage prediction.

    Full record requires all original measured timestamps. Supported record is
    explicitly the overlap, useful for shorter-horizon deterministic models.
    Neither prediction nor measurement is aligned, baseline-subtracted or scaled.
    Nonfinite inputs yield unavailable values; malformed shapes/order raise.
    """
    if not np.isfinite(exposure_s) or exposure_s <= 0:
        raise ValueError("Exposure must be positive and finite")
    arrays = [np.asarray(value, dtype=float) for value in (time_s, measured_v, prediction_time_s, predicted_v)]
    if any(value.ndim != 1 for value in arrays) or len(arrays[0]) != len(arrays[1]) or len(arrays[2]) != len(arrays[3]):
        raise ValueError("Need paired one-dimensional measurement and prediction arrays")
    t, y, original_pt, pv = arrays
    finite = all(np.isfinite(value).all() for value in arrays)
    if finite and any(np.any(np.diff(value) <= 0) for value in (t, original_pt)):
        raise ValueError("Physical time grids must be strictly increasing")
    result = {"schema_version": 1,
              "policy": {"voltage": "Original absolute voltage; equal weight per original measurement sample; no alignment or rescaling",
                         "onset": "presentation_native_grid_onset_v1; quiet baseline before -0.1 us and search -0.1 to 1 us",
                         "historical_phase": "Separate unchanged GUI per-window onset on paired measurement timestamps",
                         "descriptors": "Unchanged canonical fixed [-0.2, 2] us descriptors, clipped only to measured support",
                         "complete_pulse": "Measured completed-first-pulse window after freeze; no fallback",
                         "first_event": deepcopy(FIRST_EVENT_POLICY)},
              "coverage": {}, "pulse_window": deepcopy(pulse_window), "onset": {"phase_lag_ns": None, "phase_status": "unavailable"}}
    if not finite or len(t) < 2 or len(original_pt) < 2:
        reason = "nonfinite_samples" if not finite else "insufficient_samples"
        result["coverage"] = {"status": reason, "full_record": False, "supported_samples": 0}
        result["onset"]["phase_status"] = reason
        result.update({group: _unavailable(group, reason) for group in GROUP_METRICS})
        result["first_event"].update(policy_id=FIRST_EVENT_POLICY_ID, window_source="unavailable",
                                     requested_window_source="unavailable", fallback_reason=None)
        return _json_safe(result)
    pt = original_pt.copy()
    tolerance = 64 * np.finfo(float).eps * max(float(np.max(np.abs(t))), float(np.max(np.abs(pt))), np.finfo(float).tiny)
    if 0 < pt[0] - t[0] <= tolerance:
        pt[0] = t[0]
    if 0 < t[-1] - pt[-1] <= tolerance:
        pt[-1] = t[-1]
    supported = (t >= pt[0]) & (t <= pt[-1])
    full = bool(supported.all())
    count = int(supported.sum())
    result["coverage"] = {"status": "full" if full else "partial" if count >= 2 else "no_usable_overlap",
                          "full_record": full, "measured_samples": len(t), "prediction_samples": len(pt),
                          "supported_samples": count, "measured_domain_s": [t[0], t[-1]],
                          "prediction_domain_s": [original_pt[0], original_pt[-1]], "endpoint_tolerance_s": tolerance}
    result["onset"] = _onset(t, y, original_pt, pv, trigger_verified)
    # np.interp is evaluated only at supported coordinates; unsupported positions
    # remain NaN internally and can never enter a scoring helper.
    estimate = np.full(len(t), np.nan)
    estimate[supported] = np.interp(t[supported], pt, pv)
    ts, ys, ps = t[supported], y[supported], estimate[supported]
    result["supported_record"] = (_waveform(ts, ys, ps, result["onset"], trigger_verified) if count >= 2
                                  else _unavailable("supported_record", "insufficient_supported_samples"))
    result["supported_record"]["scope"] = "Supported overlap only; not a full-record score unless full_record coverage is true"
    result["full_record"] = (_waveform(t, y, estimate, result["onset"], trigger_verified) if full
                             else _unavailable("full_record", "incomplete_prediction_support", window=[t[0], t[-1]]))
    window = select_first_pulse(t, y, exposure_s) if pulse_window is None else deepcopy(pulse_window)
    if not isinstance(window, dict) or not isinstance(window.get("valid"), (bool, np.bool_)):
        raise ValueError("Pulse window requires an explicit valid flag")
    result["pulse_window"] = window
    if not window["valid"]:
        result["complete_first_pulse"] = _unavailable("complete_first_pulse", window.get("reason") or "no_completed_pulse")
    else:
        bounds = [window.get("onset_s"), window.get("end_s")]
        if any(value is None for value in bounds) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError("Valid completed pulse requires finite increasing endpoints")
        reason = ("pulse_outside_measurement_domain" if bounds[0] < t[0] or bounds[1] > t[-1] else
                  "pulse_outside_prediction_domain" if bounds[0] < pt[0] or bounds[1] > pt[-1] else None)
        if reason is not None or count < 2:
            result["complete_first_pulse"] = _unavailable("complete_first_pulse", reason or "insufficient_supported_samples", window=bounds)
        else:
            with np.errstate(all="ignore"):
                pulse = first_pulse_voltage_metrics(ts, ys, pt, pv, exposure_s, window=window, trigger_verified=trigger_verified)
            result["complete_first_pulse"] = _waveform(ts, ys, ps, result["onset"], trigger_verified, bounds=bounds, pulse_result=pulse)
            if not pulse["valid"]:
                result["complete_first_pulse"]["status"] = pulse["status"]
    result["descriptors"] = _descriptor_group(t, y, pt, estimate, trigger_verified)
    result["first_event"] = _first_event(t, y, original_pt, pv, window,
                                         result["complete_first_pulse"], trigger_verified)
    return _json_safe(result)


def aggregate(bundles, expected=None):
    """Equal-shot finite-value distributions; call separately for each backend/model.

    None entries and omitted expected folds remain unavailable. Every metric has
    its own denominator and null-reason counts; no missing score becomes zero.
    """
    bundles = list(bundles)
    expected = len(bundles) if expected is None else expected
    if isinstance(expected, bool) or not isinstance(expected, int) or expected < len(bundles):
        raise ValueError("Expected count must be an integer >= number of supplied bundles")
    result = {}
    for group, names in GROUP_METRICS.items():
        result[group] = {}
        for name in names:
            values, missing = [], Counter()
            for bundle in bundles:
                current = {} if bundle is None else bundle.get(group, {})
                value = current.get(name)
                if isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value):
                    values.append(float(value))
                else:
                    reason = ("nonfinite_result" if value is not None else
                              current.get("metric_status", {}).get(name, current.get("status", "prediction_unavailable")))
                    missing[str(reason)] += 1
            missing["prediction_unavailable"] += expected - len(bundles)
            # Divide before summing, including the even-count median, to avoid
            # overflowing a representable average of large finite errors.
            ordered = sorted(values)
            middle = len(ordered) // 2
            median = (ordered[middle] if len(ordered) % 2 else
                      ordered[middle - 1] / 2 + ordered[middle] / 2) if ordered else None
            result[group][name] = {"count": len(values), "expected": expected,
                                   "mean": float(np.sum(np.asarray(values) / len(values))) if values else None,
                                   "median": median,
                                   "min": min(values) if values else None, "max": max(values) if values else None,
                                   "null_reasons": {key: value for key, value in sorted(missing.items()) if value}}
    counts = Counter({"complete_first_pulse": 0, "declared_step_fallback": 0,
                      "unavailable": expected - len(bundles)})
    for bundle in bundles:
        current = {} if bundle is None else bundle.get("first_event", {})
        source, value = current.get("window_source"), current.get("nrmse_pct")
        finite = isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value)
        counts[source if finite and source in ("complete_first_pulse", "declared_step_fallback") else "unavailable"] += 1
    result["first_event"]["window_counts"] = {**counts, "expected": expected}
    return _json_safe(result)


def score_window(time_s, measured_v, prediction_time_s, predicted_v, window_s, *, trigger_verified=False):
    """Score an explicitly declared interval, without calling it a completed pulse.

    This supports the separately labelled DPM incomplete-pulse exception. Its
    requested bounds must be covered by both original records. Native-grid
    onset remains the same independent descriptive policy as ``metric_bundle``.
    """
    t, y, pt, pv = [np.asarray(value, dtype=float) for value in
                    (time_s, measured_v, prediction_time_s, predicted_v)]
    bounds = np.asarray(window_s, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("Metric window requires two finite increasing endpoints")
    if any(a.ndim != 1 for a in (t, y, pt, pv)) or t.shape != y.shape or pt.shape != pv.shape:
        raise ValueError("Need paired one-dimensional measurement and prediction arrays")
    finite = all(np.isfinite(a).all() for a in (t, y, pt, pv))
    if not finite or len(t) < 2 or len(pt) < 2:
        return _json_safe(_unavailable("full_record", "nonfinite_samples" if not finite else "insufficient_samples", window=bounds))
    if any(np.any(np.diff(a) <= 0) for a in (t, pt)):
        raise ValueError("Physical time grids must be strictly increasing")
    tolerance = 64 * np.finfo(float).eps * max(float(np.max(np.abs(t))), float(np.max(np.abs(pt))), np.finfo(float).tiny)
    adjusted = pt.copy()
    if 0 < adjusted[0] - t[0] <= tolerance:
        adjusted[0] = t[0]
    if 0 < t[-1] - adjusted[-1] <= tolerance:
        adjusted[-1] = t[-1]
    reason = ("window_outside_measurement_domain" if bounds[0] < t[0] or bounds[1] > t[-1] else
              "window_outside_prediction_domain" if bounds[0] < adjusted[0] or bounds[1] > adjusted[-1] else None)
    if reason:
        return _json_safe(_unavailable("full_record", reason, window=bounds))
    mask = (t >= adjusted[0]) & (t <= adjusted[-1])
    paired = np.interp(t[mask], adjusted, pv)
    result = _waveform(t[mask], y[mask], paired, _onset(t, y, pt, pv, trigger_verified),
                       trigger_verified, bounds=bounds)
    result["scope"] = "Explicit declared interval; not a completed-first-pulse score"
    return _json_safe(result)
