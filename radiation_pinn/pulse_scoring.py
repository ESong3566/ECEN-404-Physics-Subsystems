"""Score a completed first pulse without changing either voltage waveform.

Call only AFTER the prediction is frozen. The measurement selects one common
time mask; the prediction never selects, shifts, or rescales that mask. This is
a descriptive evaluation window, not a training target or a physical diagnosis.
Unlike ``first_pulse.extract_first_pulse``, a flat peak is retained until there
is evidence of recovery, and a duration cap is never called a completed pulse.
"""
from copy import deepcopy
from dataclasses import asdict

import numpy as np

from .first_pulse import FirstPulsePolicy


def _arrays(time_s, voltage_v):
    time = np.asarray(time_s, dtype=float)
    voltage = np.asarray(voltage_v, dtype=float)
    if (time.ndim != 1 or voltage.shape != time.shape or len(time) < 2
            or not np.isfinite(time).all() or not np.isfinite(voltage).all()
            or not np.all(np.diff(time) > 0)):
        raise ValueError("Pulse scoring needs finite aligned 1D arrays and increasing times")
    return time, voltage


def _held_start(time, condition, duration, first=0):
    start = None
    for index in range(first, len(time)):
        if not condition[index]:
            start = None
        elif start is None:
            start = index
        elif time[index] - time[start] >= duration:
            return start
    return None


def select_first_pulse(time_s, measured_v, exposure_s):
    """Return a JSON-safe window audit; no prediction or waveform edits occur.

    Fixed noise thresholds identify the first sustained excursion. Its complete
    peak/flat bottom is kept. Only after a sustained 20% recovery can a return
    to baseline, a recovered plateau, or a valley before a rebound end it.
    Detection uses a median-filtered auxiliary grid; scoring uses original
    samples. Recovery cannot end within one reported exposure of the onset:
    this fixed rule retains shoulders inside the initial radiation pulse.
    Missing baseline, coarse sampling, and uncompleted pulses are N/A.
    """
    time, measured = _arrays(time_s, measured_v)
    if not np.isfinite(exposure_s) or exposure_s <= 0:
        raise ValueError("Exposure must be finite and positive")
    policy = FirstPulsePolicy()
    audit = {
        "method": "complete-first-pulse-v1", "valid": False,
        "reason": None, "onset_s": None, "end_s": None,
        "baseline_v": None, "noise_sigma_v": None,
        "exposure_s": float(exposure_s), "policy": asdict(policy),
        "selection": "measurement only, after prediction freeze",
        "values": "original absolute voltages; no subtraction, shift, or scaling",
    }
    pretrigger = np.flatnonzero(time < 0)
    if len(pretrigger) < 5:
        audit["reason"] = "insufficient_pretrigger_baseline"
        return audit
    baseline_indices = pretrigger[:max(5, len(pretrigger) // 2)]
    baseline = float(np.median(measured[baseline_indices]))
    noise = float(1.4826 * np.median(np.abs(measured[baseline_indices] - baseline)))
    threshold = max(policy.onset_sigma * noise, policy.minimum_threshold_v)
    settling = max(policy.settling_sigma * noise, policy.minimum_threshold_v / 2)
    onset_hold = max(policy.onset_hold_exposures * exposure_s, policy.minimum_hold_s)
    settle_hold = max(policy.settling_hold_exposures * exposure_s, policy.minimum_hold_s)
    excursion = measured - baseline
    first = int(baseline_indices[-1]) + 1
    starts = [_held_start(time, sign * excursion > threshold, onset_hold, first)
              for sign in (1, -1)]
    starts = [index for index in starts if index is not None]
    audit.update(baseline_v=baseline, noise_sigma_v=noise,
                 onset_threshold_v=float(threshold), settling_threshold_v=float(settling))
    if not starts:
        audit["reason"] = "no_sustained_excursion"
        return audit
    detected_start = min(starts)
    sign = float(np.sign(excursion[detected_start]))
    # Include the leading edge back to its last baseline-band sample, bounded
    # by one exposure; do not add the long quiet pretrigger record to the score.
    edge_candidates = np.flatnonzero(
        (time >= time[detected_start] - exposure_s)
        & (np.arange(len(time)) < detected_start) & (np.abs(excursion) <= settling))
    start = int(edge_candidates[-1]) if len(edge_candidates) else max(0, detected_start - 1)
    onset = float(time[start])
    cap = float(time[detected_start] + max(policy.maximum_duration_exposures * exposure_s,
                                         policy.minimum_maximum_duration_s))
    stop = min(cap, float(time[-1]))
    last = min(int(np.searchsorted(time, stop, side="right")) + 1, len(time))
    steps = np.diff(time[start:last])
    audit.update(onset_s=onset, detected_onset_s=float(time[detected_start]),
                 source_polarity=sign, duration_cap_s=cap)
    if (not len(steps) or np.max(steps) > max(policy.maximum_gap_exposures * exposure_s,
                                             policy.minimum_maximum_gap_s)):
        audit["reason"] = "insufficient_first_pulse_time_resolution"
        return audit
    grid_step = min(exposure_s / 80, settle_hold / 4)
    grid = np.linspace(onset, stop, max(2, int(np.ceil((stop - onset) / grid_step)) + 1))
    signal = sign * np.interp(grid, time, excursion)
    width = max(3, int(round(policy.rebound_smoothing_exposures * exposure_s / grid_step)) | 1)
    padded = np.pad(signal, width // 2, mode="edge")
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, width), axis=1)
    peak = 0
    recovery_start = recovered = valley = rebound_start = baseline_start = None
    minimum_end = time[detected_start] + exposure_s
    audit["minimum_recovery_time_s"] = float(minimum_end)
    audit["policy"]["minimum_pulse_exposures"] = 1.0

    def completed(end, reason):
        audit.update(valid=True, end_s=float(end), reason=reason,
                     peak_s=float(grid[peak]), peak_excursion_v=float(smooth[peak]),
                     recovery_s=float(grid[recovered]))
        return audit

    for index in range(1, len(grid)):
        if recovered is None:
            if smooth[index] > smooth[peak]:
                peak = index
                recovery_start = None
            recovery_amount = max(threshold, policy.recovery_fraction * smooth[peak])
            if (grid[index] < minimum_end or smooth[peak] < threshold
                    or smooth[peak] - smooth[index] < recovery_amount):
                recovery_start = None
                continue
            if recovery_start is None:
                recovery_start = index
            if grid[index] - grid[recovery_start] < settle_hold:
                continue
            recovered = recovery_start
            valley = index

        if smooth[index] <= settling:
            if baseline_start is None:
                baseline_start = index
            if grid[index] - grid[baseline_start] >= settle_hold:
                return completed(grid[baseline_start], "first_return_to_baseline")
        else:
            baseline_start = None

        if smooth[index] < smooth[valley]:
            valley = index
            rebound_start = None
        rebound = max(threshold, policy.rebound_fraction * smooth[peak])
        if smooth[index] - smooth[valley] >= rebound:
            if rebound_start is None:
                rebound_start = index
            if grid[index] - grid[rebound_start] >= settle_hold:
                return completed(grid[valley], "first_recovery_then_rebound")
        else:
            rebound_start = None

        # A plateau is an endpoint only AFTER recovery, never the flat peak.
        left = int(np.searchsorted(grid, grid[index] - policy.plateau_width_exposures * exposure_s))
        if left < recovered or grid[index] - grid[left] < .99 * policy.plateau_width_exposures * exposure_s:
            continue
        segment = signal[left:index + 1]
        tolerance = max(threshold, policy.plateau_tolerance_fraction * smooth[peak])
        lo, hi = np.quantile(segment, [.1, .9])
        middle = len(segment) // 2
        drift = abs(float(np.median(segment[:middle]) - np.median(segment[middle:])))
        if hi - lo <= tolerance and drift <= tolerance / 2:
            level = float(np.median(segment))
            flat = _held_start(grid[left:index + 1], np.abs(segment - level) <= tolerance, onset_hold)
            if flat is not None:
                return completed(grid[left + flat], "settled_plateau_after_recovery")

    audit["reason"] = ("no_completed_recovery_before_duration_cap" if cap <= time[-1]
                       else "record_ends_before_completed_recovery")
    return audit


def score_first_pulse(time_s, measured_v, predicted_v, exposure_s, window=None):
    """Original-sample RMSE/range NRMSE on one shared completed-pulse mask.

    Pass a previously selected ``window`` to reuse it for every frozen model.
    Neither amplitude normalization nor baseline correction is applied to the
    waveforms: NRMSE = 100 * sqrt(mean((prediction - measurement)**2)) / ptp(y).
    """
    time, measured = _arrays(time_s, measured_v)
    _, predicted = _arrays(time_s, predicted_v)
    audit = (select_first_pulse(time, measured, exposure_s) if window is None
             else deepcopy(window))
    result = {"valid": False, "nrmse_pct": None, "rmse_v": None,
              "normalizer_v": None, "n_samples": 0, "window": audit,
              "reason": audit.get("reason"),
              "normalization": "measured peak-to-peak range inside the same pulse mask"}
    if not audit.get("valid"):
        return result
    begin, end = audit.get("onset_s"), audit.get("end_s")
    if begin is None or end is None or not np.isfinite([begin, end]).all() or end <= begin:
        raise ValueError("Valid pulse window requires finite increasing onset/end")
    mask = (time >= begin) & (time <= end)
    count = int(mask.sum())
    result["n_samples"] = count
    if count < 2:
        result["reason"] = "insufficient_pulse_samples"
        return result
    normalizer = float(np.ptp(measured[mask]))
    result["normalizer_v"] = normalizer
    if normalizer <= max(1e-12, 1e-12 * float(np.max(np.abs(measured[mask])))):
        result["reason"] = "zero_measured_pulse_range"
        return result
    rmse = float(np.sqrt(np.mean((predicted[mask] - measured[mask]) ** 2)))
    result.update(valid=True, rmse_v=rmse, nrmse_pct=float(100 * rmse / normalizer))
    return result
