"""Fixed first-pulse targets for a training ablation, never raw-data repair.

The heuristic retains the first sustained excursion from the pretrigger median,
then replaces the remaining tail by that median (zero *excursion*, not absolute
zero volts). A baseline return or a sustained flat offset ends the first pulse;
a first recovery/rebound turning point removes repeated lobes that never return
to baseline. A condition-based cap handles responses with no detectable boundary.
It deliberately changes the learning target and cannot establish that discarded
oscillations are random, unphysical, or unpredictable.

Call only with admitted TRAINING responses. A held-out response may be passed
only for scoring/plotting AFTER its prediction has been frozen. This function
performs no loading, alignment, parameter fitting, file writing, or fold access.
"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class FirstPulsePolicy:
    """Predeclared detector constants; times are seconds, voltages volts."""

    onset_sigma: float = 6.0
    settling_sigma: float = 3.0
    minimum_threshold_v: float = 1e-6
    onset_hold_exposures: float = 0.25
    settling_hold_exposures: float = 0.08
    minimum_hold_s: float = 2e-9
    minimum_pulse_exposures: float = 0.5
    rebound_smoothing_exposures: float = 0.5
    recovery_fraction: float = 0.2
    rebound_fraction: float = 0.15
    plateau_width_exposures: float = 3.0
    plateau_tolerance_fraction: float = 0.05
    maximum_duration_exposures: float = 10.0
    minimum_maximum_duration_s: float = 500e-9
    maximum_gap_exposures: float = 0.5
    minimum_maximum_gap_s: float = 20e-9

    def __post_init__(self):
        if not all(np.isfinite(value) and value > 0
                   for value in asdict(self).values()):
            raise ValueError("First-pulse policy constants must be finite and positive")
        if self.settling_sigma >= self.onset_sigma:
            raise ValueError("Settling threshold must be below onset threshold")


def _sustained_run(time, condition, duration, *, first=0):
    """First run spanning a physical duration, independent of sample count."""
    start = None
    for index in range(first, len(time)):
        if not condition[index]:
            start = None
        elif start is None:
            start = index
        elif time[index] - time[start] >= duration:
            return start
    return None


def extract_first_pulse(time_s, voltage_v, exposure_s, *, policy=None):
    """Return a new voltage array and JSON-safe audit; inputs remain unchanged.

    Arrays must already be finite, aligned and strictly increasing in time.
    The earliest half of negative timestamps supplies the robust baseline/MAD;
    the remaining timestamps are searched chronologically, never using the
    global largest peak. At least five pretrigger samples are required. Without
    them, or with gaps too coarse to resolve the first pulse, the unmodified
    target is returned with an explicit unsuccessful-detection reason.

    Flat-tail detection is performed on a small uniform detection grid only;
    retained voltage samples and original timestamps are never smoothed/shifted.
    A flat offset is removed too, as requested for this target ablation.
    """
    policy = FirstPulsePolicy() if policy is None else policy
    time = np.asarray(time_s, dtype=float)
    voltage = np.asarray(voltage_v, dtype=float)
    if (time.ndim != 1 or voltage.ndim != 1 or len(time) != len(voltage)
            or len(time) < 2 or not np.isfinite(time).all()
            or not np.isfinite(voltage).all() or not np.all(np.diff(time) > 0)):
        raise ValueError("First-pulse inputs must be finite aligned 1D arrays with increasing times")
    if not np.isfinite(exposure_s) or exposure_s <= 0:
        raise ValueError("Exposure must be finite and positive")
    audit = {
        "method": "first-pulse-v2", "policy": asdict(policy),
        "exposure_s": float(exposure_s), "sample_count": len(time),
        "baseline_v": None, "noise_sigma_v": None, "onset_s": None,
        "end_s": None, "reason": None, "detected": False,
        "retained_pulse_samples": 0, "replaced_samples": 0,
        "target_interpretation": "First excursion retained; settled/later excursion set to zero about pretrigger baseline",
    }
    pretrigger = np.flatnonzero(time < 0)
    if len(pretrigger) < 5:
        audit["reason"] = "insufficient_pretrigger_baseline"
        return voltage.copy(), audit
    baseline_indices = pretrigger[:max(5, len(pretrigger) // 2)]
    baseline = float(np.median(voltage[baseline_indices]))
    noise = float(1.4826 * np.median(np.abs(voltage[baseline_indices] - baseline)))
    threshold = max(policy.onset_sigma * noise, policy.minimum_threshold_v)
    settling = max(policy.settling_sigma * noise, policy.minimum_threshold_v / 2)
    hold = max(policy.onset_hold_exposures * exposure_s, policy.minimum_hold_s)
    settle_hold = max(policy.settling_hold_exposures * exposure_s, policy.minimum_hold_s)
    audit.update(baseline_v=baseline, noise_sigma_v=noise,
                 baseline_samples=len(baseline_indices), onset_threshold_v=threshold,
                 settling_threshold_v=settling, onset_hold_s=float(hold),
                 settling_hold_s=float(settle_hold))
    excursion = voltage - baseline
    # Require one polarity throughout a sustained onset, ignoring isolated spikes.
    positive = _sustained_run(time, excursion > threshold, hold,
                             first=int(baseline_indices[-1]) + 1)
    negative = _sustained_run(time, excursion < -threshold, hold,
                             first=int(baseline_indices[-1]) + 1)
    candidates = [index for index in (positive, negative) if index is not None]
    if not candidates:
        audit["reason"] = "no_sustained_excursion"
        result = np.full_like(voltage, baseline)
        audit["replaced_samples"] = int(np.count_nonzero(result != voltage))
        return result, audit
    start = min(candidates)
    onset = float(time[start])
    sign = 1.0 if excursion[start] > 0 else -1.0
    cap = onset + max(policy.maximum_duration_exposures * exposure_s,
                      policy.minimum_maximum_duration_s)
    last = min(int(np.searchsorted(time, cap, side="right")), len(time))
    maximum_gap = max(policy.maximum_gap_exposures * exposure_s,
                      policy.minimum_maximum_gap_s)
    # Interpolation must not manufacture a pulse inside a sparsely sampled gap.
    local_steps = np.diff(time[max(start - 1, 0):min(last + 1, len(time))])
    if len(local_steps) == 0 or np.max(local_steps) > maximum_gap:
        audit.update(reason="insufficient_first_pulse_time_resolution", onset_s=onset,
                     maximum_local_gap_s=float(np.max(local_steps)) if len(local_steps) else None)
        return voltage.copy(), audit
    # Only the bounded first-pulse region is interpolated, even for long OLDdata records.
    stop = min(cap, float(time[-1]))
    grid_step = min(exposure_s / 80, settle_hold / 4)
    grid = np.linspace(onset, stop, max(2, int(np.ceil((stop - onset) / grid_step)) + 1))
    signal = sign * np.interp(grid, time, excursion)
    minimum_end = onset + policy.minimum_pulse_exposures * exposure_s
    eligible = grid >= minimum_end
    returning = _sustained_run(grid, (signal <= settling) & eligible, settle_hold)
    end = float(grid[returning]) if returning is not None else stop
    reason = "first_return_to_baseline" if returning is not None else (
        "maximum_first_pulse_duration" if cap <= time[-1] else "record_ends_before_settling")
    # Detect the first recovery followed by a renewed excursion, even if the
    # valley remains far from baseline. A fixed half-exposure median suppresses
    # small acquisition ripples; no later global maximum enters any threshold.
    smoothing = max(3, int(round(policy.rebound_smoothing_exposures * exposure_s
                                / grid_step)) | 1)
    padded = np.pad(signal, smoothing // 2, mode="edge")
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, smoothing), axis=1)
    peak_index = 0
    valley_index = None
    recovery_start = None
    rebound_start = None
    minimum_valley = max(exposure_s, onset + exposure_s)
    for index in range(1, len(grid)):
        if grid[index] >= end:
            break
        if valley_index is None:
            if smooth[index] >= smooth[peak_index]:
                peak_index = index
                recovery_start = None
                continue
            recovery = max(policy.onset_sigma * noise,
                           policy.recovery_fraction * smooth[peak_index],
                           policy.minimum_threshold_v)
            if smooth[peak_index] - smooth[index] < recovery:
                recovery_start = None
            elif recovery_start is None:
                recovery_start = index
            elif grid[index] - grid[recovery_start] >= settle_hold:
                valley_index = recovery_start + int(np.argmin(smooth[recovery_start:index + 1]))
        else:
            if smooth[index] <= smooth[valley_index]:
                valley_index = index
                rebound_start = None
                continue
            rebound = max(policy.onset_sigma * noise,
                          policy.rebound_fraction * smooth[peak_index],
                          policy.minimum_threshold_v)
            if (smooth[index] - smooth[valley_index] < rebound
                    or grid[valley_index] < minimum_valley):
                rebound_start = None
            elif rebound_start is None:
                rebound_start = index
            elif grid[index] - grid[rebound_start] >= settle_hold:
                end = float(grid[valley_index])
                reason = "first_recovery_then_rebound"
                audit.update(first_peak_s=float(grid[peak_index]),
                             first_peak_excursion_v=float(smooth[peak_index]),
                             first_rebound_s=float(grid[rebound_start]),
                             rebound_threshold_v=float(rebound))
                break
    # A persistent nonzero plateau also counts as settled. Local levels never
    # depend on a later larger peak: each candidate uses only its preceding data.
    width = policy.plateau_width_exposures * exposure_s
    for right in range(1, len(grid)):
        if grid[right] >= end:
            break
        left = int(np.searchsorted(grid, grid[right] - width))
        if grid[right] - grid[left] < .99 * width or grid[left] < minimum_end:
            continue
        segment = signal[left:right + 1]
        local_peak = max(float(np.max(signal[:right + 1])), threshold)
        tolerance = max(policy.onset_sigma * noise,
                        policy.plateau_tolerance_fraction * local_peak,
                        policy.minimum_threshold_v)
        lo, hi = np.quantile(segment, [.1, .9])
        # Compare both halves as well: this rejects a slowly sloping tail that
        # happens to have a small central quantile range.
        middle = len(segment) // 2
        drift = abs(float(np.median(segment[:middle]) - np.median(segment[middle:])))
        if hi - lo <= tolerance and drift <= tolerance / 2:
            level = float(np.median(segment))
            flat_start = _sustained_run(grid[left:right + 1],
                np.abs(segment - level) <= tolerance, hold)
            if flat_start is None:
                continue
            end = float(grid[left + flat_start])
            reason = "settled_offset_plateau"
            break
    keep = (time >= onset) & (time < end)
    result = np.full_like(voltage, baseline)
    result[keep] = voltage[keep]
    audit.update(detected=True, onset_s=onset, end_s=end, reason=reason,
                 source_polarity=sign, retained_pulse_samples=int(keep.sum()),
                 replaced_samples=int(np.count_nonzero(result != voltage)),
                 duration_cap_s=float(cap), maximum_local_gap_s=float(np.max(local_steps)))
    return result, audit




