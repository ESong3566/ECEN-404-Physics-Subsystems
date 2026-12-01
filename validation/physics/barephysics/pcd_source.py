"""Independent PCD radiation shape; never read the measured diode response.

This is an exploratory input model: baseline-subtracted positive PCD3_B is
assumed proportional to dose rate, normalized to the known peak dose rate.
Detector linearity, bandwidth and detector-to-DUT delay remain uncalibrated.
"""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter


def load_profile(shot):
    """Return internal time_s, fraction, time_origin_s and input-only audit.

    Displayed time remains relative to the frozen detector 10% leading crossing.
    Retain its measured leading shoulder from one known FWHM before that anchor,
    with zero generation at the earlier endpoint. Internal solver time starts
    there: displayed_time = internal_time + time_origin_s. This is a reversible
    coordinate change, not alignment to the diode response. A fixed median is
    used only to locate the sustained 1% tail; the drive retains raw PCD samples.
    """
    detector = pd.read_csv(shot.csv_path, usecols=['time2', 'PCD3_B'])
    detector = detector.apply(pd.to_numeric, errors='coerce')
    detector = detector.replace([np.inf, -np.inf], np.nan).dropna()
    detector = detector.groupby('time2', sort=True)['PCD3_B'].mean()
    raw_time, raw_voltage = detector.index.to_numpy(), detector.to_numpy()
    if len(raw_time) < 10:
        raise ValueError('PCD profile needs at least ten finite distinct timestamps')
    count = min(len(raw_time), max(10, int(.1*len(raw_time))))
    baseline = float(np.median(raw_voltage[:count]))
    noise = float(1.4826*np.median(abs(raw_voltage[:count]-baseline)))
    time = raw_time-float(shot.trigger_s)
    positive = np.maximum(raw_voltage-baseline, 0.)
    peak = int(np.argmax(positive))
    amplitude = float(positive[peak])
    if amplitude <= max(6*noise, 1e-9):
        raise ValueError('PCD positive pulse is not resolved above its baseline noise')
    if time[0] >= 0 or time[peak] <= 0 or peak == len(time)-1:
        raise ValueError('PCD must cover pretrigger baseline, post-trigger peak and tail')
    exposure = float(shot.exposure_s)
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError('Known radiation FWHM must be positive and finite')
    origin = -exposure
    if time[0] > origin:
        raise ValueError('PCD does not cover one known FWHM before the frozen detector anchor')
    fraction = positive/amplitude
    # Detection has a declared finite search interval, not the entire noisy
    # acquisition. Reaching this cap is a failure, not a manufactured endpoint.
    step = exposure/100
    search_end = min(float(time[-1]), float(time[peak])+20*exposure)
    detection_time = np.arange(0., search_end+step/2, step)
    detection_time = detection_time[detection_time <= search_end]
    detection_signal = np.interp(detection_time, time, fraction)
    width = max(3, int(round(.05*exposure/step)) | 1)
    smooth = median_filter(detection_signal, size=width, mode='nearest')
    below = (detection_time > time[peak]) & (smooth < .01)
    hold = .5*exposure
    endpoint = None
    start = None
    for index in range(len(detection_time)):
        if not below[index]:
            start = None
        elif start is None:
            start = index
        elif detection_time[index]-detection_time[start] >= hold:
            endpoint = float(detection_time[start])
            break
    if endpoint is None:
        raise ValueError('PCD has no sustained sub-1% tail within 20 FWHM after its peak')
    # Check original resolution through the endpoint and its confirmation.
    first = max(0, int(np.searchsorted(time, origin))-1)
    last = min(len(time), int(np.searchsorted(time, endpoint+hold, side='right'))+1)
    maximum_gap = float(np.max(np.diff(time[first:last])))
    if maximum_gap > exposure/2*(1+1e-10):
        raise ValueError('PCD sample gaps exceed one half of the known FWHM')
    # Avoid artificial near-duplicate knots when adding the exact anchors.
    tolerance = exposure*1e-10
    retained = (time > origin+tolerance) & (time < endpoint-tolerance) & (abs(time) > tolerance)
    display_time = np.unique(np.r_[origin, time[retained], 0., endpoint])
    profile_fraction = np.interp(display_time, time, fraction)
    actual_start = float(profile_fraction[0])
    profile_fraction[[0, -1]] = 0.
    profile_time = display_time-origin
    leading = display_time <= 0.
    leading_integral = float(np.trapezoid(profile_fraction[leading], display_time[leading]))
    full_integral = float(np.trapezoid(profile_fraction, display_time))
    fingerprint = hashlib.sha256()
    fingerprint.update(np.ascontiguousarray(raw_time, dtype='<f8').tobytes())
    fingerprint.update(np.ascontiguousarray(raw_voltage, dtype='<f8').tobytes())
    audit = {
        'input_columns': ['time2', 'PCD3_B'], 'detector_array_sha256': fingerprint.hexdigest(),
        'baseline_v': baseline, 'noise_sigma_v': noise, 'baseline_samples': count,
        'positive_peak_v': amplitude, 'peak_time_s': float(time[peak]),
        'known_peak_dose_rate_rad_s': float(shot.dose_rate_rad_s),
        'known_fwhm_s': exposure, 'fixed_trigger_s': float(shot.trigger_s),
        'profile_end_s': endpoint, 'retained_samples': len(profile_time),
        'time_origin_s': origin, 'internal_support_end_s': float(profile_time[-1]),
        'known_detector_anchor_display_s': 0., 'internal_start_s': 0.,
        'coordinate_relation': 'display_time_s = internal_time_s + time_origin_s; no response alignment',
        'actual_start_fraction': actual_start, 'start_above_1pct_warning': bool(actual_start > .01),
        'leading_generation_integral_s': leading_integral,
        'leading_fraction_of_total_generation': leading_integral/full_integral,
        'fraction_at_trigger': float(np.interp(0., display_time, profile_fraction)),
        'maximum_input_gap_s': maximum_gap,
        'minimum_samples_per_fwhm': exposure/maximum_gap,
        'coarse_sampling_warning': bool(maximum_gap > exposure/4*(1+1e-10)),
        'sampling_rule': 'Reject gaps over FWHM/2; warn over FWHM/4. Interpolation does not restore unresolved detail.',
        'normalized_generation_integral_s': full_integral,
        'end_rule': 'First post-peak interval below 1% for 0.5 FWHM; endpoint at interval start',
        'end_detection_only': 'Linear resampling at FWHM/100; median width 0.05 FWHM',
        'end_search_limit': '20 FWHM after detector peak; no endpoint means rejection',
        'drive': 'Original positive baseline-subtracted PCD samples / positive PCD peak; PWL interpolation',
        'boundary_truncation': 'Retain independent leading shoulder from one FWHM before frozen 10% anchor; force that endpoint to zero; sub-1% late tail set to zero',
        'assumptions': 'PCD voltage proportional to dose rate; reported peak dose calibrates peak; detector bandwidth, saturation and relative propagation delay unverified',
        'diode_response_read': False, 'response_selected_shift_s': 0.,
    }
    return {'time_s': profile_time, 'fraction': profile_fraction, 'time_origin_s': origin, 'audit': audit}
