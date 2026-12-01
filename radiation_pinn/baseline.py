"""Training-only condition-matched, dose-scaled waveform baseline."""
from __future__ import annotations
import numpy as np
from .sampling import select_time_indices


# The baseline is a deliberately simple benchmark: it stores training waveforms
# as current-per-dose templates at normalized pulse phase. It is fit per fold.
def fit_baseline(shots, responses, *, max_points=2048):
    templates = []
    for shot, (time_s, voltage_v) in zip(shots, responses):
        indices=select_time_indices(time_s,shot.exposure_s,max_points)
        time_s,voltage_v=time_s[indices],voltage_v[indices]
        templates.append({
            "shot_id": shot.shot_id, "load_ohm":shot.load_ohm,"bias_v":shot.bias_v,
            "phase": (time_s / shot.exposure_s).tolist(),
            "current_per_dose": (shot.polarity * voltage_v / shot.load_ohm / shot.dose_rate_rad_s).tolist(),
        })
    return {"name": "nearest_load_bias_training_mean_current_per_dose_at_equal_pulse_phase", "templates": templates,
            "outside_training_support": "zero", "pretrigger": "exact_zero"}


# Known load and bias choose the nearest training condition. No held-out waveform
# similarity is used, so this comparison remains a legitimate training-only baseline.
def predict_baseline(state, time_s, *, dose_rate_rad_s, exposure_s, load_ohm, bias_v):
    t = np.asarray(time_s, dtype=float)
    if dose_rate_rad_s < 0 or exposure_s <= 0:
        raise ValueError("Baseline requires dose >= 0 and exposure > 0")
    # Exact circuit-condition matches are preferred; ties use equal weights.
    # This distance is fixed from known conditions, never response similarity.
    distances=np.asarray([(np.log10(v['load_ohm']/load_ohm))**2+((v['bias_v']-bias_v)/5.25)**2 for v in state['templates']])
    if not len(distances): raise ValueError('Baseline needs at least one training shot')
    chosen=[v for v,d in zip(state['templates'],distances) if abs(d-float(distances.min()))<1e-12]
    # Interpolation changes only the time grid; outside a training template's
    # support the baseline returns zero rather than extrapolating a pulse.
    values = [np.interp(t / exposure_s, v['phase'], v['current_per_dose'], left=0., right=0.) for v in chosen]
    if not values:
        raise ValueError("Baseline needs at least one training shot")
    pred = np.mean(values, axis=0) * dose_rate_rad_s
    return np.where(t <= 0, 0., pred)
