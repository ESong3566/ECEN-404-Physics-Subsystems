"""Voltage metric helpers shared by the PINN and DPM."""
from __future__ import annotations
import numpy as np
from .metrics import waveform_metrics

def voltage_metrics(time_s, measured_v, predicted_v, *, peak_timing_valid=False):
    """Same metric definitions as current evaluation, explicitly labelled volts.

    Area is integral(V dt), in V s, not charge. NRMSE divides by the measured
    peak-to-peak range and is undefined below max(1e-12 V, 1e-12 * peak voltage).
    """
    current_names = waveform_metrics(time_s, measured_v, predicted_v,
                                     peak_timing_valid=peak_timing_valid)
    area_names = {'charge_error_C': 'area_error_V_s',
                  'signed_charge_error_C': 'signed_area_error_V_s',
                  'measured_charge_C': 'measured_area_V_s',
                  'predicted_charge_C': 'predicted_area_V_s'}
    return {area_names.get(key, key[:-2] + '_V' if key.endswith('_A') else key): value
            for key, value in current_names.items()}



def time_support_mask(time_s, lower, upper):
    """Include endpoints within floating-point roundoff, never a fitted shift.

    Xyce serializes the end time and the physical axis subtracts an export
    offset. A few machine ULPs may separate mathematically identical endpoints.
    32*eps times the time-coordinate magnitude is response independent.
    """
    time_s = np.asarray(time_s, dtype=float)
    if lower > upper:
        return np.zeros(time_s.shape, dtype=bool)
    scale = max(abs(float(lower)), abs(float(upper)),
                float(np.max(np.abs(time_s))) if time_s.size else 0.,
                np.finfo(float).tiny)
    tolerance = 32 * np.finfo(float).eps * scale
    return (time_s >= lower - tolerance) & (time_s <= upper + tolerance)

