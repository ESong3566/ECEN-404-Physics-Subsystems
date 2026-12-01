"""Opt-in completed-first-pulse scores, computed only after prediction freeze."""
import numpy as np

from .pulse_scoring import select_first_pulse, score_first_pulse
from .viewer_metrics import waveform_metrics


def first_pulse_requested(checkpoint):
    return checkpoint.get('run_config', {}).get('evaluation_window') == 'first-pulse'


def first_pulse_voltage_metrics(time, measured, prediction_time, predicted,
                                exposure_s, *, window=None, trigger_verified=False):
    """One measurement-selected mask; never score extrapolated predictions.

    Arrays are original absolute voltages on their physical time axes. The
    caller must freeze the prediction before opening the response. Reuse the
    returned ``window`` for independent circuit predictions of the same shot.
    """
    time, measured, prediction_time, predicted = [np.asarray(a, dtype=float) for a in
                                                  (time, measured, prediction_time, predicted)]
    if (prediction_time.ndim != 1 or predicted.shape != prediction_time.shape
            or len(prediction_time) < 2 or not np.isfinite(prediction_time).all()
            or not np.isfinite(predicted).all() or not np.all(np.diff(prediction_time) > 0)):
        raise ValueError('Pulse metrics require a finite increasing prediction grid')
    window = select_first_pulse(time, measured, exposure_s) if window is None else dict(window)
    if window['valid'] and (window['onset_s'] < prediction_time[0]
                            or window['end_s'] > prediction_time[-1]):
        window.update(valid=False, reason='pulse_outside_prediction_domain')
    paired = np.interp(time, prediction_time, predicted)
    pulse = score_first_pulse(time, measured, paired, exposure_s, window=window)
    result = {'nrmse_pct': None, 'r2': None, 'peak_error_pct': None,
              'rms_error_pct': None, 'phase_lag_ns': None, 'samples': 0,
              'status': pulse['reason'], 'phase_status': pulse['reason'],
              'window_s': None, 'metric_status': {}, 'trigger_verified': bool(trigger_verified)}
    if pulse['valid']:
        bounds = [window['onset_s'], window['end_s']]
        supported = (time >= prediction_time[0]) & (time <= prediction_time[-1])
        result = waveform_metrics(time[supported], measured[supported], paired[supported],
                                  window_s=bounds, trigger_verified=trigger_verified)
        # Keep the shared scorer's exact documented error and denominator.
        result['nrmse_pct'] = pulse['nrmse_pct']
    result.update(window=window, scoring_policy='first-pulse', rmse_v=pulse['rmse_v'],
                  normalizer_v=pulse['normalizer_v'], valid=pulse['valid'])
    return result
