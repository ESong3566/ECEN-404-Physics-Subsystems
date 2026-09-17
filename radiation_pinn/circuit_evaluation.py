"""Post-freeze Xyce voltage evaluation on the preserved physical time axis."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .data import load_response
from .metrics import waveform_metrics
from .xyce import PROJECT_ROOT, confined_path, load_simulation


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def evaluate_circuit(fold, shot, images_dir=None, *, repository_root=PROJECT_ROOT):
    """Verify frozen prediction and current simulation BEFORE opening response.

    No response-selected time shift, polarity, DC subtraction, amplitude change,
    smoothing, clipping, or circuit/model selection is performed. The only
    measurement transformation is the instrumentation polarity recorded before
    prediction. DC/circuit reference uncertainty is explicitly retained.
    """
    from .pipeline import verify_frozen, known_shot

    fold = confined_path(fold, repository_root)
    frozen = verify_frozen(fold)
    if frozen.get('heldout_id') != shot.shot_id:
        raise ValueError('Circuit evaluation shot does not match frozen prediction')
    if frozen.get('prediction_inputs') != known_shot(shot):
        raise ValueError('Known shot conditions/polarity changed after prediction was frozen')
    for name in frozen['files']:
        path = confined_path(fold / name, repository_root, must_exist=True)
        if path.parent != fold:
            raise ValueError('Frozen artifact names must identify files directly in the fold')
    status = json.loads(confined_path(fold / 'xyce_status.json', repository_root, must_exist=True).read_text())
    if status.get('status') != 'completed' or not status.get('simulation_csv'):
        raise ValueError('A completed Xyce run with a fresh simulation CSV is required')
    simulation = confined_path(status['simulation_csv'], repository_root, must_exist=True)
    if simulation != fold / 'simulation.csv':
        raise ValueError('Xyce status must identify this fold simulation.csv')
    if not status.get('input_sha256') or not status.get('output_sha256'):
        raise ValueError('Simulation provenance hashes are required; rerun Xyce on the frozen fold')
    for name, digest in status['input_sha256'].items():
        path = confined_path(fold / name, repository_root, must_exist=True)
        if not path.is_relative_to(fold) or _sha256(path) != digest:
            raise ValueError(f'Xyce circuit input changed after simulation: {name}')
    if _sha256(simulation) != status['output_sha256']:
        raise ValueError('Xyce simulation CSV changed after the recorded run')
    meta_path = confined_path(fold / 'pulse.metadata.json', repository_root, must_exist=True)
    metadata = json.loads(meta_path.read_text())
    if metadata != frozen.get('pwl_metadata') or metadata.get('pwl_sha256') != _sha256(fold / 'pulse.txt'):
        raise ValueError('PWL time/sign metadata no longer matches the frozen export')
    tsim, vsim = load_simulation(simulation, meta_path, repository_root=repository_root)
    prediction = np.load(confined_path(fold / 'prediction.npz', repository_root, must_exist=True))
    frozen_time = prediction['time_s']
    lower = max(float(tsim[0]), float(frozen_time[0]))
    upper = min(float(tsim[-1]), float(frozen_time[-1]))
    image_path = None
    if images_dir is not None:
        image_path = confined_path(Path(images_dir) / f'{shot.shot_id}_xyce.png', repository_root)
    # First permitted held-out response access: every prediction/simulation check
    # above has passed. No model changes are made below this barrier.
    t, raw_voltage = load_response(shot)
    mask = (t >= lower) & (t <= upper)
    t, raw_voltage = t[mask], raw_voltage[mask]
    if len(t) < 2:
        raise ValueError('Fewer than two measured points overlap frozen prediction and simulation support')
    measured = float(shot.polarity) * raw_voltage
    predicted = np.interp(t, tsim, vsim)
    timing_valid = bool(getattr(shot, 'trigger_verified', False) or shot.provenance.get('trigger_verified', False))
    metrics = {
        'shot_id': shot.shot_id, 'diode': shot.diode,
        'training_shots': frozen['training_shots'],
        'target': 'absolute diode node voltage including DC operating point, V',
        'measured_mapping': 'fixed metadata polarity * raw measured voltage; no DC subtraction',
        'measurement_polarity': float(shot.polarity),
        'simulated_mapping': 'raw V(TRIG), no offset fitted from measured response',
        'bias_v': float(shot.bias_v),
        'evaluated_after_prediction_freeze': True,
        'simulation_output_sha256': status['output_sha256'],
        'response_file_sha256_after_freeze': _sha256(shot.csv_path),
        'time_mapping': metadata['inverse_time_mapping'],
        'export_offset_s': metadata['export_offset_s'],
        'xyce': voltage_metrics(t, measured, predicted, peak_timing_valid=timing_valid),
        'metric_definitions': {
            'mae_rmse': 'Unweighted means over finite measured samples within both frozen prediction and simulation support.',
            'nrmse_range': 'RMSE / measured peak-to-peak voltage; null below max(1e-12 V, 1e-12 * peak voltage).',
            'peak_magnitude_error_V': 'Absolute difference between largest absolute voltages on the evaluation grid; includes DC bias.',
            'area_error_V_s': 'Absolute difference between signed trapezoidal voltage-time integrals; not current or charge.',
            'peak_time_error_s': 'Only reported when the independent trigger convention is verified.',
        },
        'circuit_reference_caveat': 'Manufacturer library provenance and the exact experimental voltage reference, source sign, and detailed bias/load circuit remain unverified. Raw voltage discrepancies retain this uncertainty; no held-out DC/sign correction is allowed.',
    }
    destination = confined_path(fold / 'xyce_metrics.json', repository_root)
    destination.write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + '\n')
    if image_path is not None:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        image_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.plot(t * 1e6, measured, label='Measured (fixed instrumentation polarity)', linewidth=1.3)
        ax.plot(t * 1e6, predicted, label='Frozen PINN current + Xyce', linewidth=1.6)
        ax.axvline(0, color='0.5', linewidth=0.7, linestyle=':')
        ax.set(xlabel='Physical trigger time (microseconds)', ylabel='Absolute diode voltage (V)',
               title=f'{shot.shot_id}: held-out circuit voltage')
        ax.grid(alpha=0.25); ax.legend()
        metric = metrics['xyce']
        value = 'undefined' if metric['nrmse_range'] is None else f'{metric["nrmse_range"]:.3g}'
        fig.text(0.5, 0.015, f'RMSE {metric["rmse_V"]:.3g} V; NRMSE(range) {value}. Circuit/reference uncertainty retained.', ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .045, 1, 1))
        fig.savefig(image_path, dpi=170)
        plt.close(fig)
    return metrics
