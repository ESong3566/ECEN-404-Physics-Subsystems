"""Fixed-family synthetic learning curve; one unchanged PINN per training size.

This protocol measures approximation of the declared deterministic generator.
It never opens a test voltage until all 20 input-only predictions are frozen.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import re
import signal
import traceback

import numpy as np
import pandas as pd
import torch

from PINN.radiation_input import RadiationProfile
from radiation_pinn.data import Shot, load_response, load_time_grid
from radiation_pinn.pipeline import (
    PROJECT_ROOT, freeze_native_prediction, known_shot, load_checkpoint,
    predict_checkpoint, predict_voltage_checkpoint, radiation_grid_options,
    safe_output, save_checkpoint, select_time_indices, semantic_model_hash,
    sha256, train_fold, verify_frozen, write_json,
)
from radiation_pinn.voltage_training import circuit_from_checkpoint
from training_setup import apply_report_pcd, build_config
from validation.fitting.learnability import percent_error, scores
from validation.physics.synthetic_data import gaussian_profile

SIZES = (6, 10, 20, 50, 100, 180)
METADATA = ['case_id', 'family_id', 'split', 'bias_v', 'dose_rate_rad_s',
            'exposure_s', 'load_ohm', 'diode', 'area_cm2', 'samples', 'synthetic', 'file']


def checked_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('Use a fresh study name, not a path')
    return name


def exact_profile(exposure_s, *, family_id=''):
    """The exact 601-knot forcing used by the existing synthetic generator."""
    (time, fraction), origin = gaussian_profile(exposure_s)
    return RadiationProfile(time, fraction, origin, audit={
        'source': 'synthetic_data.gaussian_profile', 'synthetic': True,
        'family_id': family_id, 'diode_response_read': False,
        'response_selected_shift_s': 0., 'physical_time_zero': 'incident Gaussian peak',
        'forcing': 'PWL Gaussian truncated at +/-3 FWHM; exact generator knots',
    }).to_dict()


def load_pool(pool, *, root=PROJECT_ROOT):
    """Read conditions and time/radiation only; never index voltage statistics."""
    base = Path(root) / 'results' / checked_name(pool)
    manifest = json.loads((base / 'manifest.json').read_text())
    if manifest.get('kind') != 'synthetic_deterministic_dataset' or manifest.get('status') != 'completed':
        raise ValueError('Require a completed, explicitly synthetic pool')
    if manifest.get('config', {}).get('end_us') != 12.:
        raise ValueError('This declared learning curve requires the 12-microsecond synthetic pool')
    from project_paths import circuit_library
    library = circuit_library(root)
    expected_library = manifest.get('source_sha256', {}).get(str(library.relative_to(root)))
    if not expected_library or sha256(library) != expected_library:
        raise ValueError('Synthetic pool and current circuit library differ; use a compatible declared study')
    checksums = json.loads((base / 'checksums.json').read_text())
    for relative in ('manifest.json', 'index.csv'):
        if checksums.get(relative) != sha256(base / relative):
            raise ValueError('Synthetic pool metadata changed since generation')
    frame = pd.read_csv(base / 'index.csv', usecols=METADATA)
    if len(frame) != 200 or frame.case_id.duplicated().any():
        raise ValueError('This protocol requires 200 unique simulated waveforms')
    if not frame.synthetic.astype(str).str.lower().eq('true').all():
        raise ValueError('The pool must contain only declared synthetic cases')
    if set(frame.diode) != {'SMAJ400A'}:
        raise ValueError('Keep the controlled cohort within SMAJ400A')
    shots, profiles, rows = {}, {}, frame.to_dict('records')
    for row in rows:
        path = (base / row['file']).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            raise ValueError('Synthetic waveform path escapes its saved pool')
        if row['file'] not in checksums:
            raise ValueError('Synthetic waveform has no saved checksum')
        identity = row['case_id']
        shot = Shot(identity, row['diode'], path, 'time_s', 'voltage_v',
            row['dose_rate_rad_s'], row['exposure_s'], row['bias_v'], row['load_ohm'],
            trigger_s=0., polarity=1., trigger_verified=True,
            provenance={'target_kind': 'synthetic', 'family_id': row['family_id'],
                        'pool': pool, 'real_response_calibration': False,
                        'expected_sha256': checksums.get(row['file'])})
        # These columns are permitted known inputs, even for fixed test cases.
        inputs = pd.read_csv(path, usecols=['time_s', 'radiation_dose_rate_rad_s'])
        profile = exact_profile(shot.exposure_s, family_id=row['family_id'])
        times = inputs.time_s.to_numpy(dtype=float)
        if len(times) != row['samples'] or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
            raise ValueError('Synthetic input time grid is invalid')
        if not np.allclose([times[0], times[-1]], [-.2e-6, 12e-6], rtol=0., atol=1e-15):
            raise ValueError('Synthetic time bounds differ from the declared scoring interval')
        expected = shot.dose_rate_rad_s * np.interp(times - profile['time_origin_s'],
            profile['time_s'], profile['fraction'], left=0., right=0.)
        observed = inputs.radiation_dose_rate_rad_s.to_numpy(dtype=float)
        if not np.allclose(observed, expected, rtol=1e-10, atol=1e-10):
            raise ValueError('Synthetic irradiation does not match the exact declared Gaussian')
        shots[identity], profiles[identity] = shot, profile
    return rows, shots, profiles, {
        'pool': pool, 'manifest_sha256': sha256(base / 'manifest.json'),
        'index_sha256': sha256(base / 'index.csv'),
        'checksums_sha256': sha256(base / 'checksums.json'),
        'expected_waveform_sha256': checksums, 'generator': manifest,
        'input_columns_read': ['time_s', 'radiation_dose_rate_rad_s'],
        'response_columns_read_before_prediction': [],
    }


def split_design(rows, *, seed=1729, sizes=SIZES):
    """Keep paired load siblings together and reserve the supplied test families."""
    families = {}
    for row in rows:
        families.setdefault(row['family_id'], []).append(row)
    if len(families) != 100:
        raise ValueError('Expected 100 paired families')
    for identity, pair in families.items():
        if len(pair) != 2 or {float(r['load_ohm']) for r in pair} != {81.3, 1e6}:
            raise ValueError('Each family must retain both load siblings')
        if len({r['split'] for r in pair}) != 1 or len({r['bias_v'] for r in pair}) != 1:
            raise ValueError('Sibling split and bias must agree')
    test = sorted(k for k, pair in families.items() if pair[0]['split'] == 'test')
    eligible = sorted(set(families) - set(test))
    if len(test) != 10 or len(eligible) != 90:
        raise ValueError('Expected 10 independent test families and 90 eligible families')
    if any(n % 2 or n < 2 or n > 180 for n in sizes):
        raise ValueError('Training sizes must preserve whole two-waveform families')
    # Shuffle within bias groups, then interleave: no response-dependent subset choice.
    rng = np.random.default_rng(seed)
    strata = []
    for bias in (0., -5.25):
        group = [k for k in eligible if families[k][0]['bias_v'] == bias]
        rng.shuffle(group)
        strata.append(group)
    order = []
    while any(strata):
        for group in strata:
            if group:
                order.append(group.pop())
    cases = lambda ids: [r['case_id'] for k in ids for r in sorted(families[k], key=lambda r:r['load_ohm'])]
    test_cases = cases(test)
    subsets = [{'training_experiments': n, 'training_families': order[:n//2],
                'training_case_ids': cases(order[:n//2])} for n in sizes]
    for subset in subsets:
        if set(subset['training_case_ids']) & set(test_cases):
            raise ValueError('Family leakage into evaluation set')
    return {'seed': seed, 'test_families': test, 'test_case_ids': test_cases,
        'eligible_families': order, 'subsets': subsets,
        'split_rule': 'Preserve supplied test families; original train+validation are eligible for training',
        'requested_smallest_size': 5, 'actual_smallest_size': 6,
        'smallest_size_reason': 'Two-load siblings stay together; five waveforms would split a family'}


def learned_state_hash(checkpoint):
    """Fingerprint learned state independently of a new permitted input profile."""
    digest = hashlib.sha256()
    for key, tensor in sorted(checkpoint['model_state'].items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(key.encode()); digest.update(array.dtype.str.encode())
        digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    for key in ('model_config', 'preprocessing', 'source_calibration', 'training_shots',
                'training_file_sha256', 'baseline', 'feature_names', 'circuit_model', 'run_config'):
        if key in checkpoint:
            digest.update(json.dumps(checkpoint[key], sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


def freeze_case(parent_checkpoint, shot, profile, destination, *, parent_path):
    """Freeze new known inputs against identical weights; never fit or read voltage."""
    checkpoint = deepcopy(parent_checkpoint)
    expected = learned_state_hash(parent_checkpoint)
    input_time = load_time_grid(shot)
    config = checkpoint['run_config']
    selected = input_time[select_time_indices(input_time, shot.exposure_s, config['prediction_grid_points'])]
    circuit = circuit_from_checkpoint(checkpoint)
    grid = circuit.integration_grid(selected, shot.exposure_s,
        **radiation_grid_options(RadiationProfile.from_dict(profile)))
    checkpoint['heldout_conditions'] = known_shot(shot)
    checkpoint['requested_time_s'] = grid.tolist()
    checkpoint['radiation_profiles'][shot.shot_id] = profile
    checkpoint['prediction_inputs_scope'] = 'Known synthetic Gaussian forcing and scalar conditions only'
    checkpoint['prediction_grid'] = {'original_distinct_times': len(input_time),
        'exported_times': len(grid), 'method': 'Input-only bounded grid plus circuit integration knots'}
    checkpoint['time_transform']['trigger_s'] = 0.
    checkpoint['input_capsule'] = {'parent_checkpoint_sha256': sha256(parent_path),
        'learned_state_sha256': expected, 'trained_again': False,
        'meaning': 'Only known conditions, requested times and independent radiation profile differ'}
    checkpoint['model_sha256'] = semantic_model_hash(checkpoint)
    if learned_state_hash(checkpoint) != expected:
        raise RuntimeError('Inference capsule changed learned parameters or preprocessing')
    destination = safe_output(destination)
    destination.mkdir(parents=True, exist_ok=False)
    save_checkpoint(destination / 'checkpoint.pt', checkpoint)
    time, current, baseline = predict_checkpoint(checkpoint)
    _, _, voltage = predict_voltage_checkpoint(checkpoint)
    np.savez_compressed(destination / 'prediction.npz', time_s=time, current_a=current,
                        baseline_a=baseline, voltage_v=voltage)
    np.savetxt(destination / 'prediction.csv', np.column_stack((time, current, baseline, voltage)),
        delimiter=',', header='physical_time_s,pinn_current_A,baseline_current_A,surrogate_voltage_V', comments='')
    write_json(destination / 'circuit_model.json', checkpoint['circuit_model'])
    freeze_native_prediction(destination)
    return destination


def evaluate_case(shot, directory, barrier):
    """This function is called only after the complete fixed test set is frozen."""
    saved = json.loads(Path(barrier).read_text())
    if shot.shot_id not in saved['test_cases'] or saved['status'] != 'all_test_predictions_frozen':
        raise ValueError('Fixed test-set prediction barrier is missing')
    for path, digest in saved['frozen_sha256'].items():
        if sha256(PROJECT_ROOT / path) != digest:
            raise ValueError('Prediction barrier was changed before evaluation')
    verify_frozen(directory)
    time, target = load_response(shot)
    target = target * shot.polarity
    row = {'shot_id': shot.shot_id, 'family_id': shot.provenance['family_id'],
        'status': 'completed', 'backend': 'Native differentiable circuit',
        'heldout_nrmse_pct': None, 'prompt_nrmse_pct': None, 'pulse_nrmse_pct': None,
        'target_file_sha256': sha256(shot.csv_path)}
    expected = shot.provenance.get('expected_sha256')
    if expected is not None and row['target_file_sha256'] != expected:
        raise ValueError('Synthetic test waveform differs from the frozen pool manifest')
    with np.load(directory / 'prediction.npz') as values:
        tolerance = 32*np.finfo(float).eps*max(abs(time).max(), 1e-12)
        if time[0] < values['time_s'][0]-tolerance or time[-1] > values['time_s'][-1]+tolerance:
            raise ValueError('Native prediction does not cover the full synthetic target')
        native = np.interp(time, values['time_s'], values['voltage_v'])
    row['native_heldout_nrmse_pct'] = percent_error(target, native)
    prompt = (time >= -.2e-6) & (time <= 1e-6)
    summary = scores(time, target, native, shot.exposure_s)
    row.update(heldout_nrmse_pct=summary['nrmse_pct'],
        prompt_nrmse_pct=percent_error(target[prompt], native[prompt]),
        pulse_nrmse_pct=summary['pulse_nrmse_pct'], pulse=summary['pulse'],
        metric_samples=len(time), time_bounds_s=[float(time[0]), float(time[-1])])
    write_json(directory / 'learning_curve_result.json', row)
    return row


def run_point(job):
    """One trained checkpoint; every test response is excluded from its fit."""
    shots, profiles, subset, test_ids, config, folder, repeat = job
    folder = Path(folder)
    point = {'training_experiments': subset['training_experiments'], 'repeat': repeat,
        'seed': config.seed, 'status': 'failed', 'heldout_nrmse_pct': None,
        'prompt_nrmse_pct': None, 'pulse_nrmse_pct': None,
        'training_case_ids': subset['training_case_ids'], 'test_case_ids': test_ids,
        'test_families': sorted({shots[k].provenance['family_id'] for k in test_ids}),
        'training_families': subset['training_families'], 'valid_cases': 0, 'total_cases': len(test_ids)}
    try:
        torch.set_num_threads(1)
        train_ids = subset['training_case_ids']
        for identity in train_ids:
            expected = shots[identity].provenance.get('expected_sha256')
            if expected is not None and sha256(shots[identity].csv_path) != expected:
                raise ValueError('Synthetic training waveform differs from the frozen pool manifest')
        if set(train_ids) & set(test_ids):
            raise ValueError('Evaluation cases must be completely excluded from training')
        cohort_ids = train_ids + [test_ids[0]]
        train_fold([shots[k] for k in cohort_ids], test_ids[0], config, folder / 'model',
            radiation_profiles={k: profiles[k] for k in cohort_ids}, export_source=False)
        freeze_native_prediction(folder / 'model')
        parent_path = folder / 'model' / 'checkpoint.pt'
        checkpoint = load_checkpoint(parent_path)
        if set(checkpoint['training_shots']) != set(train_ids):
            raise ValueError('Checkpoint training membership differs from declared subset')
        point['parent_checkpoint_sha256'] = sha256(parent_path)
        point['learned_state_sha256'] = learned_state_hash(checkpoint)
        frozen = {}
        for identity in test_ids:
            directory = freeze_case(checkpoint, shots[identity], profiles[identity],
                folder / 'predictions' / identity, parent_path=parent_path)
            path = directory / 'frozen.json'
            frozen[str(path.relative_to(PROJECT_ROOT))] = sha256(path)
        barrier = folder / 'prediction_barrier.json'
        write_json(barrier, {'status': 'all_test_predictions_frozen',
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'test_cases': test_ids, 'frozen_sha256': frozen,
            'parent_checkpoint_sha256': sha256(parent_path),
            'test_voltages_opened_before_barrier': False})
        rows = [evaluate_case(shots[k], folder / 'predictions' / k, barrier) for k in test_ids]
        for field in ('heldout_nrmse_pct', 'prompt_nrmse_pct', 'pulse_nrmse_pct'):
            values = [r[field] for r in rows if r.get(field) is not None]
            point[field] = float(np.mean(values)) if values else None
            point[field.replace('_nrmse_pct', '_valid_count')] = len(values)
        point['valid_cases'] = sum(r['heldout_nrmse_pct'] is not None for r in rows)
        point['status'] = 'completed' if point['valid_cases'] == len(test_ids) else 'partial'
        point['available_case_mean_nrmse_pct'] = point['heldout_nrmse_pct']
        if point['valid_cases'] != len(test_ids):
            # A partial subset is not comparable to the fixed 20-case curve.
            point['heldout_nrmse_pct'] = None
        point['rows'] = rows
        point['prediction_barrier_sha256'] = sha256(barrier)
        point['prediction_barrier_path'] = str(barrier.relative_to(folder.parents[1]))
        point['checkpoint_path'] = str(parent_path.relative_to(folder.parents[1]))
        point['pulse_valid_cases'] = sum(r['pulse_nrmse_pct'] is not None for r in rows)
        point['prompt_valid_cases'] = sum(r['prompt_nrmse_pct'] is not None for r in rows)
        if sha256(parent_path) != point['parent_checkpoint_sha256']:
            raise RuntimeError('Trained checkpoint changed during inference')
    except Exception as error:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'failure.log').write_text(traceback.format_exc())
        point['error'] = f'{type(error).__name__}: {error}'
    write_json(folder / 'learning_curve_point.json', point)
    return point


def _worker_initialize():
    # The parent terminates and joins the full pool on cancellation.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run(name, *, pool='synthetic_smaj400a_200_20261101', epochs=100, workers=4,
        seed=1729, repeats=1, sizes=SIZES):
    checked_name(name)
    if min(epochs, workers, repeats) < 1:
        raise ValueError('Use positive training budgets, workers and repeats')
    output = safe_output(PROJECT_ROOT / 'results' / name)
    if output.exists():
        raise FileExistsError('Choose a fresh study name; existing outputs are immutable')
    rows, shots, profiles, source = load_pool(pool)
    designs = [split_design(rows, seed=seed+r, sizes=sizes) for r in range(repeats)]
    if any(d['test_case_ids'] != designs[0]['test_case_ids'] for d in designs):
        raise RuntimeError('Evaluation set changed between repeats')
    config = apply_report_pcd(build_config('full', epochs=epochs))
    config.physics_weight = .1
    output.mkdir(parents=True)
    from project_paths import source_files
    files = set(source_files(PROJECT_ROOT)); files.add(Path(__file__).resolve())
    hashes = {}
    for path in sorted(files):
        relative = path.relative_to(PROJECT_ROOT)
        destination = output / 'executed_source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        hashes[str(relative)] = sha256(path)
    protocol = {'kind': 'synthetic_fixed_test_learning_curve', 'pool': pool,
        'seed': seed, 'repeats': repeats, 'epochs': epochs, 'lambda': .1,
        'architecture': '8 hidden layers x 8 neurons', 'run_config': asdict(config),
        'metric_window': 'Full synthetic record: -0.2 to 12 microseconds',
        'time_bounds_s': [-.2e-6, 12e-6],
        'test_case_ids': designs[0]['test_case_ids'],
        'training_pool_ids': sorted(set(shots) - set(designs[0]['test_case_ids'])),
        'family_by_id': {r['case_id']: r['family_id'] for r in rows},
        'prompt_window_s': [-.2e-6, 1e-6], 'normalization': 'reference peak-to-peak in each scoring interval',
        'training_backend': 'native differentiable circuit', 'heldout_backend': 'native differentiable circuit',
        'split': designs, 'source_pool': source, 'source_sha256': hashes,
        'limitations': ['Simulator approximation only; not real experimental accuracy.',
            'Full-record error includes quiet tails; report the fixed prompt window separately.',
            'The fixed 100-update budget may underfit larger cohorts; one seed cannot establish convergence.',
            'No variability bar is defined for a single repeat.',
            'First requested size 5 becomes 6 to preserve two-load families.']}
    document = {'schema_version': 1, 'status': 'running',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'protocol': protocol,
        'single': {'status': 'not_evaluated', 'results': []},
        'synthetic_loocv': {'status': 'not_evaluated', 'configs': []},
        'learning_curve': {'status': 'running', 'points': [], 'protocol': protocol,
            'reason': 'Existing 200-case Gaussian-input pool at 81.3 ohms and 1 Mohm; fixed 20-case test set, not LOOCV. Distinct from the 21 recorded-PCD synthetic control.'}}
    write_json(output / 'learnability.json', document)
    jobs = [(shots, profiles, subset, design['test_case_ids'], replace(config, seed=seed+r),
             output / f'repeat_{r}' / f'train_{subset["training_experiments"]}', r)
            for r, design in enumerate(designs) for subset in design['subsets']]
    process_pool = multiprocessing.get_context('spawn').Pool(
        processes=min(workers, len(jobs)), initializer=_worker_initialize, maxtasksperchild=1)
    try:
        for point in process_pool.imap_unordered(run_point, jobs, chunksize=1):
            document['learning_curve']['points'].append(point)
            document['learning_curve']['points'].sort(key=lambda p:(p['training_experiments'], p['repeat']))
            write_json(output / 'learnability.json', document)
            print(f'Learning curve: {point["training_experiments"]} training cases, repeat {point["repeat"]}: {point["status"]}', flush=True)
        process_pool.close()
        process_pool.join()
        complete = len(document['learning_curve']['points']) == len(jobs) and all(
            p['status'] == 'completed' for p in document['learning_curve']['points'])
        document['status'] = document['learning_curve']['status'] = 'completed' if complete else 'partial'
    except BaseException as error:
        process_pool.terminate()
        process_pool.join()
        document['status'] = document['learning_curve']['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        document['learning_curve']['error'] = f'{type(error).__name__}: {error}'
        write_json(output / 'learnability.json', document)
        raise
    write_json(output / 'learnability.json', document)
    return output


# Public name used by the existing learnability shortcut.
run_curve = run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study')
    parser.add_argument('--pool', default='synthetic_smaj400a_200_20261101')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args(argv)
    try:
        output = run(args.study, pool=args.pool, epochs=args.epochs, workers=args.workers,
            seed=args.seed, repeats=args.repeats)
    except (ValueError, OSError, RuntimeError) as error:
        print(f'Learning curve stopped: {error}', flush=True)
        return 2
    print(f'Learning curve results: {output}', flush=True)
    return 0 if json.loads((output/'learnability.json').read_text())['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
