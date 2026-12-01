"""Paired whole-condition LOOCV on measured and fixed DPM targets.

Each fold excludes both targets of one condition. The unchanged PINN trains on
40 target records from the other 20 conditions. Workers execute captured source;
all predictions freeze before the parent evaluates either excluded response.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd

from experimental_setup.experiments import get_experiments
from radiation_pinn import pipeline
from radiation_pinn.data import Shot, load_response, load_time_grid
from radiation_pinn.radiation_input import RadiationProfile
from training_setup import apply_report_pcd, build_config
from validation.fitting.learnability import reference_baseline, reuse_reference
from validation.physics.barephysics.pcd_source import load_profile

ROOT = pipeline.PROJECT_ROOT
KIND = 'paired-measured-dpm-loocv-v1'
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
REQUEST_GRID_POLICY = 'paired-measured-grid-support-envelope-v1'


def paired_requested_times(measured, synthetic):
    """Use known measured timestamps with endpoints covering both targets.

    The generated CSV may round copies of the measured timestamps. Unioning
    those copies creates artificial, arbitrarily small circuit timesteps. The
    measured interior is authoritative; only support endpoints expand. Scoring
    interpolates the one frozen prediction to each original reference grid.
    """
    grids = [np.asarray(values, dtype=np.float64) for values in (measured, synthetic)]
    for values in grids:
        if (values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all()
                or np.any(np.diff(values) <= 0)):
            raise ValueError('Paired requested times must be finite and strictly increasing')
    result = grids[0].copy()
    result[0] = min(values[0] for values in grids)
    result[-1] = max(values[-1] for values in grids)
    return result


def paired_training_records(real, synthetic, heldout_id):
    """No target-origin feature is added; aliases identify training records only."""
    ids = [s.shot_id for s in real]
    other = {s.shot_id: s for s in synthetic}
    if len(set(ids)) != len(ids) or set(ids) != set(other) or len(synthetic) != len(ids):
        raise ValueError('Measured and synthetic cohorts must have matching unique conditions')
    if heldout_id not in ids or len(ids) < 2:
        raise ValueError('Paired exclusion needs a known condition and training pairs')
    fields = ('diode', 'dose_rate_rad_s', 'exposure_s', 'bias_v', 'load_ohm',
              'trigger_s', 'polarity', 'time_col', 'response_col', 'trigger_verified')
    records, membership = [], {}
    for shot in real:
        generated = other[shot.shot_id]
        if any(getattr(shot, key) != getattr(generated, key) for key in fields):
            raise ValueError('Paired targets have different known conditions')
        if shot.shot_id == heldout_id:
            continue
        for kind, target in (('measured', shot), ('synthetic', generated)):
            alias = shot.shot_id + '_' + kind
            records.append(replace(target, shot_id=alias))
            membership[alias] = dict(condition_id=shot.shot_id, target_kind=kind)
    return records, membership


@contextmanager
def excluded_response_guard(shots):
    """Fail closed if worker CSV loading requests either excluded voltage."""
    original = pd.read_csv
    blocked = {s.csv_path.resolve(): {s.time_col, 'time2', 'PCD3_B'} for s in shots}
    audit = dict(excluded_response_reads=0, permitted_input_reads=0)
    def guarded(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).resolve() in blocked:
            columns = kwargs.get('usecols')
            if not isinstance(columns, (list, tuple, set)) or not set(columns) <= blocked[Path(path).resolve()]:
                audit['excluded_response_reads'] += 1
                raise ValueError('Excluded measured/synthetic voltage cannot be read before freeze')
            audit['permitted_input_reads'] += 1
        return original(path, *args, **kwargs)
    pd.read_csv = guarded
    try:
        yield audit
    finally:
        pd.read_csv = original


def train_pair(real, synthetic, heldout_id, config, fold, profiles, *, root=ROOT):
    """Train/freeze only. This function never scores either held-out target."""
    fold = pipeline.safe_output(fold, root)
    if fold.exists():
        raise FileExistsError('Fresh paired fold required')
    fold.mkdir(parents=True)
    heldout = next(s for s in real if s.shot_id == heldout_id)
    generated = next(s for s in synthetic if s.shot_id == heldout_id)
    admitted, membership = paired_training_records(real, synthetic, heldout_id)
    with excluded_response_guard((heldout, generated)) as access:
        times = paired_requested_times(load_time_grid(heldout), load_time_grid(generated))
        grid_file = fold / 'requested_times.csv'
        pd.DataFrame({heldout.time_col: times + heldout.trigger_s}).to_csv(grid_file, index=False, float_format='%.17g')
        requested = replace(heldout, csv_path=grid_file)
        selected_profiles = {alias: profiles[value['condition_id']] for alias, value in membership.items()}
        selected_profiles[heldout_id] = profiles[heldout_id]
        # Pass the declared input coordinates without a second CSV parse. A
        # round trip can move an endpoint inward by several floating-point ulps.
        # Each worker is an isolated process; this adapter affects only known
        # requested times and restores the ordinary loader before returning.
        original_loader = pipeline.load_time_grid
        def requested_grid(shot):
            return times.copy() if shot.shot_id == heldout_id else original_loader(shot)
        with patch.object(pipeline, 'load_time_grid', side_effect=requested_grid):
            pipeline.train_fold(admitted + [requested], heldout_id, config, fold,
                                root=root, radiation_profiles=selected_profiles, export_source=False)
        pipeline.freeze_native_prediction(fold, root=root)
        frozen = pipeline.verify_native_frozen(fold, root=root)
    if set(frozen['training_shots']) != set(membership):
        raise ValueError('Frozen training membership differs from paired exclusion')
    receipt = dict(kind=KIND, heldout_condition=heldout_id,
                   excluded_target_kinds=['measured', 'synthetic'],
                   training_records=membership, training_condition_count=len(real)-1,
                   training_record_count=len(admitted), response_access=access,
                   frozen_sha256=pipeline.sha256(fold/'frozen.json'),
                   requested_times_sha256=pipeline.sha256(grid_file),
                   requested_times_policy=REQUEST_GRID_POLICY,
                   status='both_targets_excluded_and_prediction_frozen')
    pipeline.write_json(fold/'paired_freeze.json', receipt)
    return receipt


def worker(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    real = [Shot(**s) for s in spec['real']]
    synthetic = [Shot(**s) for s in spec['synthetic']]
    train_pair(real, synthetic, spec['heldout_id'], pipeline.RunConfig(**spec['config']),
               spec['fold'], spec['profiles'], root=Path(spec['root']))


def verify_study(study, *, root=ROOT):
    """Verify every paired freeze and captured source before target access."""
    study = pipeline.safe_output(study, root)
    document = json.loads((study/'mixed_data.json').read_text())
    if document.get('kind') != KIND:
        raise ValueError('Expected a paired mixed-data study')
    protocol = document['protocol']
    ids = protocol['cohort_shot_ids']
    if (not isinstance(ids, list) or not all(isinstance(s, str) and re.fullmatch(r'shot[0-9]+', s) for s in ids)
            or len(set(ids)) != len(ids) or len(ids) < 2
            or protocol.get('training_conditions_per_fold') != len(ids)-1
            or protocol.get('training_records_per_fold') != 2*(len(ids)-1)
            or protocol.get('target_weights') != {'measured': .5, 'synthetic': .5}
            or protocol.get('heldout_pair') is not True or protocol.get('target_origin_feature') is not False):
        raise ValueError('Invalid paired cohort')
    config = protocol['run_config']
    if config.get('epochs') != protocol['epochs']:
        raise ValueError('Declared update budgets differ')
    sources = document['source_sha256']
    if not isinstance(sources, dict) or not sources:
        raise ValueError('Missing captured training sources')
    for name, digest in sources.items():
        path = study/'executed_source'/name
        if (Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink()
                or not path.resolve().is_relative_to(study/'executed_source') or pipeline.sha256(path) != digest):
            raise ValueError('Executed mixed-study source changed')
    library = study/'executed_source/experimental_setup/netlists/3Diodes.lib'
    if library.is_symlink() or not library.resolve().is_relative_to(study/'executed_source'):
        raise ValueError('Invalid captured circuit library')
    library_hash = pipeline.sha256(library)
    targets = {}
    for kind, field in (('measured', 'measured_shots'), ('synthetic', 'synthetic_shots')):
        shots = [Shot(**s) for s in protocol[field]]
        if len(shots) != len(ids) or {s.shot_id for s in shots} != set(ids):
            raise ValueError('Declared paired targets differ from cohort')
        targets[kind] = {s.shot_id: s for s in shots}
    for identity in ids:
        measured = pipeline.known_shot(targets['measured'][identity])
        synthetic = pipeline.known_shot(targets['synthetic'][identity])
        # Source provenance intentionally identifies the generated target;
        # it is not an input feature or a changed experimental condition.
        if {k: v for k, v in measured.items() if k != 'provenance'} != {k: v for k, v in synthetic.items() if k != 'provenance'}:
            raise ValueError('Paired target conditions differ')
    identities = {}
    expected_profiles = None
    for identity in ids:
        fold = study/'folds'/identity
        frozen = pipeline.verify_native_frozen(fold, root=root)
        paired = json.loads((fold/'paired_freeze.json').read_text())
        spec = json.loads((study/'jobs'/f'{identity}.json').read_text())
        expected = {s+'_'+kind for s in ids if s != identity for kind in ('measured', 'synthetic')}
        membership = paired['training_records']
        if (paired.get('kind') != KIND or paired['heldout_condition'] != identity
                or set(membership) != expected or set(frozen['training_shots']) != expected
                or len(frozen['training_shots']) != len(expected)
                or frozen['heldout_id'] != identity
                or frozen['completed_epochs'] != protocol['epochs']
                or paired.get('excluded_target_kinds') != ['measured', 'synthetic']
                or paired.get('training_condition_count') != len(ids)-1
                or paired.get('training_record_count') != len(expected)
                or paired['response_access']['excluded_response_reads'] != 0
                or paired['frozen_sha256'] != pipeline.sha256(fold/'frozen.json')
                or paired['requested_times_sha256'] != pipeline.sha256(fold/'requested_times.csv')):
            raise ValueError('Paired exclusion or freeze identity changed')
        if (protocol.get('requested_times_policy') is not None
                and (protocol['requested_times_policy'] != REQUEST_GRID_POLICY
                     or paired.get('requested_times_policy') != REQUEST_GRID_POLICY)):
            raise ValueError('Paired requested-time policy changed')
        for alias, row in membership.items():
            if (row['condition_id'] not in set(ids)-{identity} or row['target_kind'] not in targets
                    or alias != row['condition_id']+'_'+row['target_kind']):
                raise ValueError('Held-out condition leaked into paired membership')
        checkpoint = pipeline.load_checkpoint(fold/'checkpoint.pt')
        if checkpoint['reproducibility']['source_sha256'] != sources:
            raise ValueError('Worker did not execute the captured source inventory')
        if (checkpoint['run_config'] != config or spec['config'] != config
                or checkpoint['completed_epochs'] != protocol['epochs'] or spec['heldout_id'] != identity
                or len(checkpoint['training_shots']) != len(expected) or set(checkpoint['training_shots']) != expected
                or set(checkpoint['training_file_sha256']) != expected):
            raise ValueError('Checkpoint settings or paired training membership changed')
        known = pipeline.known_shot(targets['measured'][identity])
        if (checkpoint['heldout_conditions'] != known or frozen['prediction_inputs'] != known
                or checkpoint['model_sha256'] != frozen['model_sha256']):
            raise ValueError('Held-out known inputs or model identity changed')
        if (checkpoint['circuit_model'] != frozen['circuit_model']
                or checkpoint['circuit_model'] != json.loads((fold/'circuit_model.json').read_text())
                or checkpoint['circuit_model']['library_sha256'] != library_hash
                or pipeline.sha256(fold/'3Diodes.lib') != library_hash):
            raise ValueError('Frozen circuit differs from captured library')
        conditions = checkpoint['training_conditions']
        if len(conditions) != len(expected) or {s['shot_id'] for s in conditions} != expected:
            raise ValueError('Checkpoint training conditions differ from paired membership')
        by_alias = {s['shot_id']: s for s in conditions}
        for alias, row in membership.items():
            expected_condition = pipeline.known_shot(targets[row['target_kind']][row['condition_id']])
            if by_alias[alias] != {**expected_condition, 'shot_id': alias}:
                raise ValueError('Checkpoint training conditions changed')
        for kind, field in (('measured', 'real'), ('synthetic', 'synthetic')):
            job_shots = [Shot(**s) for s in spec[field]]
            if (len(job_shots) != len(ids) or {s.shot_id for s in job_shots} != set(ids)
                    or any(s.to_dict() != targets[kind][s.shot_id].to_dict() for s in job_shots)):
                raise ValueError('Worker target identities differ from protocol')
        profiles = spec['profiles']
        if set(profiles) != set(ids) or (expected_profiles is not None and profiles != expected_profiles):
            raise ValueError('Worker independent radiation inputs differ across folds')
        expected_profiles = profiles
        selected_profiles = {alias: profiles[row['condition_id']] for alias, row in membership.items()}
        selected_profiles[identity] = profiles[identity]
        if checkpoint['radiation_profiles'] != selected_profiles:
            raise ValueError('Checkpoint independent radiation inputs differ from declared job')
        for name in (*frozen['files'], 'frozen.json', 'paired_freeze.json', 'requested_times.csv'):
            identities[f'folds/{identity}/{name}'] = pipeline.sha256(fold/name)
    if bool(document.get('inference_replay')) != (study/'replay_manifest.json').exists():
        raise ValueError('Mixed replay declaration or lineage manifest is missing')
    if document.get('inference_replay'):
        from .mixed_replay import verify_replay_lineage
        identities.update(verify_replay_lineage(study, document, root=root))
    return document, identities


def score_study(study, *, root=ROOT):
    from GUI.comparison_metrics import aggregate, metric_bundle
    from radiation_pinn.sampling import select_time_indices
    document, identities = verify_study(study, root=root)
    study = Path(study)
    if (study/'metrics.json').exists():
        raise FileExistsError('Already scored; historical mixed results cannot be refreshed')
    pipeline.write_json(study/'prediction_barrier.json', dict(kind=KIND, files=identities,
        status='all_paired_predictions_frozen_before_scoring'))
    real = [Shot(**s) for s in document['protocol']['measured_shots']]
    synthetic = [Shot(**s) for s in document['protocol']['synthetic_shots']]
    datasets = []
    for kind, shots in (('measured', real), ('synthetic', synthetic)):
        rows = []
        for shot in shots:
            fold = study/'folds'/shot.shot_id
            with np.load(fold/'prediction.npz', allow_pickle=False) as saved:
                pt, pv = saved['time_s'].copy(), saved['voltage_v'].copy()
            t, y = load_response(shot)
            y = y * shot.polarity
            bundle = metric_bundle(t, y, pt, pv, exposure_s=shot.exposure_s,
                                   trigger_verified=shot.trigger_verified)
            if not bundle['coverage']['full_record']:
                raise ValueError('Frozen prediction does not cover an excluded target')
            def curve(times, values):
                indices = select_time_indices(times, shot.exposure_s, 2000)
                return dict(time_s=times[indices].tolist(), voltage_v=values[indices].tolist())
            row = dict(shot_id=shot.shot_id, backend='native', target_kind=kind,
                status='completed', conditions=pipeline.known_shot(shot), metrics=bundle,
                measured=curve(t, y), prediction=curve(pt, pv),
                computation_cost=dict(value=None, status='profile_separately_after_freeze'),
                provenance=dict(frozen_sha256=identities[f'folds/{shot.shot_id}/frozen.json'],
                    prediction_sha256=identities[f'folds/{shot.shot_id}/prediction.npz'],
                    response_sha256_after_freeze=pipeline.sha256(shot.csv_path)))
            rows.append(row)
            pipeline.write_json(fold/f'metrics_{kind}.json', row)
        datasets.append(dict(id='mixed_pinn_'+kind, label='Mixed-data PINN vs '+kind,
            source_study=study.name, model_family='mixed_pinn', role='paired_condition_loocv',
            cohort_size=len(shots), rows=rows, summary={'native': aggregate([r['metrics'] for r in rows], expected=len(shots))}))
    payload = dict(kind=KIND, status='completed', datasets=datasets, prediction_backend='native',
                   note='Both target versions excluded together; same frozen prediction scored against each target separately.')
    pipeline.write_json(study/'metrics.json', payload)
    flat = []
    for dataset in datasets:
        for row in dataset['rows']:
            for group in ('full_record', 'complete_first_pulse', 'first_event'):
                record = row['metrics'][group]
                flat.append(dict(shot_id=row['shot_id'], target_kind=row['target_kind'], window=group,
                    **{key: record.get(key) for key in ('nrmse_pct', 'r2', 'peak_error_pct', 'rms_error_pct', 'phase_lag_ns', 'rmse_v', 'mae_v')},
                    window_source=record.get('window_source', group)))
    pd.DataFrame(flat).to_csv(study/'metrics.csv', index=False)
    document.update(status='completed', summary={d['id']:d['summary'] for d in datasets})
    pipeline.write_json(study/'mixed_data.json', document)
    lines = ['# Paired measured + DPM LOOCV', '',
        'One model per excluded condition, trained on both targets from the other conditions. The excluded measured and synthetic responses never enter that model or preprocessing.', '',
        '| Target | Full-record mean | First-response mean | Pulse / step / unavailable |', '|---|---:|---:|---|']
    if document.get('inference_replay'):
        replay = document['inference_replay']
        lines[2:2] = [f"Numerical inference derivative of `{replay['parent_study']}` using `{replay['policy_id']}`.",
                      '', replay['scope'],
                      'The original union-grid predictions and all training artifacts remain preserved. '
                      'All trained state and histories match exactly; only requested-time metadata changes.', '']
    for dataset in datasets:
        scores = dataset['summary']['native']; count = scores['first_event']['window_counts']
        lines.append(f"| {dataset['label']} | {scores['full_record']['nrmse_pct']['mean']:.4f}% | {scores['first_event']['nrmse_pct']['mean']:.4f}% | {count['complete_first_pulse']} / {count['declared_step_fallback']} / {count['unavailable']} |")
    lines += ['', 'Training gives each target record equal weight (50% measured and 50% synthetic), with 128 voltage times and 32 PDE locations per record per update. No target-origin input is supplied. This can require a compromise between incompatible responses at the same known conditions. Relative to a single-target study, each update processes twice as many records.',
              '', f"The fixed {document['protocol']['epochs']:,}-update, one-seed experiment evaluates synthetic augmentation; it is not a convergence claim or evidence of new-device generalization. Computational costs are profiled separately from frozen checkpoints.", '']
    (study/'REPORT.md').write_text('\n'.join(lines))
    files = {p.relative_to(study).as_posix():pipeline.sha256(p) for p in study.rglob('*')
             if p.is_file() and ('executed_source' not in p.relative_to(study).parts) and p.suffix not in ('.log', '.pt')}
    pipeline.write_json(study/'mixed_manifest.json', dict(kind=KIND, artifacts=files,
        source_sha256=document['source_sha256'], prediction_barrier_sha256=pipeline.sha256(study/'prediction_barrier.json')))
    return payload


def verified_metric_datasets(study, *, record=None, root=ROOT):
    """Read completed mixed metrics after freezes, artifacts and targets verify."""
    study = pipeline.safe_output(study, root)
    document, frozen_identities = verify_study(study, root=root)
    if document.get('status') != 'completed':
        raise ValueError('Mixed-data results are not complete')
    manifest = json.loads((study/'mixed_manifest.json').read_text())
    if manifest.get('kind') != KIND or manifest['source_sha256'] != document['source_sha256']:
        raise ValueError('Mixed metric manifest source identity changed')
    ids = document['protocol']['cohort_shot_ids']
    required = {'mixed_data.json', 'metrics.json', 'metrics.csv', 'REPORT.md', 'prediction_barrier.json'}
    required.update(name for name in frozen_identities if not name.endswith('.pt'))
    required.update(f'folds/{identity}/metrics_{kind}.json' for identity in ids for kind in ('measured', 'synthetic'))
    if not required.issubset(manifest['artifacts']):
        raise ValueError('Mixed metric manifest is missing required artifacts')
    paths = [study/'mixed_manifest.json', study/'executed_source/experimental_setup/netlists/3Diodes.lib']
    for name, expected in manifest['artifacts'].items():
        path = study/name
        if (Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink()
                or not path.resolve().is_relative_to(study) or pipeline.sha256(path) != expected):
            raise ValueError('Mixed metric artifact changed')
        paths.append(path)
    for name in document['source_sha256']:
        paths.append(study/'executed_source'/name)
    paths.extend(study/name for name in frozen_identities)
    payload = json.loads((study/'metrics.json').read_text())
    barrier = json.loads((study/'prediction_barrier.json').read_text())
    if (barrier.get('kind') != KIND or barrier.get('status') != 'all_paired_predictions_frozen_before_scoring'
            or barrier.get('files') != frozen_identities
            or manifest.get('prediction_barrier_sha256') != pipeline.sha256(study/'prediction_barrier.json')):
        raise ValueError('Mixed all-fold prediction barrier changed')
    if (payload.get('kind') != KIND or payload.get('status') != 'completed'
            or payload.get('prediction_backend') != 'native'
            or not isinstance(payload.get('datasets'), list) or len(payload['datasets']) != 2):
        raise ValueError('Require exactly two completed native target datasets')
    for dataset, kind, field in zip(payload['datasets'], ('measured', 'synthetic'), ('measured_shots', 'synthetic_shots')):
        shots = {s['shot_id']:Shot(**s) for s in document['protocol'][field]}
        if (dataset['id'] != 'mixed_pinn_'+kind or dataset.get('source_study') != study.name
                or dataset.get('model_family') != 'mixed_pinn' or dataset.get('role') != 'paired_condition_loocv'
                or dataset.get('cohort_size') != len(ids) or len(dataset['rows']) != len(ids)
                or {r['shot_id'] for r in dataset['rows']} != set(shots)):
            raise ValueError('Mixed target dataset membership changed')
        for row in dataset['rows']:
            identity = row['shot_id']
            path = shots[identity].csv_path
            if (row.get('status') != 'completed' or row.get('backend') != 'native' or row.get('target_kind') != kind
                    or row.get('conditions') != pipeline.known_shot(shots[identity])
                    or row['provenance'].get('frozen_sha256') != frozen_identities[f'folds/{identity}/frozen.json']
                    or row['provenance'].get('prediction_sha256') != frozen_identities[f'folds/{identity}/prediction.npz']):
                raise ValueError('Mixed metric row does not bind its native frozen prediction')
            if pipeline.sha256(path) != row['provenance']['response_sha256_after_freeze']:
                raise ValueError('Mixed reference target changed after scoring')
            if row != json.loads((study/'folds'/identity/f'metrics_{kind}.json').read_text()):
                raise ValueError('Mixed metric payload differs from per-fold scores')
            paths.extend((path, study/'folds'/identity/'checkpoint.pt'))
    if record:
        for path in set(paths):
            record(path)
    return payload['datasets']


def run(name, *, epochs=1000, workers=8, baseline_study='learnability_native1000_20261112', root=ROOT, check=False):
    root = Path(root).resolve()
    if not NAME.fullmatch(name) or epochs < 1 or workers < 1:
        raise ValueError('Fresh simple study name and positive budget/workers required')
    output = pipeline.safe_output(root/'results'/('_checks' if check else '')/name, root)
    if output.exists():
        raise FileExistsError('Fresh paired study required')
    real = get_experiments()
    if len(real) != 21:
        raise ValueError('Declared mixed protocol requires all 21 enabled SMAJ400A conditions')
    config = apply_report_pcd(build_config('full', epochs=epochs))
    config.study_notes = 'Paired measured+DPM LOOCV; equal target-record weight; both heldout versions excluded.'
    baseline = reference_baseline(baseline_study, real, config)
    output.mkdir(parents=True)
    synthetic = [reuse_reference(s, output/'synthetic', baseline)[0] for s in real]
    profiles = {s.shot_id:RadiationProfile.from_dict(load_profile(s)).to_dict() for s in real}
    # Both target variants receive the exact same independently recorded input.
    for s in synthetic:
        generated = load_profile(s)
        original = profiles[s.shot_id]
        if any(not np.allclose(generated[k], original[k], rtol=1e-12, atol=1e-18) for k in ('time_s', 'fraction')):
            raise ValueError('Paired targets changed the independent radiation input')
    from project_paths import source_files
    snapshot = output/'executed_source'
    sources = {}
    for path in source_files(root):
        name = path.relative_to(root).as_posix()
        target = snapshot/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        sources[name] = pipeline.sha256(target)
    library = snapshot/'experimental_setup/netlists/3Diodes.lib'
    library.parent.mkdir(parents=True, exist_ok=True)
    library.write_bytes(pipeline.resolve_circuit_library(root=root).read_bytes())
    document = dict(kind=KIND, status='training', created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=sources, protocol=dict(cohort_shot_ids=[s.shot_id for s in real], epochs=epochs,
            seed=config.seed, run_config=asdict(config), baseline_study=baseline_study,
            measured_shots=[s.to_dict() for s in real], synthetic_shots=[s.to_dict() for s in synthetic],
            training_conditions_per_fold=20, training_records_per_fold=40,
            target_weights={'measured':.5, 'synthetic':.5}, heldout_pair=True, target_origin_feature=False,
            preprocessing='Training records only', training_backend='native differentiable circuit'), folds=[])
    document['protocol']['requested_times_policy'] = REQUEST_GRID_POLICY
    pipeline.write_json(output/'mixed_data.json', document)
    specs = []
    for shot in real:
        spec = output/'jobs'/f'{shot.shot_id}.json'
        pipeline.write_json(spec, dict(real=[s.to_dict() for s in real], synthetic=[s.to_dict() for s in synthetic],
            heldout_id=shot.shot_id, config=asdict(config), profiles=profiles,
            root=str(root), fold=str(output/'folds'/shot.shot_id)))
        specs.append((shot.shot_id, spec))
    def execute(item):
        identity, spec = item
        env = {**os.environ, 'PYTHONPATH':str(snapshot), 'PYTHONDONTWRITEBYTECODE':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
        with (output/'jobs'/f'{identity}.log').open('w') as stream:
            process = subprocess.run([sys.executable, '-B', '-m', 'validation.fitting.mixed_data',
                                      '--worker-spec', str(spec)], cwd=snapshot, env=env,
                                     stdout=stream, stderr=subprocess.STDOUT)
        return dict(shot_id=identity, status='frozen' if process.returncode == 0 else 'failed', returncode=process.returncode)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(execute, item) for item in specs]
        for future in as_completed(futures):
            result = future.result(); document['folds'].append(result)
            pipeline.write_json(output/'mixed_data.json', document)
            print(f"{len(document['folds'])}/21 {result['shot_id']} {result['status']}", flush=True)
    if any(row['status'] != 'frozen' for row in document['folds']):
        document['status'] = 'failed'; pipeline.write_json(output/'mixed_data.json', document)
        raise RuntimeError('Some paired folds failed; original logs retained, no heldout scores produced')
    score_study(output, root=root)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', nargs='?')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--baseline-study', default='learnability_native1000_20261112')
    parser.add_argument('--check', action='store_true', help='Put a development smoke study under results/_checks/')
    parser.add_argument('--worker-spec', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_spec:
        worker(args.worker_spec)
    elif args.study:
        print(run(args.study, epochs=args.epochs, workers=args.workers, baseline_study=args.baseline_study, check=args.check))
    else:
        parser.error('A fresh study name is required')


if __name__ == '__main__':
    main()
