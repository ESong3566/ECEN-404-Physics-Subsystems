"""Native PINN comparisons using the fixed 200-case Gaussian DPM bank.

Synthetic holdouts exclude both load siblings. Measured holdouts exclude one
whole experimental shot. Every declared prediction freezes before scoring.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

from experimental_setup.experiments import get_experiments
from PINN.radiation_input import RadiationProfile
from radiation_pinn import pipeline
from radiation_pinn.data import Shot, load_response, load_time_grid
from radiation_pinn.voltage_training import circuit_from_checkpoint
from training_setup import apply_report_pcd, build_config
from validation.fitting.learnability_curve import load_pool, learned_state_hash
from validation.physics.barephysics.pcd_source import load_profile

ROOT = pipeline.PROJECT_ROOT
KIND = 'native-bank200-mixed-loocv-v1'
GROUPS = {
    'synthetic': ('bank200_synthetic', 'PINN trained on DPM bank vs synthetic targets'),
    'mixed_measured': ('bank200_mixed_measured', 'Mixed-data PINN vs measured targets'),
    'mixed_synthetic': ('bank200_mixed_synthetic', 'Mixed-data PINN vs synthetic targets'),
}
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')


def read_json(path):
    return json.loads(Path(path).read_text())


def checked_file_identities(shots):
    """Bind current records to the original synthetic-bank checksums when present."""
    identities = {}
    for identity, shot in shots.items():
        actual = pipeline.sha256(shot.csv_path)
        expected = shot.provenance.get('expected_sha256')
        if expected is not None and actual != expected:
            raise ValueError('Synthetic bank waveform changed since generation: '+identity)
        identities[identity] = actual
    return identities


def design_jobs(real_ids, rows):
    """Declare all 221 fits from known identities, never response values."""
    real_ids = sorted(real_ids)
    if len(real_ids) != 21 or len(set(real_ids)) != 21:
        raise ValueError('Require 21 unique measured shots')
    families = {}
    for row in rows:
        families.setdefault(row['family_id'], []).append(row)
    synthetic_ids = sorted(row['case_id'] for row in rows)
    if len(synthetic_ids) != 200 or len(set(synthetic_ids)) != 200 or len(families) != 100:
        raise ValueError('Require 200 unique synthetic cases in 100 families')
    if set(real_ids) & set(synthetic_ids):
        raise ValueError('Measured and synthetic record identities overlap')
    for family, pair in families.items():
        if len(pair) != 2 or {float(r['load_ohm']) for r in pair} != {81.3, 1e6}:
            raise ValueError('Keep both load siblings in each synthetic family')
        for key in ('bias_v', 'dose_rate_rad_s', 'exposure_s'):
            if len({r[key] for r in pair}) != 1:
                raise ValueError('Synthetic family siblings have different radiation conditions')
    jobs = []
    for group in GROUPS:
        units = real_ids if group == 'mixed_measured' else sorted(families)
        for unit in units:
            test = [unit] if group == 'mixed_measured' else sorted(r['case_id'] for r in families[unit])
            train_synthetic = [k for k in synthetic_ids if k not in test]
            train_real = [] if group == 'synthetic' else [k for k in real_ids if k not in test]
            jobs.append(dict(id=group+'/'+unit, group=group, fold_id=unit,
                train_ids=train_real+train_synthetic, test_ids=test,
                training_measured_count=len(train_real), training_synthetic_count=len(train_synthetic),
                holdout_unit='experimental shot' if group == 'mixed_measured' else 'synthetic family'))
    return jobs


def validate_job(job, shots):
    """Check isolation, including any sibling omitted from an explicit test list."""
    train, test = job['train_ids'], job['test_ids']
    if not train or not test or len(set(train)) != len(train) or len(set(test)) != len(test):
        raise ValueError('Training and excluded identities must be nonempty and unique')
    if set(train) & set(test) or not set(train+test) <= set(shots):
        raise ValueError('Excluded record entered training or an identity is unknown')
    test_families = {shots[k].provenance.get('family_id') for k in test} - {None}
    if any(shots[k].provenance.get('family_id') in test_families for k in train):
        raise ValueError('Excluded synthetic family entered training')


@contextmanager
def excluded_response_guard(shots):
    """Allow only declared input columns from held-out records during fitting."""
    original = pd.read_csv
    permitted = {s.csv_path.resolve(): {s.time_col, 'time2', 'PCD3_B', 'radiation_dose_rate_rad_s'} for s in shots}
    audit = dict(excluded_response_reads=0, permitted_input_reads=0)
    def guarded(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).resolve() in permitted:
            columns = kwargs.get('usecols')
            if not isinstance(columns, (list, tuple, set)) or not set(columns) <= permitted[Path(path).resolve()]:
                audit['excluded_response_reads'] += 1
                raise ValueError('Excluded response cannot be read before native freeze')
            audit['permitted_input_reads'] += 1
        return original(path, *args, **kwargs)
    with patch.object(pd, 'read_csv', side_effect=guarded):
        yield audit


def freeze_case(parent, shot, profile, destination, *, parent_path, root=ROOT):
    """Reuse weights for another excluded input without reopening its voltage."""
    profile = RadiationProfile.from_dict(profile).to_dict()
    destination = pipeline.safe_output(destination, root)
    if (destination/'frozen.json').is_file():
        pipeline.verify_native_frozen(destination, root=root)
        saved = pipeline.load_checkpoint(destination/'checkpoint.pt')
        if (learned_state_hash(saved) != learned_state_hash(parent)
                or saved['heldout_conditions'] != pipeline.known_shot(shot)):
            raise ValueError('Existing prediction capsule does not match its parent/input')
        return
    checkpoint = deepcopy(parent)
    expected = learned_state_hash(parent)
    input_time = load_time_grid(shot)
    selected = input_time[pipeline.select_time_indices(input_time, shot.exposure_s,
                                      checkpoint['run_config']['prediction_grid_points'])]
    circuit = circuit_from_checkpoint(checkpoint)
    grid = circuit.integration_grid(selected, shot.exposure_s,
            **pipeline.radiation_grid_options(RadiationProfile.from_dict(profile)))
    checkpoint['heldout_conditions'] = pipeline.known_shot(shot)
    checkpoint['requested_time_s'] = grid.tolist()
    checkpoint['radiation_profiles'][shot.shot_id] = profile
    checkpoint['prediction_grid'] = dict(original_distinct_times=len(input_time), exported_times=len(grid),
        method='Known target timestamps plus existing bounded native integration policy')
    checkpoint['time_transform']['trigger_s'] = shot.trigger_s
    checkpoint['input_capsule'] = dict(parent_checkpoint_sha256=pipeline.sha256(parent_path),
        learned_state_sha256=expected, trained_again=False)
    checkpoint['model_sha256'] = pipeline.semantic_model_hash(checkpoint)
    if learned_state_hash(checkpoint) != expected:
        raise ValueError('Inference capsule changed learned state')
    destination.mkdir(parents=True, exist_ok=True)
    pipeline.save_checkpoint(destination/'checkpoint.pt', checkpoint)
    time_s, current, baseline = pipeline.predict_checkpoint(checkpoint)
    _, _, voltage = pipeline.predict_voltage_checkpoint(checkpoint)
    np.savez_compressed(destination/'prediction.npz', time_s=time_s, current_a=current,
                        baseline_a=baseline, voltage_v=voltage)
    np.savetxt(destination/'prediction.csv', np.column_stack((time_s, current, baseline, voltage)),
        delimiter=',', header='physical_time_s,pinn_current_A,baseline_current_A,surrogate_voltage_V', comments='')
    pipeline.write_json(destination/'circuit_model.json', checkpoint['circuit_model'])
    pipeline.freeze_native_prediction(destination, root=root)


def train_job(job, shots, profiles, config, folder, *, root=ROOT):
    """One model; every excluded sibling is absent from its entire training set."""
    validate_job(job, shots)
    folder = pipeline.safe_output(folder, root)
    folder.mkdir(parents=True, exist_ok=True)
    model = folder/'model'
    train_ids, test_ids = job['train_ids'], job['test_ids']
    with excluded_response_guard([shots[k] for k in test_ids]) as audit:
        if not (model/'frozen.json').is_file():
            # All rows retain their own exact independent PCD or Gaussian profile.
            cohort = train_ids+[test_ids[0]]
            pipeline.train_fold([shots[k] for k in cohort], test_ids[0], config, model,
                root=root, resume=(model/'latest.pt').is_file(), export_source=False,
                radiation_profiles={k: profiles[k] for k in cohort})
            pipeline.freeze_native_prediction(model, root=root)
        frozen = pipeline.verify_native_frozen(model, root=root)
        checkpoint = pipeline.load_checkpoint(model/'checkpoint.pt')
        if set(frozen['training_shots']) != set(train_ids) or checkpoint['run_config'] != asdict(config):
            raise ValueError('Frozen model differs from the declared cohort/settings')
        paths = {}
        for identity in test_ids:
            destination = folder/'predictions'/identity
            freeze_case(checkpoint, shots[identity], profiles[identity], destination,
                        parent_path=model/'checkpoint.pt', root=root)
            receipt = pipeline.verify_native_frozen(destination, root=root)
            if set(receipt['training_shots']) != set(train_ids):
                raise ValueError('Prediction training membership differs')
            paths[identity] = dict(path=str(destination.relative_to(root)),
                frozen_sha256=pipeline.sha256(destination/'frozen.json'),
                checkpoint_sha256=pipeline.sha256(destination/'checkpoint.pt'))
    record = dict(kind=KIND, status='frozen', job=job, predictions=paths,
        response_access=audit, model_checkpoint_sha256=pipeline.sha256(model/'checkpoint.pt'),
        training_runtime_s=checkpoint.get('training_runtime_s'))
    pipeline.write_json(folder/'job_freeze.json', record)
    return record


def verify_source(study, document):
    for name, digest in document['source_sha256'].items():
        if pipeline.sha256(Path(study)/'executed_source'/name) != digest:
            raise ValueError('Captured source changed: '+name)


def verify_live_library(document, *, root=ROOT):
    """Workers read the project library; bind it to the captured study version."""
    expected = document['source_sha256'].get('experimental_setup/netlists/3Diodes.lib')
    library = pipeline.resolve_circuit_library(root=root)
    if expected is None or pipeline.sha256(library) != expected:
        raise ValueError('Circuit library differs from the captured study version')


def worker(spec_path):
    spec = read_json(spec_path)
    study, root = Path(spec['study']), Path(spec['root'])
    document = read_json(study/'bank_mixed.json')
    verify_source(study, document)
    verify_live_library(document, root=root)
    inputs = read_json(study/'inputs.json')
    if pipeline.sha256(study/'inputs.json') != document['inputs_sha256']:
        raise ValueError('Known inputs or cohort changed')
    shots = {k: Shot(**value) for k, value in inputs['shots'].items()}
    job = next(j for j in document['jobs'] if j['id'] == spec['job_id'])
    for identity in job['train_ids']+job['test_ids']:
        if pipeline.sha256(shots[identity].csv_path) != inputs['file_sha256'][identity]:
            raise ValueError('Record changed after protocol freeze: '+identity)
    folder = study/'groups'/job['group']/'folds'/job['fold_id']
    train_job(job, shots, inputs['profiles'], pipeline.RunConfig(**document['protocol']['run_config']),
              folder, root=root)


def verify_predictions(study, document, *, root=ROOT):
    """Verify the full declared set before an evaluator can open any target."""
    study = Path(study)
    verify_source(study, document)
    if pipeline.sha256(study/'inputs.json') != document['inputs_sha256']:
        raise ValueError('Study inputs changed')
    predictions, receipts = {}, {}
    for job in document['jobs']:
        folder = study/'groups'/job['group']/'folds'/job['fold_id']
        path = folder/'job_freeze.json'
        record = read_json(path)
        if record.get('status') != 'frozen' or record.get('job') != job or record['response_access']['excluded_response_reads']:
            raise ValueError('A declared fit did not freeze with the correct exclusion')
        if set(record['predictions']) != set(job['test_ids']):
            raise ValueError('A held-out prediction is missing')
        receipts[str(path.relative_to(study))] = pipeline.sha256(path)
        for identity, saved in record['predictions'].items():
            location = pipeline.safe_output(Path(root)/saved['path'], root)
            if not location.resolve().is_relative_to(study.resolve()):
                raise ValueError('Prediction path escapes its study')
            freeze = pipeline.verify_native_frozen(location, root=root)
            if (pipeline.sha256(location/'frozen.json') != saved['frozen_sha256']
                    or pipeline.sha256(location/'checkpoint.pt') != saved['checkpoint_sha256']
                    or set(freeze['training_shots']) != set(job['train_ids'])):
                raise ValueError('Prediction identity or training exclusion changed')
            key = job['group']+'/'+identity
            if key in predictions:
                raise ValueError('Duplicate scored case in a group')
            predictions[key] = saved
    return predictions, receipts


def score_study(study, *, root=ROOT):
    from GUI.comparison_metrics import aggregate, metric_bundle
    study, root = Path(study), Path(root)
    if (study/'metrics.json').exists():
        raise FileExistsError('Completed scores cannot be refreshed')
    document = read_json(study/'bank_mixed.json')
    predictions, receipts = verify_predictions(study, document, root=root)
    inputs = read_json(study/'inputs.json')
    shots = {k: Shot(**v) for k, v in inputs['shots'].items()}
    if checked_file_identities(shots) != inputs['file_sha256']:
        raise ValueError('A record changed after the protocol was frozen')
    barrier = dict(kind=KIND, status='all_declared_predictions_frozen_before_scoring',
        prediction_count=len(predictions), model_count=len(document['jobs']),
        inputs_sha256=document['inputs_sha256'], job_receipts=receipts, predictions=predictions)
    pipeline.write_json(study/'prediction_barrier.json', barrier)
    datasets, flat = [], []
    for group, (dataset_id, label) in GROUPS.items():
        keys = sorted(k for k in predictions if k.startswith(group+'/'))
        if not keys:
            continue
        rows = []
        for key in keys:
            identity = key.split('/', 1)[1]
            shot = shots[identity]
            saved = predictions[key]
            location = root/saved['path']
            with np.load(location/'prediction.npz', allow_pickle=False) as prediction:
                pt, pv = prediction['time_s'].copy(), prediction['voltage_v'].copy()
            t, y = load_response(shot)
            y = y*shot.polarity
            bundle = metric_bundle(t, y, pt, pv, exposure_s=shot.exposure_s, trigger_verified=shot.trigger_verified)
            if not bundle['coverage']['full_record']:
                raise ValueError('Prediction does not cover the full held-out record')
            def curve(times, voltage):
                keep = pipeline.select_time_indices(times, shot.exposure_s, 1400)
                return dict(time_s=times[keep].tolist(), voltage_v=voltage[keep].tolist())
            target_kind = 'measured' if group == 'mixed_measured' else 'synthetic'
            row = dict(shot_id=identity, family_id=shot.provenance.get('family_id'), backend='native',
                target_kind=target_kind, status='completed', conditions=pipeline.known_shot(shot),
                metrics=bundle, measured=curve(t, y), prediction=curve(pt, pv),
                computation_cost=dict(value=None, status='profile_separately_after_freeze'),
                provenance=dict(checkpoint_path=str((location/'checkpoint.pt').relative_to(root)),
                    frozen_path=str((location/'frozen.json').relative_to(root)),
                    prediction_path=str((location/'prediction.npz').relative_to(root)),
                    frozen_sha256=saved['frozen_sha256'], checkpoint_sha256=saved['checkpoint_sha256'],
                    response_sha256_after_freeze=pipeline.sha256(shot.csv_path)))
            rows.append(row)
            pipeline.write_json(location/'metrics.json', row)
            for window in ('full_record', 'complete_first_pulse', 'first_event'):
                values = bundle[window]
                flat.append(dict(dataset_id=dataset_id, shot_id=identity, window=window,
                    **{k: values.get(k) for k in ('nrmse_pct','r2','peak_error_pct','rms_error_pct','phase_lag_ns','rmse_v','mae_v')},
                    window_source=values.get('window_source', window)))
        expected = sum(len(j['test_ids']) for j in document['jobs'] if j['group'] == group)
        datasets.append(dict(id=dataset_id, label=label, source_study=study.name,
            model_family='bank200_pinn', role='whole_shot_or_family_loocv', cohort_size=expected,
            updates_per_fold=document['protocol']['epochs'], rows=rows,
            summary={'native': aggregate([r['metrics'] for r in rows], expected=expected)}))
    payload = dict(kind=KIND, status='completed', prediction_backend='native', datasets=datasets,
        protocol=document['protocol'], prediction_barrier_sha256=pipeline.sha256(study/'prediction_barrier.json'))
    pipeline.write_json(study/'metrics.json', payload)
    pd.DataFrame(flat).to_csv(study/'metrics.csv', index=False)
    document.update(status='completed', completed_at_utc=datetime.now(timezone.utc).isoformat())
    pipeline.write_json(study/'bank_mixed.json', document)
    pipeline.write_json(study/'result_manifest.json', dict(kind=KIND, files={
        name: pipeline.sha256(study/name) for name in ('bank_mixed.json','inputs.json','metrics.json','metrics.csv','prediction_barrier.json')}))
    lines = ['# PINN with the 200-record DPM bank', '',
        f"All fits use {document['protocol']['epochs']} fixed updates. Native circuit only.", '',
        'Synthetic folds exclude both load siblings; measured folds exclude one full shot.',
        'Mixed records receive equal per-record loss weight, not equal weight per source.',
        'Inference cost is profiled separately; absent cost values are not zero.', '',
        '| Comparison | Scored records | First-response mean NRMSE (%) |', '|---|---:|---:|']
    for dataset in datasets:
        score = dataset['summary']['native']['first_event']['nrmse_pct']
        lines.append(f"| {dataset['label']} | {dataset['cohort_size']} | {score.get('mean')} |")
    (study/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return payload


def verify_study(study, *, root=ROOT):
    """Return (protocol document, metrics payload) only for an intact completed study."""
    study, root = Path(study).resolve(), Path(root).resolve()
    document = read_json(study/'bank_mixed.json')
    if document.get('kind') != KIND or document.get('status') != 'completed':
        raise ValueError('Require a completed bank study')
    manifest = read_json(study/'result_manifest.json')
    for name, digest in manifest['files'].items():
        if Path(name).name != name or pipeline.sha256(study/name) != digest:
            raise ValueError('Completed result identity changed')
    predictions, receipts = verify_predictions(study, document, root=root)
    barrier = read_json(study/'prediction_barrier.json')
    if (barrier.get('status') != 'all_declared_predictions_frozen_before_scoring'
            or barrier.get('predictions') != predictions or barrier.get('job_receipts') != receipts):
        raise ValueError('Prediction barrier changed')
    inputs = read_json(study/'inputs.json')
    payload = read_json(study/'metrics.json')
    expected = set(predictions)
    actual = set()
    groups = {value[0]: key for key, value in GROUPS.items()}
    for dataset in payload['datasets']:
        group = groups[dataset['id']]
        if dataset['cohort_size'] != len(dataset['rows']):
            raise ValueError('Scored cohort is incomplete')
        for row in dataset['rows']:
            key = group+'/'+row['shot_id']
            if key in actual or key not in expected:
                raise ValueError('Unexpected or duplicate score')
            actual.add(key)
            location = root/predictions[key]['path']
            if (row != read_json(location/'metrics.json')
                    or row['provenance']['checkpoint_sha256'] != predictions[key]['checkpoint_sha256']
                    or row['provenance']['frozen_sha256'] != predictions[key]['frozen_sha256']):
                raise ValueError('Metric row does not bind its frozen case')
            original = Path(inputs['shots'][row['shot_id']]['csv_path'])
            if pipeline.sha256(original) != row['provenance']['response_sha256_after_freeze']:
                raise ValueError('Scored target changed')
    if actual != expected:
        raise ValueError('A declared case is missing from metrics')
    return document, payload


def prepare(name, *, epochs=25, pool='synthetic_smaj400a_200_20261101', root=ROOT,
            check=False, groups=None, limit_folds=None):
    root = Path(root).resolve()
    if not NAME.fullmatch(name) or epochs < 1:
        raise ValueError('Fresh simple name and positive updates required')
    if limit_folds is not None and (not check or limit_folds < 1):
        raise ValueError('Limiting folds is only allowed for declared development checks')
    output = pipeline.safe_output(root/'results'/('_checks' if check else '')/name, root)
    if output.exists():
        raise FileExistsError('Use a fresh study name or --resume')
    real = get_experiments()
    if len(real) != 21 or {s.diode for s in real} != {'SMAJ400A'}:
        raise ValueError('Require all 21 enabled SMAJ400A experiments')
    rows, bank, profiles, pool_identity = load_pool(pool, root=root)
    shots = {s.shot_id:s for s in real}
    shots.update(bank)
    for shot in real:
        profiles[shot.shot_id] = RadiationProfile.from_dict(load_profile(shot)).to_dict()
    jobs = design_jobs([s.shot_id for s in real], rows)
    groups = list(GROUPS) if groups is None else list(groups)
    if not set(groups) <= set(GROUPS) or not groups:
        raise ValueError('Unknown comparison group')
    jobs = [j for j in jobs if j['group'] in groups]
    if limit_folds is not None:
        jobs = [j for group in groups for j in [k for k in jobs if k['group']==group][:limit_folds]]
    config = apply_report_pcd(build_config('full', epochs=epochs))
    config.refine_current_initialization = False
    config.study_notes = 'Fixed-bank family/shot LOOCV; equal record weights; known Gaussian and PCD profiles; no target-origin feature.'
    output.mkdir(parents=True)
    from project_paths import source_files
    source = {}
    for path in source_files(root):
        relative = path.relative_to(root).as_posix()
        target = output/'executed_source'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        source[relative] = pipeline.sha256(target)
    library = output/'executed_source/experimental_setup/netlists/3Diodes.lib'
    library.parent.mkdir(parents=True, exist_ok=True)
    library.write_bytes(pipeline.resolve_circuit_library(root=root).read_bytes())
    source['experimental_setup/netlists/3Diodes.lib'] = pipeline.sha256(library)
    inputs = dict(shots={k:s.to_dict() for k,s in shots.items()}, profiles=profiles,
                  file_sha256=checked_file_identities(shots))
    pipeline.write_json(output/'inputs.json', inputs)
    protocol = dict(epochs=epochs, run_config=asdict(config), measured_count=21, synthetic_count=200,
        synthetic_families=100, pool=pool, groups=groups, development_check=check,
        equal_record_weight=True, target_origin_feature=False, normalization='training records only',
        synthetic_input='exact generator Gaussian', measured_input='independently recorded PCD',
        synthetic_exclusion='both load siblings from one family', measured_exclusion='one complete experimental shot',
        synthetic_split='new leave-one-family-out design across all 100 families; original 80/10/10 split is not reused',
        refinement=False, seed=config.seed, pool_identity=pool_identity,
        computation_note='Equal updates do not imply equal training work; every update visits every admitted record.')
    document = dict(kind=KIND, status='prepared', created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=source, inputs_sha256=pipeline.sha256(output/'inputs.json'),
        protocol=protocol, jobs=jobs, completed_jobs=[])
    pipeline.write_json(output/'bank_mixed.json', document)
    for job in jobs:
        pipeline.write_json(output/'jobs'/job['group']/(job['fold_id']+'.json'),
            dict(root=str(root), study=str(output), job_id=job['id']))
    return output


def execute(study, *, workers=2, root=ROOT):
    """Bounded child processes; cancellation terminates and joins owned workers."""
    if workers < 1:
        raise ValueError('workers must be positive')
    study, root = Path(study).resolve(), Path(root).resolve()
    document = read_json(study/'bank_mixed.json')
    if (study/'metrics.json').exists():
        raise FileExistsError('Study is already scored')
    verify_source(study, document)
    processes, lock, stop = {}, threading.Lock(), threading.Event()
    snapshot = study/'executed_source'
    document['status'] = 'training'
    pipeline.write_json(study/'bank_mixed.json', document)
    def launch(job):
        if stop.is_set():
            return dict(id=job['id'], status='cancelled')
        folder = study/'groups'/job['group']/'folds'/job['fold_id']
        if (folder/'job_freeze.json').is_file():
            return dict(id=job['id'], status='frozen', reused=True)
        spec = study/'jobs'/job['group']/(job['fold_id']+'.json')
        env = {**os.environ, 'PYTHONPATH':str(snapshot), 'PYTHONDONTWRITEBYTECODE':'1',
            'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
        start = time.monotonic()
        with spec.with_suffix('.log').open('a') as log:
            with lock:
                if stop.is_set():
                    return dict(id=job['id'], status='cancelled')
                process = subprocess.Popen([sys.executable,'-B','-m','validation.fitting.bank_mixed','--worker-spec',str(spec)],
                    cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT)
                processes[job['id']] = process
            code = process.wait()
            with lock:
                processes.pop(job['id'],None)
        return dict(id=job['id'], status='frozen' if code == 0 else 'failed', returncode=code,
                    wall_time_s=time.monotonic()-start)
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [executor.submit(launch, job) for job in document['jobs']]
        completed = []
        for future in as_completed(futures):
            result = future.result()
            completed.append(result)
            document['completed_jobs'] = completed
            pipeline.write_json(study/'bank_mixed.json', document)
            print(f"{len(completed)}/{len(futures)} {result['id']} {result['status']}",flush=True)
    except BaseException:
        stop.set()
        with lock:
            running = list(processes.values())
        for process in running:
            process.terminate()
        for process in running:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        document['status'] = 'interrupted'
        pipeline.write_json(study/'bank_mixed.json', document)
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    if any(r['status'] != 'frozen' for r in completed):
        document['status']='failed'
        pipeline.write_json(study/'bank_mixed.json',document)
        raise RuntimeError('At least one fit failed; logs retained and no held-out scoring performed')
    return score_study(study, root=root)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',nargs='?')
    parser.add_argument('--epochs',type=int,default=25)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--pool',default='synthetic_smaj400a_200_20261101')
    parser.add_argument('--groups',nargs='+',choices=list(GROUPS))
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--limit-folds',type=int)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Reuse verified frozen jobs and resume interrupted training using captured sources')
    parser.add_argument('--worker-spec',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.worker_spec:
        worker(args.worker_spec); return
    if not args.study:
        parser.error('A fresh study name is required')
    if args.resume:
        if not NAME.fullmatch(args.study):
            parser.error('Use a study name, not a path')
        folder=ROOT/'results'/('_checks' if args.check else '')/args.study
        old=read_json(folder/'bank_mixed.json')['protocol']
        if args.epochs != old['epochs'] or args.pool != old['pool'] or (args.groups and args.groups != old['groups']):
            parser.error('Resume cannot change the fixed protocol')
    else:
        folder=prepare(args.study,epochs=args.epochs,pool=args.pool,check=args.check,
                       groups=args.groups,limit_folds=args.limit_folds)
    print(folder,flush=True)
    if not args.prepare_only:
        execute(folder,workers=args.workers)


if __name__ == '__main__':
    main()
