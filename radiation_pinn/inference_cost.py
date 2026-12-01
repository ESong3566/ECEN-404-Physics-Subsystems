"""Fresh, inference-only cost receipts for frozen PINN and fixed DPM models.

Run with ``python -B -m radiation_pinn.inference_cost NEW_NAME``. Historical
studies are read-only. Both original grids and a declared common output request
are reported; neither computes accuracy nor changes model settings.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import re
import time
import traceback
from unittest.mock import patch

import numpy as np
import scipy
import torch

from radiation_pinn.inference_accounting import POLICY_ID, NeuralCounter, instrument_native
from radiation_pinn.pipeline import load_checkpoint, predict_checkpoint, predict_voltage_checkpoint, sha256, verify_frozen, verify_native_frozen

ROOT = Path(__file__).resolve().parents[1]
CURRENT = 'pinn_pcd1000_all21_20261105'
SYNTHETIC = 'learnability_native1000_20261112'
DPM = 'bare_physics_photocurrent_calibrated_20261105'
COMMON_GRID = np.linspace(-.2e-6, 1e-6, 4096)
COMPONENTS = ('neural_supported_flops', 'native_circuit_basic_flops', 'carrier_core_basic_flops',
              'solver_linear_algebra_estimated_flops', 'covered_arithmetic_estimate')
SOURCE_FILES = (
    'radiation_pinn/inference_accounting.py', 'radiation_pinn/inference_cost.py',
    'radiation_pinn/pipeline.py', 'radiation_pinn/voltage_circuit.py', 'radiation_pinn/voltage_training.py',
    'radiation_pinn/baseline.py', 'radiation_pinn/sampling.py', 'radiation_pinn/data.py',
    'PINN/physics.py', 'PINN/radiation_input.py',
    'validation/physics/deterministic_physics.py', 'validation/physics/photocurrent_readout.py',
    'validation/physics/barephysics/setup_model.py', 'experimental_setup/netlists/3Diodes.lib',
)
LIMITATIONS = [
    'Covered arithmetic estimate, not exact end-to-end FLOPs or measured hardware instructions.',
    'PyTorch uses its installed registered formulas (dense multiply-add = 2). Unsupported operators contribute zero and are listed.',
    'Instrumented circuit/carrier Python +,-,*,/,negation count once per floating result element; reductions/differences are counted by shape.',
    'Powers, exp/log/sqrt and other expensive functions are separate evaluations, not assigned an arbitrary FLOP price.',
    'Sparse linear algebra uses factor-pattern estimates: scalar elimination divisions/outer updates and triangular solves. SuperLU supernodes, pivot/search/permutation work and implementation overhead are excluded.',
    'SciPy BDF adaptation, error control, Jacobian assembly, dense output interpolation, NumPy interpolation/search, preprocessing, grid construction, allocation, file I/O and plotting are not fully counted.',
    'Counts include the carrier solver conservation audit and native circuit sensitivity construction that actually execute during inference.',
    'Counts depend on source/version, precision, input, grid and convergence path. They are not runtime, FLOP/s, energy, or a device-specific speed prediction.',
    'Saved-grid horizons differ. Common requests have 4096 timestamps from -0.2 to 1 microsecond; each method retains its own numerical integration policy.',
    'No training, optimizer, area calibration, target synthesis for training, or external simulator is included. Fixed DPM has no neural training but nonzero inference work.',
]


def _json(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def array_identity(value):
    value = np.asarray(value)
    return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=hashlib.sha256(value.tobytes()).hexdigest())


def same_array(value, expected, label):
    if array_identity(value) != array_identity(expected):
        raise ValueError(f'Instrumented replay differs from reference: {label}')


def _safe(path, root=ROOT):
    path = Path(path)
    resolved = path.resolve()
    if not resolved.is_relative_to(Path(root).resolve() / 'results'):
        raise ValueError('Cost input must stay beneath results/')
    current = path
    while current != Path(root):
        if current.is_symlink():
            raise ValueError('Symlink cost inputs are not supported')
        if current.parent == current:
            break
        current = current.parent
    return resolved


def _snapshot(folder, root):
    result = {}
    for path in sorted(Path(folder).rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Symlink in cost source study: {path}')
        if path.is_file():
            result[path.relative_to(root).as_posix()] = sha256(path)
    return result


def _blocked_reads(stack):
    for api in ('pandas.read_csv', 'radiation_pinn.data.load_response', 'radiation_pinn.data.load_time_grid',
                'radiation_pinn.pipeline.load_response', 'radiation_pinn.pipeline.load_time_grid',
                'validation.physics.barephysics.pcd_source.load_profile', 'subprocess.run', 'subprocess.Popen'):
        stack.enter_context(patch(api, side_effect=AssertionError('Cost replay attempted response loading')))


def _parts(arithmetic, solver, neural=None):
    basic = arithmetic.result()
    solver = solver.result()
    row = dict(neural_supported_flops=0 if neural is None else int(neural.get_total_flops()),
        native_circuit_basic_flops=sum(n for k, n in arithmetic.basic.items() if k.startswith('native_circuit:')),
        carrier_core_basic_flops=sum(n for k, n in arithmetic.basic.items() if k.startswith('carrier_core:')),
        solver_linear_algebra_estimated_flops=solver['estimated_flops'],
        special_function_evaluations=basic['special_function_evaluations'],
        arithmetic_detail=basic, solver_work=solver,
        unsupported_torch_operator_calls={} if neural is None else dict(sorted(neural.unsupported.items())),
        neural_operator_flops={} if neural is None else {str(k): int(v) for k, v in neural.get_flop_counts().get('Global', {}).items()})
    row['covered_arithmetic_estimate'] = sum(row[key] for key in COMPONENTS[:-1])
    return row


def profile_pinn_fold(fold, group, source_study, *, root=ROOT):
    """Return two per-waveform rows; never write into the frozen fold."""
    from radiation_pinn.voltage_training import circuit_from_checkpoint
    from radiation_pinn.pipeline import radiation_profile_from_checkpoint, radiation_grid_options
    fold, root = _safe(fold, root), Path(root).resolve()
    declared = _json(fold / 'frozen.json')
    if (not isinstance(declared.get('files'), dict)
            or any(not isinstance(name, str) or Path(name).name != name
                   or (fold/name).is_symlink() or not (fold/name).is_file()
                   for name in declared['files'])):
        raise ValueError('Freeze artifacts must be direct regular fold files')
    frozen = (verify_native_frozen(fold, root=root) if declared.get('prediction_backend') == 'native'
              else verify_frozen(fold))
    required = {'checkpoint.pt', 'prediction.npz', 'prediction.csv', 'circuit_model.json', '3Diodes.lib'}
    if not required.issubset(frozen['files']):
        raise ValueError('Incomplete saved native prediction')
    checkpoint = load_checkpoint(fold / 'checkpoint.pt')
    if (checkpoint['heldout_conditions']['shot_id'] != fold.name
            or checkpoint['model_sha256'] != frozen['model_sha256']
            or checkpoint['heldout_conditions'] != frozen['prediction_inputs']
            or checkpoint['circuit_model'] != frozen['circuit_model']
            or checkpoint['circuit_model']['library_sha256'] != sha256(fold / '3Diodes.lib')):
        raise ValueError('Checkpoint/freeze/circuit identity mismatch')
    with np.load(fold / 'prediction.npz', allow_pickle=False) as saved:
        original_time, original_voltage = saved['time_s'].copy(), saved['voltage_v'].copy()
        original_current, original_baseline = saved['current_a'].copy(), saved['baseline_a'].copy()
    same_array(original_time, np.asarray(checkpoint['requested_time_s']), 'checkpoint saved grid')
    previous_threads = torch.get_num_threads()
    previous_rng = torch.get_rng_state()
    rows = []
    try:
        torch.set_num_threads(checkpoint['run_config']['threads'])
        with ExitStack() as stack:
            _blocked_reads(stack)
            replay_time, replay_current, replay_baseline = predict_checkpoint(checkpoint)
            for value, expected, label in ((replay_time, original_time, 'time'),
                    (replay_current, original_current, 'current'), (replay_baseline, original_baseline, 'baseline')):
                same_array(value, expected, source_study+'/'+fold.name+'/'+label)
            for benchmark, requested in (('saved_grid', original_time), ('common_grid', COMMON_GRID)):
                # A shared-grid request is a separate computation, compared to
                # an uninstrumented replay rather than a different saved grid.
                expected = original_voltage if benchmark == 'saved_grid' else predict_voltage_checkpoint(checkpoint, requested)[2]
                circuit = circuit_from_checkpoint(checkpoint)
                profile = radiation_profile_from_checkpoint(checkpoint)
                grid = circuit.integration_grid(requested, checkpoint['heldout_conditions']['exposure_s'],
                                                **radiation_grid_options(profile))
                start = time.perf_counter()
                with instrument_native() as (arithmetic, solver), NeuralCounter() as neural:
                    predicted_time, current, voltage = predict_voltage_checkpoint(checkpoint, requested)
                same_array(predicted_time, requested, 'requested timestamps')
                same_array(voltage, expected, source_study + '/' + fold.name + '/' + benchmark)
                # Replaying current on the saved integration grid is included in
                # the voltage call. It is distinct from freeze's standalone
                # source request, whose block sizes can differ by roundoff.
                rows.append(dict(group=group, shot_id=fold.name, source_study=source_study,
                    benchmark=benchmark, policy_id=POLICY_ID, status='verified_covered_arithmetic_estimate',
                    completed_updates=checkpoint['completed_epochs'], ade_weight=checkpoint['run_config']['physics_weight'],
                    requested_samples=len(requested), integration_samples=len(grid),
                    horizon_s=[float(requested[0]), float(requested[-1])],
                    requested_grid=array_identity(requested), integration_grid=array_identity(grid),
                    prediction=array_identity(voltage), current=array_identity(current),
                    bitwise_replay=True, replay_reference='original frozen voltage' if benchmark == 'saved_grid' else 'uninstrumented same-grid replay',
                    original_source_current_and_baseline_bitwise=True,
                    profiling_elapsed_s=time.perf_counter()-start,
                    conditions=checkpoint['heldout_conditions'],
                    provenance=dict(fold=fold.relative_to(root).as_posix(), checkpoint_sha256=sha256(fold/'checkpoint.pt'),
                                    freeze_sha256=sha256(fold/'frozen.json'), frozen_files=frozen['files'],
                                    model_sha256=checkpoint['model_sha256'], circuit_library_sha256=sha256(fold/'3Diodes.lib')),
                    **_parts(arithmetic, solver, neural)))
    finally:
        torch.set_rng_state(previous_rng)
        torch.set_num_threads(previous_threads)
    verify_frozen(fold)
    return rows


def profile_dpm_fold(study, identity, *, root=ROOT):
    from validation.physics import deterministic_physics as physics
    from validation.physics.photocurrent_readout import input_integration_grid, source_current
    from validation.physics.barephysics.setup_model import calculate
    from radiation_pinn.physics import ModelConfig
    study, root = _safe(study, root), Path(root).resolve()
    protocol = _json(study/'photocurrent.json')
    barrier = _json(study/'candidate_barrier.json')
    fold = study/'folds'/identity
    for name in ('candidate_bank.npz', 'radiation_input.npz', 'input_audit.json'):
        relative = f'folds/{identity}/{name}'
        _safe(fold/name, root)
        if sha256(fold/name) != barrier['files'][relative]:
            raise ValueError('DPM candidate barrier changed')
    conditions = next(s for s in protocol['known_shots'] if s['shot_id'] == identity)
    config = protocol['config']
    candidate = dict(area_cm2=config['area_cm2'], prompt_ratio=1.)
    index = protocol['candidates'].index(candidate)
    with np.load(fold/'candidate_bank.npz', allow_pickle=False) as saved:
        original = {name: saved[name].copy() for name in ('time_s', 'prompt_a', 'delayed_a')}
        original['voltage_v'] = saved['voltage_v'][index].copy()
    with np.load(fold/'radiation_input.npz', allow_pickle=False) as saved:
        profile = {name: saved[name].copy() for name in saved.files}
    origin = float(profile['time_origin_s'])
    grid = input_integration_grid(profile, config['step_ns'])
    same_array(grid, original['time_s'], 'DPM integration grid')
    solver_config = physics.SolverConfig(cells=config['cells'], pulse='pinn')
    model = ModelConfig.from_dict(protocol['model_config'])
    for name in ('validation/physics/deterministic_physics.py', 'PINN/physics.py',
                 'validation/physics/barephysics/setup_model.py', 'radiation_pinn/voltage_circuit.py',
                 'experimental_setup/netlists/3Diodes.lib'):
        if protocol['source_sha256'].get(name) != sha256(root/name):
            raise ValueError(f'DPM numerical source differs from frozen protocol: {name}')
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    start = time.perf_counter()
    try:
        with ExitStack() as stack:
            _blocked_reads(stack)
            with instrument_native(carrier=True) as (arithmetic, solver):
                carrier = physics.CarrierSolver(model, solver_config).solve(grid-origin,
                    dose_rate_rad_s=conditions['dose_rate_rad_s'], exposure_s=conditions['exposure_s'],
                    area_cm2=config['area_cm2'], current_sign=1.,
                    radiation_profile=(profile['time_s'], profile['fraction']))
                components = dict(prompt_a=carrier['prompt_a'], delayed_a=carrier['delayed_a'], area_cm2=config['area_cm2'])
                current = source_current(components, candidate)
                voltage, audit = calculate(grid, current, load_ohm=conditions['load_ohm'], bias_v=conditions['bias_v'])
            for name in ('prompt_a', 'delayed_a'):
                same_array(carrier[name], original[name], identity+'/'+name)
            same_array(voltage, original['voltage_v'], identity+'/DPM voltage')
            if audit['library_sha256'] != sha256(root/'experimental_setup/netlists/3Diodes.lib'):
                raise ValueError('DPM circuit library mismatch')
    finally:
        torch.set_num_threads(previous_threads)
    elapsed = time.perf_counter()-start
    rows = []
    for benchmark, requested in (('saved_grid', grid), ('common_grid', COMMON_GRID)):
        # Fixed DPM retains its declared integration grid in both requests.
        # Interpolation is listed as excluded work, not silently costed at zero.
        prediction = voltage if benchmark == 'saved_grid' else np.interp(requested, grid, voltage)
        expected = original['voltage_v'] if benchmark == 'saved_grid' else np.interp(requested, grid, original['voltage_v'])
        same_array(prediction, expected, identity+'/'+benchmark)
        rows.append(dict(group='fixed_dpm', shot_id=identity, source_study=study.name, benchmark=benchmark,
            policy_id=POLICY_ID, status='verified_covered_arithmetic_estimate', completed_updates=0,
            requested_samples=len(requested), integration_samples=len(grid), horizon_s=[float(requested[0]), float(requested[-1])],
            requested_grid=array_identity(requested), integration_grid=array_identity(grid), prediction=array_identity(prediction),
            bitwise_replay=True, replay_reference='original frozen fixed-ratio-one voltage' if benchmark == 'saved_grid' else 'same interpolation of original frozen voltage',
            profiling_elapsed_s=elapsed, reused_same_fixed_grid_profile=(benchmark == 'common_grid'), conditions=conditions,
            provenance=dict(fold=fold.relative_to(root).as_posix(), protocol_sha256=sha256(study/'photocurrent.json'),
                freeze_sha256=sha256(study/'candidate_barrier.json'),
                frozen_files={name: sha256(fold/name) for name in ('candidate_bank.npz', 'radiation_input.npz', 'input_audit.json')},
                candidate_index=index, candidate=candidate, solver_config=vars(solver_config),
                circuit_library_sha256=audit['library_sha256']), **_parts(arithmetic, solver)))
    return rows


def _worker(job):
    kind, path, group, source, root = job
    torch.set_num_threads(1)
    if kind == 'pinn':
        return profile_pinn_fold(path, group, source, root=root)
    return profile_dpm_fold(path, group, root=root)


def aggregate(rows):
    result = []
    for group, benchmark in sorted({(r['group'], r['benchmark']) for r in rows}):
        selected = [r for r in rows if r['group'] == group and r['benchmark'] == benchmark]
        def summary(key):
            values = [r[key] for r in selected]
            return dict(count=len(values), mean=float(np.mean(values)), median=float(np.median(values)), min=min(values), max=max(values))
        result.append(dict(group=group, benchmark=benchmark, rows=len(selected),
                           summary={key: summary(key) for key in (*COMPONENTS, 'requested_samples', 'integration_samples')}))
    return result


def build(name, *, root=ROOT, workers=1, shots=None, groups=None, mixed_study=None, check=False):
    root = Path(root).resolve()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('Choose a new result name, not a path')
    output = root/'results'/('_checks' if check else '')/name
    if output.exists() or output.is_symlink():
        raise FileExistsError('Cost outputs require a fresh study name')
    if workers not in range(1, 9):
        raise ValueError('Use one to eight profiling workers')
    selected_groups = set(groups or ('current_pinn', 'fixed_dpm', 'synthetic_pinn'))
    if mixed_study:
        selected_groups.add('mixed_pinn')
    if selected_groups - {'current_pinn', 'fixed_dpm', 'synthetic_pinn', 'mixed_pinn'}:
        raise ValueError('Unknown model group')
    jobs, studies, mixed_lineage = [], set(), None
    for group, name_, suffix in (('current_pinn', CURRENT, ''), ('synthetic_pinn', SYNTHETIC, 'physics_informed'),
                                ('mixed_pinn', mixed_study, '')):
        if group not in selected_groups:
            continue
        if not name_ or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name_):
            raise ValueError('A mixed study needs a valid saved study name')
        study = _safe(root/'results'/name_, root)
        studies.add(study)
        if group == 'mixed_pinn':
            from validation.fitting.mixed_data import verify_study, verified_metric_datasets
            document, _ = verify_study(study, root=root)
            verified_metric_datasets(study, root=root)
            mixed_lineage = dict(source_study=name_, inference_replay=document.get('inference_replay'))
            if mixed_lineage['inference_replay']:
                studies.add(_safe(root/mixed_lineage['inference_replay']['parent_study'], root))
        for fold in sorted((study/suffix/'folds').iterdir()):
            if fold.is_dir() and (shots is None or fold.name in shots):
                jobs.append(('pinn', _safe(fold, root), group, name_, root))
    if 'fixed_dpm' in selected_groups:
        study = _safe(root/'results'/DPM, root)
        studies.add(study)
        for shot in _json(study/'photocurrent.json')['known_shots']:
            if shots is None or shot['shot_id'] in shots:
                jobs.append(('dpm', study, shot['shot_id'], DPM, root))
    if not jobs:
        raise ValueError('No saved folds selected')
    for group in selected_groups:
        identities = [Path(job[1]).name if job[0] == 'pinn' else job[2] for job in jobs
                      if (job[2] if job[0] == 'pinn' else 'fixed_dpm') == group]
        if (len(identities) != len(set(identities))
                or any(not re.fullmatch(r'shot[0-9]+', identity) for identity in identities)
                or (shots is None and len(identities) != 21)
                or (shots is not None and set(identities) != set(shots))):
            raise ValueError(f'Incomplete or duplicate declared shot cohort: {group}')
    sources = {name_: sha256(root/name_) for name_ in SOURCE_FILES}
    if mixed_lineage is not None:
        for name_ in ('validation/fitting/mixed_data.py', 'validation/fitting/mixed_replay.py'):
            sources[name_] = sha256(root/name_)
    study_files = {}
    for study in studies:
        study_files.update(_snapshot(study, root))
    output.mkdir(parents=True)
    import torch.utils.flop_counter as flop_module
    import scipy.integrate._ivp.bdf as bdf
    import scipy.integrate._ivp.common as ivp_common
    import scipy.integrate._ivp.base as ivp_base
    import scipy.integrate._ivp.ivp as ivp_dispatch
    import scipy.sparse.linalg._dsolve._superlu as superlu
    declaration = dict(policy_id=POLICY_ID, created_at_utc=datetime.now(timezone.utc).isoformat(),
        common_grid=array_identity(COMMON_GRID), common_horizon_s=[-.2e-6, 1e-6],
        declared_before_profiling=True, limits=LIMITATIONS, groups=sorted(selected_groups),
        jobs=len(jobs), source_sha256=sources,
        mixed_study_lineage=mixed_lineage,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         torch=torch.__version__, precision='float64', device='CPU'),
        dependency_source_sha256={str(Path(m.__file__).relative_to(root)): sha256(m.__file__)
                                  for m in (flop_module, bdf, ivp_common, ivp_base, ivp_dispatch, superlu)})
    _write(output/'DECLARED_POLICY.json', declaration)
    _write(output/'original_artifacts.json', study_files)
    rows = []
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for batch in pool.map(_worker, jobs):
                rows.extend(batch)
                _write(output/'progress.json', dict(completed_waveforms=len(rows)//2, total_waveforms=len(jobs), rows=rows))
                print(f'Cost replay {len(rows)//2}/{len(jobs)}: {batch[0]["group"]} {batch[0]["shot_id"]}; saved/common verified', flush=True)
        for relative, digest in {**study_files, **sources, **declaration['dependency_source_sha256']}.items():
            if sha256(root/relative) != digest:
                raise ValueError(f'Source artifact changed during profiling: {relative}')
        payload = dict(kind='native-inference-cost-v1', policy=declaration, rows=rows, groups=aggregate(rows),
                       status='completed', source_artifacts_unchanged=True)
        _write(output/'inference_cost.json', payload)
        fields = ['group', 'benchmark', 'shot_id', 'source_study', 'requested_samples', 'integration_samples', *COMPONENTS, 'bitwise_replay']
        with (output/'inference_cost.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        report = ['# Inference computation cost', '', 'Covered arithmetic estimates per complete waveform; not exact total FLOPs or wall-clock speed.', '',
                  '| Model | Output request | Waveforms | Mean covered estimate (MFLOP) | Mean neural supported (MFLOP) | Mean circuit basic (MFLOP) | Mean carrier core (MFLOP) | Mean sparse estimate (MFLOP) |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for group in payload['groups']:
            mean = lambda key: group['summary'][key]['mean']/1e6
            report.append(f'| {group["group"]} | {group["benchmark"]} | {group["rows"]} | {mean("covered_arithmetic_estimate"):.6f} | {mean("neural_supported_flops"):.6f} | {mean("native_circuit_basic_flops"):.6f} | {mean("carrier_core_basic_flops"):.6f} | {mean("solver_linear_algebra_estimated_flops"):.6f} |')
        report += ['', '## Coverage and interpretation', '', *['- '+item for item in LIMITATIONS], '',
                   'Every saved-grid voltage replay is bitwise identical to its original frozen output. The common grid was declared before profiling; PINN common-grid predictions match an uninstrumented replay. DPM retains the fixed original grid in both requests.',
                   '', 'All source-study files were hashed before and after. No response loader, training, calibration, historical refresh, or external simulator was used.',
                   '', 'PyTorch reference: https://docs.pytorch.org/docs/main/generated/torch.utils.flop_counter.FlopCounterMode.html',
                   'The installed PyTorch source hash and version, not the moving documentation version, define these counts.']
        if mixed_lineage and mixed_lineage['inference_replay']:
            lineage = mixed_lineage['inference_replay']
            report += ['', 'The mixed-model prediction is a separately frozen inference-grid correction of '
                       f"`{lineage['parent_study']}`. Trained parameters are preserved; this is not retraining. "
                       'The original parent artifacts and corrected derivative are both bound by this cost receipt.']
        (output/'REPORT.md').write_text('\n'.join(report)+'\n')
        artifacts = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
        _write(output/'cost_manifest.json', dict(kind='native-inference-cost-v1', policy_id=POLICY_ID,
            sources=sources, original_artifacts_sha256=sha256(output/'original_artifacts.json'), artifacts=artifacts,
            source_artifacts_unchanged=True, verified_waveforms=len(rows)//2, verified_requests=len(rows)))
    except BaseException:
        _write(output/'FAILURE.json', dict(traceback=traceback.format_exc(), completed_requests=len(rows)))
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--shots', nargs='+')
    parser.add_argument('--groups', nargs='+', choices=('current_pinn', 'fixed_dpm', 'synthetic_pinn', 'mixed_pinn'))
    parser.add_argument('--mixed-study')
    parser.add_argument('--check', action='store_true', help='Put bounded development checks under results/_checks/')
    args = parser.parse_args(argv)
    print(build(args.name, workers=args.workers, shots=args.shots, groups=args.groups,
                mixed_study=args.mixed_study, check=args.check))


if __name__ == '__main__':
    main()
