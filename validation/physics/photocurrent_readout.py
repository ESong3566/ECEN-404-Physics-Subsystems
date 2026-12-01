"""Fixed DPM photocurrent controls and whole-shot readout calibration.

The carrier/circuit equations stay unchanged. All candidate curves freeze before
response access; each training-selected LOOCV model has a second freeze barrier.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import multiprocessing
from pathlib import Path
import warnings

import numpy as np

from experimental_setup.data_source import select_source
from experiments import get_experiments
from radiation_pinn.data import load_response
from radiation_pinn.physics import ModelConfig
from radiation_pinn.pulse_scoring import select_first_pulse, score_first_pulse
from .deterministic_physics import CarrierSolver, SolverConfig
from .barephysics.pcd_source import load_profile
from .barephysics.setup_model import calculate
from .barephysics.workflow import ROOT, digest, known, study_path, verify_files, write_json

FIXED_AREA_CM2 = float(np.sqrt(1e-7))
FIXED_RATIOS = (.1, 1., 10.)
GRID_POLICY = ('Uniform physical-time grid from -0.2 to 1 us, augmented with every exact '
               'independent PCD knot inside the domain; only roundoff-near uniform knots '
               'are removed (32 machine epsilons times domain span). No response alignment.')
SOURCE_FILES = (
    'validation/physics/photocurrent_readout.py', 'validation/physics/photocurrent_reporting.py',
    'validation/physics/deterministic_physics.py', 'PINN/physics.py',
    'validation/physics/barephysics/setup_model.py',
    'validation/physics/barephysics/pcd_source.py',
    'validation/physics/barephysics/workflow.py',
    'radiation_pinn/voltage_circuit.py', 'radiation_pinn/data.py',
    'radiation_pinn/pulse_scoring.py', 'radiation_pinn/first_pulse.py',
    'GUI/presentation_metrics.py', 'GUI/viewer_metrics.py',
    'experimental_setup/data_source.py', 'experimental_setup/experiments.py',
    'experimental_setup/experiments.csv', 'experimental_setup/provenance.json',
    'experimental_setup/diodes.py', 'experimental_setup/netlists/3Diodes.lib',
)


@dataclass(frozen=True)
class ReadoutConfig:
    cells: int = 80
    step_ns: float = .25
    area_cm2: float = FIXED_AREA_CM2

    def __post_init__(self):
        SolverConfig(cells=self.cells)
        if not np.isfinite(self.step_ns) or not 0 < self.step_ns <= 1:
            raise ValueError('Circuit step must be positive and no larger than 1 ns')
        if not np.isfinite(self.area_cm2) or self.area_cm2 <= 0:
            raise ValueError('Fixed area must be positive and finite')


def candidates(config=None, *, calibrate=False):
    """Predeclared exact grid; no interpolation between parameter candidates."""
    config = config or ReadoutConfig()
    if not calibrate:
        return [dict(area_cm2=config.area_cm2, prompt_ratio=r) for r in FIXED_RATIOS]
    areas = np.geomspace(1e-5, 1e-3, 9)
    if not np.isclose(config.area_cm2, FIXED_AREA_CM2, rtol=0, atol=1e-18):
        raise ValueError('Calibrated comparison requires the declared baseline area')
    areas[6] = config.area_cm2  # Identical floating-point baseline in both arms.
    return [dict(area_cm2=float(a), prompt_ratio=float(r))
            for a in areas for r in np.geomspace(.1, 10., 5)]



def input_integration_grid(profile, step_ns):
    """Resolve PWL slope changes exactly without roundoff-sized circuit steps.

    Keep PCD timestamps unchanged. A nearby uniform timestamp is expendable;
    independent input knots and the fixed domain endpoints are not moved.
    """
    if not np.isfinite(step_ns) or not 0 < step_ns <= 1:
        raise ValueError('Circuit step must be positive and no larger than 1 ns')
    origin = float(profile['time_origin_s'])
    internal = np.asarray(profile['time_s'], dtype=float)
    if (internal.ndim != 1 or len(internal) < 2 or not np.isfinite(internal).all()
            or not np.isfinite(origin) or np.any(np.diff(internal) <= 0)):
        raise ValueError('PCD knots must be finite and strictly increasing')
    uniform = np.linspace(-.2e-6, 1e-6, int(np.ceil(1200/step_ns))+1)
    knots = internal+origin
    knots = knots[(knots > uniform[0]) & (knots < uniform[-1])]
    keep = np.ones(len(uniform), dtype=bool)
    if len(knots):
        tolerance = 32*np.finfo(float).eps*(uniform[-1]-uniform[0])
        position = np.searchsorted(knots, uniform)
        distance = np.minimum(abs(uniform-knots[np.maximum(position-1, 0)]),
                              abs(uniform-knots[np.minimum(position, len(knots)-1)]))
        keep = distance > tolerance
        keep[[0, -1]] = True
    grid = np.sort(np.r_[knots, uniform[keep]])
    if np.any(np.diff(grid) <= 0) or np.any(np.diff(grid-origin) <= 0):
        raise ValueError('PCD knots collapse at floating-point time resolution')
    return grid


def current_components(shot, config=None):
    """Read independent PCD only and solve carriers once at the fixed area."""
    config = config or ReadoutConfig()
    profile = load_profile(shot)
    time = input_integration_grid(profile, config.step_ns)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', RuntimeWarning)
        carrier = CarrierSolver(ModelConfig(), SolverConfig(cells=config.cells, pulse='pinn')).solve(
            time-profile['time_origin_s'], dose_rate_rad_s=shot.dose_rate_rad_s,
            exposure_s=shot.exposure_s, area_cm2=config.area_cm2, current_sign=1.,
            radiation_profile=(profile['time_s'], profile['fraction']))
    balance = carrier['audit']['carrier_balance_relative_error']
    if balance is None or not np.isfinite(balance) or balance > 1e-4:
        raise RuntimeError(f'{shot.shot_id}: carrier balance failed: {balance}')
    if any(not np.isfinite(carrier[key]).all() or np.any(carrier[key] < 0)
           for key in ('prompt_a', 'delayed_a')):
        raise RuntimeError(f'{shot.shot_id}: invalid carrier current')
    carrier['audit']['solver_warnings'] = sorted({str(w.message) for w in captured})
    carrier['audit']['integration_grid'] = dict(policy=GRID_POLICY, points=len(time),
        requested_step_ns=config.step_ns, maximum_step_s=float(np.max(np.diff(time))),
        minimum_step_s=float(np.min(np.diff(time))))
    return dict(time_s=time, prompt_a=carrier['prompt_a'], delayed_a=carrier['delayed_a'],
                area_cm2=config.area_cm2, profile=profile, carrier_audit=carrier['audit'])


def source_current(components, candidate):
    """Recompose current exactly; recalculate circuit voltage instead of scaling it."""
    area, ratio = float(candidate['area_cm2']), float(candidate['prompt_ratio'])
    if not np.isfinite([area, ratio]).all() or min(area, ratio) <= 0:
        raise ValueError('Readout coefficients must be positive and finite')
    return (area/components['area_cm2'])*(components['delayed_a']+ratio*components['prompt_a'])


def calculate_candidates(shot, components, candidate_list):
    voltages, audits = [], []
    for candidate in candidate_list:
        voltage, audit = calculate(components['time_s'], source_current(components, candidate),
                                   load_ohm=shot.load_ohm, bias_v=shot.bias_v)
        if not np.isfinite(voltage).all() or audit['max_kcl_residual_a'] > 1e-8:
            raise RuntimeError(f'{shot.shot_id}: circuit output/current balance failed')
        audit['fitted_parameters_note'] = 'Circuit laws have zero fitted parameters; readout calibration is recorded separately.'
        voltages.append(voltage)
        audits.append(audit)
    return np.asarray(voltages), audits


def score_candidate(time, measured, prediction_time, voltage, exposure_s, shot_id, *, window=None):
    """First pulse; only shot27306 receives the declared onset-to-1us exception."""
    window = select_first_pulse(time, measured, exposure_s) if window is None else dict(window)
    if window['valid'] and (window['onset_s'] < prediction_time[0]
                            or window['end_s'] > prediction_time[-1]):
        window.update(valid=False, reason='pulse_outside_prediction_domain')
    score = score_first_pulse(time, measured, np.interp(time, prediction_time, voltage),
                              exposure_s, window=window)
    score['scoring_policy'] = 'Complete first pulse; original measured samples and voltages'
    if shot_id == 'shot27306' and not window['valid']:
        from GUI.presentation_metrics import physics_fallback
        try:
            if time[-1] < 1e-6-1e-15:
                raise ValueError('Measured response does not cover fallback through 1 us')
            fallback = physics_fallback(time, measured, prediction_time, voltage, window)
        except ValueError as error:
            score['fallback_failure'] = str(error)
        else:
            score.update(fallback, valid=fallback['nrmse_pct'] is not None,
                         window=window, reason='declared_incomplete_pulse_exception')
    return score


def select_calibration(training_shot_ids, loss_by_shot, candidate_list, *, area_only=False):
    """Equal-shot normalized MSE selection; accepts ONLY admitted training rows."""
    ids = list(training_shot_ids)
    if len(ids) < 2 or len(set(ids)) != len(ids) or set(loss_by_shot) != set(ids):
        raise ValueError('Supply exactly the unique admitted training-shot rows')
    losses = np.asarray([loss_by_shot[key] for key in ids], dtype=float)
    if (losses.shape != (len(ids), len(candidate_list)) or not np.isfinite(losses).all()
            or np.any(losses < 0)):
        raise ValueError('Every training shot needs finite nonnegative losses for every candidate')
    eligible = [i for i, c in enumerate(candidate_list)
                if not area_only or c['prompt_ratio'] == 1.]
    if not eligible:
        raise ValueError('Area-only calibration needs a unit-ratio candidate')
    mean = losses.mean(axis=0)
    best = min(eligible, key=lambda i: mean[i])
    return dict(candidate_index=best, **candidate_list[best], fitted_on_shots=ids,
                training_mean_normalized_mse=float(mean[best]),
                training_mean_nrmse_pct=float(np.mean(100*np.sqrt(losses[:, best]))),
                training_nrmse_pct_by_shot={key: float(100*np.sqrt(losses[i, best]))
                                           for i, key in enumerate(ids)},
                candidate_indices=eligible,
                training_objective_by_candidate=[float(v) if i in eligible else None
                                                  for i, v in enumerate(mean)])


def _worker(arguments):
    import torch
    torch.set_num_threads(1)
    shot, config, grid = arguments
    components = current_components(shot, config)
    voltage, audits = calculate_candidates(shot, components, grid)
    return shot.shot_id, components, voltage, audits


def _save_bank(directory, shots, config, grid, workers):
    arguments = [(shot, config, grid) for shot in shots]
    pool = (ProcessPoolExecutor(max_workers=workers,
                               mp_context=multiprocessing.get_context('spawn')) if workers > 1 else None)
    try:
        results = pool.map(_worker, arguments) if pool else map(_worker, arguments)
        for index, (shot_id, source, voltage, audits) in enumerate(results):
            folder = directory/'folds'/shot_id
            folder.mkdir(parents=True)
            np.savez_compressed(folder/'candidate_bank.npz', time_s=source['time_s'],
                prompt_a=source['prompt_a'], delayed_a=source['delayed_a'], voltage_v=voltage)
            profile = source['profile']
            np.savez_compressed(folder/'radiation_input.npz', time_s=profile['time_s'],
                fraction=profile['fraction'], time_origin_s=profile['time_origin_s'])
            write_json(folder/'input_audit.json', dict(pcd=profile['audit'],
                carrier=source['carrier_audit'], circuits=audits))
            print(f'Frozen candidate bank {index+1}/{len(shots)}: {shot_id}', flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def _fit_fold(directory, held, shots, grid, scores_for, config):
    ids = [s.shot_id for s in shots if s.shot_id != held.shot_id]
    losses = {key: [(row['nrmse_pct']/100)**2 if row['valid'] else np.nan
                    for row in scores_for(key)] for key in ids}
    choices = {key: select_calibration(ids, losses, grid, area_only=area_only)
               for key, area_only in [('area_only', True), ('area_and_ratio', False)]}
    folder = directory/'folds'/held.shot_id
    with np.load(folder/'candidate_bank.npz') as bank:
        source = dict(prompt_a=bank['prompt_a'], delayed_a=bank['delayed_a'], area_cm2=config.area_cm2)
        np.savez_compressed(folder/'calibrated_prediction.npz', time_s=bank['time_s'],
            voltage_v=np.asarray([bank['voltage_v'][c['candidate_index']] for c in choices.values()]),
            current_a=np.asarray([source_current(source, c) for c in choices.values()]))
    write_json(folder/'calibration.json', dict(held_out=held.shot_id, methods=choices,
        fitted_readout_parameters={'area_only': 1, 'area_and_ratio': 2}, fitted_circuit_parameters=0,
        objective='Equal-shot mean squared (first-pulse NRMSE / 100)',
        selection='Exact predeclared grid; ties choose first area/ratio in ascending order',
        held_response_used=False))
    frozen = {name: digest(folder/name) for name in ('calibration.json', 'calibrated_prediction.npz')}
    write_json(folder/'prediction_barrier.json', dict(files=frozen,
        status='calibrated_parameters_and_held_prediction_frozen_before_held_response_scoring'))
    verify_files(folder, frozen)
    return choices


def run(name, *, calibrate=False, data_dir='data', workers=4, config=None, root=ROOT, shots=None):
    """Fresh fixed sweep; optionally add area-only and joint whole-shot LOOCV."""
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 32:
        raise ValueError('Workers must be an integer from 1 to 32')
    config = config or ReadoutConfig()
    directory = study_path(name, root)
    if directory.exists():
        raise FileExistsError('Use a fresh study name to preserve existing results')
    shots, source_directory, time_checks = select_source(
        get_experiments() if shots is None else shots, data_dir, root)
    if (len(shots) < 3 or len({s.shot_id for s in shots}) != len(shots)
            or {s.diode for s in shots} != {'SMAJ400A'}):
        raise ValueError('Use at least 3 distinct complete SMAJ400A experiments')
    if len({(s.csv_path.resolve(), s.response_col) for s in shots}) != len(shots):
        raise ValueError('Each shot must have a distinct response record')
    grid = candidates(config, calibrate=calibrate)
    source_hashes = {p: digest(ROOT/p) for p in SOURCE_FILES}
    directory.mkdir(parents=True)
    (directory/'images').mkdir()
    protocol = dict(kind='photocurrent_readout', config=asdict(config), calibrated=calibrate,
        known_shots=[known(s) for s in shots], data_directory=str(source_directory),
        time_checks=time_checks, candidates=grid, fixed_ratios=FIXED_RATIOS,
        source_sha256=source_hashes, model_config=asdict(ModelConfig()), integration_grid=GRID_POLICY,
        source_equation='I = (A / fixed_area) * (delayed_current + rho * prompt_current)',
        input='Independent recorded PCD shape and known experimental conditions',
        measurement='Original voltages times fixed metadata polarity; no fitted shift, baseline or scale',
        circuit='Existing native report-node circuit; no Xyce, new capacitance or changed diode laws',
        scoring='Complete first pulse; shot27306 alone uses detected onset through 1 us if incomplete',
        calibration='Exact grid; equal-shot mean normalized MSE on other shots only',
        interpretation='Effective readout calibration, not measured device geometry or a new carrier equation',
        limitations=['Prescribed carrier source has no voltage feedback',
                    'PCD timing and detector linearity remain assumptions',
                    'No cable, scope input capacitance or finite bias supply model',
                    'Grid optimum is not a continuous global optimum'],
        xyce_runs=0, neural_training_runs=0)
    write_json(directory/'photocurrent.json', protocol)
    _save_bank(directory, shots, config, grid, workers)
    if source_hashes != {p: digest(ROOT/p) for p in SOURCE_FILES}:
        raise RuntimeError('Source changed while generating candidate predictions')
    bank_files = [directory/'photocurrent.json']+list((directory/'folds').glob('*/*'))
    write_json(directory/'candidate_barrier.json', dict(
        status='all_input_only_candidate_predictions_frozen_before_any_diode_response_access',
        files={str(p.relative_to(directory)): digest(p) for p in bank_files}))
    verify_files(directory, json.loads((directory/'candidate_barrier.json').read_text())['files'])

    by_id, cache = {s.shot_id: s for s in shots}, {}
    def scores_for(shot_id):
        if shot_id not in cache:
            shot = by_id[shot_id]
            time, measured = load_response(shot)
            measured = measured*shot.polarity  # Fixed instrumentation metadata, never fitted.
            folder = directory/'folds'/shot_id
            window = select_first_pulse(time, measured, shot.exposure_s)
            with np.load(folder/'candidate_bank.npz') as bank:
                cache[shot_id] = [score_candidate(time, measured, bank['time_s'], voltage,
                    shot.exposure_s, shot_id, window=window) for voltage in bank['voltage_v']]
            np.savez_compressed(folder/'measurement.npz', time_s=time, measured_v=measured)
            write_json(folder/'pulse_window.json', window)
            write_json(folder/'candidate_scores.json', cache[shot_id])
        return cache[shot_id]

    rows = []
    if calibrate:
        for held in shots:
            choices = _fit_fold(directory, held, shots, grid, scores_for, config)
            # Selection and the saved prediction are complete before this
            # fold requests its excluded response for evaluation.
            held_scores = scores_for(held.shot_id)
            for method, selected in choices.items():
                rows.append(dict(shot_id=held.shot_id, method=method, evaluation='whole-shot LOOCV',
                    **selected, metrics=held_scores[selected['candidate_index']]))
            print('Calibrated and scored held-out '+held.shot_id, flush=True)
    for shot in shots:
        for ratio in FIXED_RATIOS:
            index = next(i for i, c in enumerate(grid)
                         if c['area_cm2'] == config.area_cm2 and c['prompt_ratio'] == ratio)
            rows.append(dict(shot_id=shot.shot_id, method=f'fixed_ratio_{ratio:g}',
                evaluation='unfitted forward calculation', candidate_index=index,
                **grid[index], metrics=scores_for(shot.shot_id)[index]))
    comparison = []
    for method in dict.fromkeys(row['method'] for row in rows):
        values = [row['metrics']['nrmse_pct'] for row in rows
                  if row['method'] == method and row['metrics']['valid']]
        comparison.append(dict(method=method, valid_shots=len(values), total_shots=len(shots),
            mean_nrmse_pct=float(np.mean(values)) if values else None,
            median_nrmse_pct=float(np.median(values)) if values else None,
            min_nrmse_pct=float(np.min(values)) if values else None,
            max_nrmse_pct=float(np.max(values)) if values else None))
    write_json(directory/'summary.json', dict(rows=rows, comparison=comparison))
    if source_hashes != {p: digest(ROOT/p) for p in SOURCE_FILES}:
        raise RuntimeError('Source changed during calibration or scoring')
    files = [directory/'summary.json']+list((directory/'folds').glob('*/*'))
    write_json(directory/'evaluation_manifest.json', dict(
        candidate_barrier_sha256=digest(directory/'candidate_barrier.json'),
        response_sha256={s.shot_id: digest(s.csv_path) for s in shots},
        files={str(p.relative_to(directory)): digest(p) for p in files}))
    from .photocurrent_reporting import build_viewer
    build_viewer(directory)
    return directory


def verify_study(directory):
    directory = Path(directory)
    candidate = directory/'candidate_barrier.json'
    verify_files(directory, json.loads(candidate.read_text())['files'])
    manifest = json.loads((directory/'evaluation_manifest.json').read_text())
    if digest(candidate) != manifest['candidate_barrier_sha256']:
        raise ValueError('Candidate barrier changed')
    verify_files(directory, manifest['files'])
    for folder in (directory/'folds').iterdir():
        barrier = folder/'prediction_barrier.json'
        if barrier.exists():
            verify_files(folder, json.loads(barrier.read_text())['files'])
