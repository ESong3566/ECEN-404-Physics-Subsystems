"""Generate explicitly simulated SMAJ400A waveforms, never experimental labels.

The unchanged finite-volume ADE supplies current to the unchanged report-node
circuit. Only experiment CONDITIONS define the design range; no measured diode
or PCD trace is read. This is a simulator-learning dataset, not new experiments.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import warnings
import zipfile

import numpy as np

from experimental_setup.experiments import read_database
from radiation_pinn.data import Shot
from PINN.physics import ModelConfig
from .deterministic_physics import CarrierSolver, SolverConfig
from .barephysics.setup_model import calculate

ROOT = Path(__file__).resolve().parents[2]
LOADS = (81.3, 1e6)
BIASES = (0., -5.25)
AREA_CM2 = float(np.sqrt(1e-7))
SOURCE_FILES = (
    'validation/physics/synthetic_data.py', 'validation/physics/deterministic_physics.py',
    'validation/physics/barephysics/setup_model.py', 'PINN/physics.py',
    'radiation_pinn/voltage_circuit.py', 'radiation_pinn/radiation_input.py',
    'PINN/radiation_input.py', 'experimental_setup/netlists/3Diodes.lib',
    'experimental_setup/experiments.py', 'experimental_setup/experiments.csv',
    'experimental_setup/provenance.json',
)


@dataclass(frozen=True)
class GeneratorConfig:
    count: int = 200
    seed: int = 1729
    points: int = 6001
    area_cm2: float = AREA_CM2
    end_us: float = 12.
    step_ns: float = .5
    cells: int = 80

    def __post_init__(self):
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 4 or self.count % 4:
            raise ValueError('Count must be a positive multiple of four (balanced loads and biases)')
        if isinstance(self.points, bool) or not isinstance(self.points, int) or self.points < 100:
            raise ValueError('Use at least 100 output points')
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError('Seed must be a nonnegative integer')
        if (not np.isfinite([self.area_cm2, self.end_us, self.step_ns]).all()
                or self.area_cm2 <= 0 or not 1 <= self.end_us <= 20
                or not 0 < self.step_ns <= 1):
            raise ValueError('Require positive area, end 1–20 µs and integration step 0–1 ns')
        SolverConfig(cells=self.cells)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def condition_bounds(shots):
    """Intersect load-specific marginal bounds within each known bias category."""
    bounds = {}
    for bias in BIASES:
        strata = [[s for s in shots if s.diode == 'SMAJ400A'
                   and s.bias_v == bias and s.load_ohm == load] for load in LOADS]
        if any(not rows for rows in strata):
            raise ValueError('Enabled metadata must cover both requested loads at both biases')
        result = {}
        for attribute in ('dose_rate_rad_s', 'exposure_s'):
            low = max(min(getattr(s, attribute) for s in rows) for rows in strata)
            high = min(max(getattr(s, attribute) for s in rows) for rows in strata)
            if not 0 < low <= high:
                raise ValueError(f'No positive shared {attribute} range at bias {bias}')
            result[attribute] = [float(low), float(high)]
        bounds[str(bias)] = result
    return bounds


def make_design(config, bounds):
    """Pair loads under identical conditions; keep paired siblings in one split."""
    rng = np.random.default_rng(config.seed)
    families = []
    per_bias = config.count // 4
    for bias in BIASES:
        # Stratification covers each marginal range; the shuffled columns do
        # not claim a measured joint dose–duration distribution.
        u = (np.arange(per_bias) + rng.random(per_bias)) / per_bias
        v = (np.arange(per_bias) + rng.random(per_bias)) / per_bias
        rng.shuffle(v)
        limits = bounds[str(bias)]
        d0, d1 = limits['dose_rate_rad_s']
        w0, w1 = limits['exposure_s']
        assignment = rng.permutation(per_bias)
        split = np.full(per_bias, 'test', dtype=object)
        split[assignment[:int(.8 * per_bias)]] = 'train'
        split[assignment[int(.8 * per_bias):int(.9 * per_bias)]] = 'validation'
        for index in range(per_bias):
            families.append({
                'family_id': f'family{len(families)+1:04d}', 'split': str(split[index]),
                'bias_v': bias, 'dose_rate_rad_s': float(np.exp(np.log(d0)+u[index]*np.log(d1/d0))),
                'exposure_s': float(w0+v[index]*(w1-w0)),
            })
    return families


def gaussian_profile(exposure_s):
    """Gaussian at t=0 with declared FWHM; truncate negligible ±3-FWHM tails."""
    phase = np.linspace(-3., 3., 601)
    fraction = np.exp(-4*np.log(2)*phase**2)
    fraction[[0, -1]] = 0.
    origin = -3*float(exposure_s)
    return (phase*exposure_s-origin, fraction), origin


def integration_grid(config, output_time, *, refine=1):
    start, stop = float(output_time[0]), float(output_time[-1])
    transition = min(1e-6, stop)
    early = np.linspace(start, transition,
                        int(np.ceil((transition-start)/(config.step_ns*1e-9/refine)))+1)
    late = np.linspace(transition, stop,
                       int(np.ceil((stop-transition)/(config.step_ns*10e-9/refine)))+1)
    # Preserve exact output knots while removing roundoff-near internal copies.
    # Otherwise shifting to the radiation origin can collapse adjacent times.
    internal = np.unique(np.r_[early, late])
    internal = internal[np.r_[True, np.diff(internal) > 1e-18]]
    position = np.searchsorted(output_time, internal)
    left = output_time[np.maximum(0, position-1)]
    right = output_time[np.minimum(len(output_time)-1, position)]
    distant = np.minimum(abs(internal-left), abs(internal-right)) > 1e-18
    return np.sort(np.r_[internal[distant], output_time])


def simulate_family(family, config, *, refine=1, refine_cells=False):
    """No file/response access: deterministic calculation from known inputs."""
    output_time = np.linspace(-.2e-6, config.end_us*1e-6, config.points)
    grid = integration_grid(config, output_time, refine=refine)
    profile, origin = gaussian_profile(family['exposure_s'])
    if grid[0] >= origin:
        raise ValueError('Integration domain must contain zero-source leading history')
    model = ModelConfig()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('default', RuntimeWarning)
        carrier = CarrierSolver(model, SolverConfig(cells=config.cells*(2 if refine_cells else 1))).solve(
            grid-origin, dose_rate_rad_s=family['dose_rate_rad_s'], exposure_s=family['exposure_s'],
            area_cm2=config.area_cm2, current_sign=1., radiation_profile=profile)
    carrier['audit']['solver_warnings'] = sorted({str(w.message) for w in captured})
    current = carrier['current_a']
    balance = carrier['audit']['carrier_balance_relative_error']
    if balance is None or not np.isfinite(balance) or balance > 1e-4:
        raise RuntimeError(f'Carrier-balance check failed: {balance}')
    positions = np.searchsorted(grid, output_time)
    dose = family['dose_rate_rad_s']*np.interp(output_time-origin, *profile, left=0., right=0.)
    samples, audits = {}, {}
    for load in LOADS:
        voltage, audit = calculate(grid, current, load_ohm=load, bias_v=family['bias_v'])
        values = np.column_stack((output_time, voltage[positions], current[positions], dose))
        if not np.isfinite(values).all() or audit['max_kcl_residual_a'] > 1e-8:
            raise RuntimeError('Nonfinite waveform or excessive circuit current-balance residual')
        samples[load] = values
        audits[load] = audit
    return {'family': family, 'samples': samples, 'carrier': carrier['audit'], 'circuits': audits,
            'integration_points': len(grid), 'output_points': len(output_time)}


def _worker(arguments):
    # Parallelism is across independent families, not nested BLAS/PyTorch pools.
    import torch
    torch.set_num_threads(1)
    return simulate_family(*arguments)


def refinement_check(families, config):
    """Check both dose extremes at each bias; never choose settings by fit error."""
    selected = []
    for bias in BIASES:
        ordered = sorted((f for f in families if f['bias_v'] == bias), key=lambda f: f['dose_rate_rad_s'])
        selected.extend([ordered[0], ordered[-1]] if len(ordered) > 1 else ordered)
    rows = []
    for family in selected:
        base = simulate_family(family, config)
        fine = simulate_family(family, config, refine=2, refine_cells=True)
        for load in LOADS:
            left, right = base['samples'][load], fine['samples'][load]
            voltage_scale = max(float(np.ptp(right[:, 1])), 1e-12)
            current_scale = max(float(np.max(abs(right[:, 2]))), 1e-15)
            row = {'family_id': family['family_id'], 'load_ohm': load, 'bias_v': family['bias_v'],
                   'voltage_max_difference_pct_of_range': float(100*np.max(abs(left[:, 1]-right[:, 1]))/voltage_scale),
                   'current_max_difference_pct_of_peak': float(100*np.max(abs(left[:, 2]-right[:, 2]))/current_scale),
                   'base_solver_warnings': base['carrier']['solver_warnings'],
                   'refined_solver_warnings': fine['carrier']['solver_warnings']}
            rows.append(row)
    passed = all(r['voltage_max_difference_pct_of_range'] <= 3
                 and r['current_max_difference_pct_of_peak'] <= 3 for r in rows)
    return {'passed': passed, 'rows': rows, 'declared_tolerance_pct': 3.,
            'comparison': 'Double ADE cells and halve internal circuit time steps; same output grid',
            'meaning': 'Numerical consistency check only; not validation against experiment'}


def _dataset_card(config, bounds, counts):
    return f'''# Synthetic SMAJ400A diode waveforms

**SIMULATED DATA — NOT ADDITIONAL EXPERIMENTS OR VERIFIED DEVICE GROUND TRUTH.**

{config.count} waveforms: {config.count//2} at 81.3 Ω and {config.count//2} at 1 MΩ.
Each load has equal zero-bias and −5.25 V reverse-bias cases. `index.csv` lists
known inputs and output files. Each waveform CSV has {config.points} samples:
`time_s`, `voltage_v`, `source_current_a`, `radiation_dose_rate_rad_s`.
Time zero is the **incident Gaussian pulse peak**, not a fitted experimental trigger.
All time grids span −0.2 to {config.end_us:g} µs. The suggested common prompt window
is −0.2 to 1 µs; report prompt and full-record errors separately.

## How generated

An assumed Gaussian radiation pulse supplies the unchanged nonlinear ambipolar
diffusion solver (finite-volume ADE). Its prompt and collected carrier current
drives the existing native SMAJ400A circuit with corrected report-node wiring.
This generation performs no learning and does not call Xyce. Existing library
capacitance, series elements and transit time remain; no extra capacitor is added.
The fixed effective collection area is {config.area_cm2:.9g} cm². Remaining
material/geometry constants and circuit provenance are in `manifest.json`.

Dose is stratified logarithmically; FWHM is stratified linearly. Within each bias,
their allowed ranges are the intersection of the two load-specific marginal
ranges in the enabled SMAJ400A metadata. These are synthetic combinations inside
marginal ranges, not samples from an established joint experimental distribution.
No measured diode or PCD samples were read or copied. In particular, this Gaussian
input is **not** the recorded-PCD input used in the earlier deterministic plots;
that study's measured-error results do not apply to these generated waveforms.

## Use and partitioning

Load pairs share a `family_id`, dose, FWHM and bias; they belong to one declared
partition together. Use `split` from `index.csv` or group by `family_id` when
resplitting. Counts: {counts}. Do not split individual time samples or paired
siblings between training and validation. All families still share one simulator.

These data can test whether KAN/Siamese models learn this assumed simulator, or
support a separately labeled synthetic pretraining experiment. They cannot
increase the number of independent real experiments or establish real-shot
accuracy. Keep real whole-shot LOOCV separate; if synthetic assumptions/templates
are later fitted from experiments, fit them inside each training fold only.

## Assumptions and limitations

- Area, transport length, concentration and lifetimes are fixed effective assumptions.
- Current is prescribed independently of the voltage it creates; no coupled Poisson/thermal device solve.
- No measured PCD shape, measurement noise, cable/reflection model or finite bias-supply network.
- Bias changes the circuit operating point/readout; it does not change the carrier-source calculation.
- Voltage includes the calculated dark leakage level; no measured baseline, polarity or time alignment.
- `numerical_checks.json` checks discretization and conservation, not experimental accuracy.
- Recoverable numerical-Jacobian warnings, when reported by SciPy, remain in the
  audits; finite outputs, successful integration, conservation and refinement are
  checked independently. Warning-free execution is not a physical accuracy claim.

`manifest.json` and `checksums.json` identify settings, units, input-metadata and
source hashes. `images/` shows selected generated examples and input coverage.
The package contains no raw experimental waveforms or private reference files.
'''


def _plots(directory, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ('#0072b2', '#d55e00', '#009e73')
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for ax, (bias, load) in zip(axes.flat, [(b, r) for b in BIASES for r in LOADS]):
        matching = sorted((r for r in rows if r['bias_v'] == bias and r['load_ohm'] == load),
                          key=lambda r: r['dose_rate_rad_s'])
        for color, row in zip(colors, [matching[0], matching[len(matching)//2], matching[-1]]):
            curve = np.loadtxt(directory/row['file'], delimiter=',', skiprows=1)
            ax.plot(curve[:, 0]*1e6, curve[:, 1], color=color,
                    label=f"{row['dose_rate_rad_s']:.2e} rad/s")
        ax.set(title=f'{load:g} Ω | bias {bias:g} V', xlabel='Time (µs)', ylabel='Voltage (V)', xlim=(-.2, 1))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Synthetic Gaussian-input ADE + report-node circuit — assumed simulator', fontsize=14)
    fig.savefig(directory/'images/examples.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for bias, marker in zip(BIASES, ('o', '^')):
        selected = [r for r in rows if r['bias_v'] == bias and r['load_ohm'] == LOADS[0]]
        ax.scatter([r['dose_rate_rad_s'] for r in selected], [r['exposure_s']*1e9 for r in selected],
                   marker=marker, label=f'Bias {bias:g} V; both loads per point', s=24)
    ax.set(xscale='log', xlabel='Peak dose rate (rad/s)', ylabel='Radiation FWHM (ns)',
           title='Synthetic condition coverage; paired load families')
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(directory/'images/condition_coverage.png', dpi=160)
    plt.close(fig)


def run(study, *, count=200, seed=1729, points=6001, area_cm2=AREA_CM2,
        workers=8, end_us=12., step_ns=.5, cells=80, root=ROOT):
    """Generate a fresh shareable package; never touch experimental files."""
    import csv
    if not isinstance(study, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', study):
        raise ValueError('Use a simple fresh study name')
    if not isinstance(workers, int) or not 1 <= workers <= 32:
        raise ValueError('Workers must be between 1 and 32')
    config = GeneratorConfig(count, seed, points, area_cm2, end_us, step_ns, cells)
    directory = Path(root).resolve()/'results'/study
    if directory.exists():
        raise FileExistsError('Use a fresh study name; existing outputs are preserved')
    if directory.resolve() != directory or directory.parent.resolve() != Path(root).resolve()/'results':
        raise ValueError('Output must remain inside repository-local results')
    shots = sorted((Shot(**row) for row in read_database()['shots']
                    if row.get('eligible', True) and row['diode'] == 'SMAJ400A'),
                   key=lambda shot: shot.shot_id)
    bounds = condition_bounds(shots)
    families = make_design(config, bounds)
    minimum_width = min(f['exposure_s'] for f in families)
    if (config.end_us+.2)*1e-6/(config.points-1) > minimum_width/8:
        raise ValueError('Output grid must provide at least eight samples per smallest radiation FWHM')
    source = {name: digest(ROOT/name) for name in SOURCE_FILES}
    directory.mkdir(parents=True)
    (directory/'waveforms').mkdir()
    (directory/'images').mkdir()
    manifest = {'kind': 'synthetic_deterministic_dataset', 'status': 'generating',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'config': asdict(config),
        'model_config': asdict(ModelConfig()), 'solver_config': asdict(SolverConfig(cells=cells)),
        'model_config_note': 'Shared dataclass neural dimensions, neural decay envelope and area initialization are inactive here; actual fixed area is config.area_cm2',
        'condition_bounds': bounds, 'source_sha256': source, 'families': families,
        'diode': 'SMAJ400A', 'experimental_labels': False, 'measured_waveforms_read': False,
        'pcd_samples_read': False, 'training_runs': 0, 'xyce_runs': 0, 'fitted_parameters': 0,
        'radiation': 'Synthetic Gaussian, peak at t=0, specified FWHM, negligible tails truncated at ±3 FWHM',
        'scope': 'Learning an assumed simulator; not independent experiments or experimental LOOCV',
        'circuit': 'Native report-node diode circuit; no cable model or extra capacitance',
        'current_source': 'Fixed-area ADE magnitude, cathode-to-anode; no load/bias feedback into carriers',
        'units': {'time_s': 's', 'voltage_v': 'V', 'source_current_a': 'A', 'radiation_dose_rate_rad_s': 'rad(Si)/s'},
        'prompt_window_s': [-.2e-6, 1e-6]}
    write_json(directory/'manifest.json', manifest)
    rows, audits = [], []
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    try:
        print('Checking numerical refinement at dose extremes for both biases/loads', flush=True)
        refinement = refinement_check(families, config)
        write_json(directory/'numerical_preflight.json', refinement)
        if not refinement['passed']:
            raise RuntimeError('Numerical refinement exceeded declared 3% tolerance; generation stopped')
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for index, result in enumerate(pool.map(_worker, [(f, config) for f in families])):
                family = result['family']
                audits.append({'family': family, 'carrier': result['carrier'],
                               'circuits': result['circuits'], 'integration_points': result['integration_points']})
                for load, curve in result['samples'].items():
                    case_id = f"{family['family_id']}_{'81p3ohm' if load == 81.3 else '1Mohm'}"
                    file = f'waveforms/{case_id}.csv'
                    np.savetxt(directory/file, curve, delimiter=',',
                               header='time_s,voltage_v,source_current_a,radiation_dose_rate_rad_s',
                               comments='', fmt='%.17g')
                    rows.append({'case_id': case_id, **family, 'load_ohm': load, 'diode': 'SMAJ400A',
                                 'area_cm2': config.area_cm2, 'samples': len(curve), 'synthetic': True,
                                 'file': file, 'voltage_min_v': float(curve[:, 1].min()),
                                 'voltage_max_v': float(curve[:, 1].max()),
                                 'peak_source_current_a': float(curve[:, 2].max())})
                print(f'Generated {2*(index+1)}/{count} synthetic waveforms', flush=True)
        with (directory/'index.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(directory/'numerical_checks.json', {'refinement': refinement, 'families': audits})
        if source != {name: digest(ROOT/name) for name in SOURCE_FILES}:
            raise RuntimeError('Generation source or condition metadata changed during calculation')
        counts = {split: sum(r['split'] == split for r in rows) for split in ('train', 'validation', 'test')}
        manifest.update(status='completed', waveform_count=len(rows), partition_counts=counts,
                        completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(directory/'manifest.json', manifest)
        (directory/'README.md').write_text(_dataset_card(config, bounds, counts), encoding='utf-8')
        _plots(directory, rows)
        members = sorted(p for p in directory.rglob('*') if p.is_file())
        write_json(directory/'checksums.json', {str(p.relative_to(directory)): digest(p) for p in members})
        members.append(directory/'checksums.json')
        with zipfile.ZipFile(directory/'synthetic_waveforms.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in members:
                archive.write(path, arcname=f'{study}/{path.relative_to(directory).as_posix()}')
        print(f'Completed package: {directory / "synthetic_waveforms.zip"}', flush=True)
        return directory
    except BaseException as error:
        manifest.update(status='failed', failure=f'{type(error).__name__}: {error}')
        write_json(directory/'manifest.json', manifest)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', help='Fresh result-folder name')
    parser.add_argument('--count', type=int, default=200, help='Total waveforms, balanced across loads/biases (default: 200)')
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--points', type=int, default=6001, help='Common output samples per waveform')
    parser.add_argument('--area-cm2', type=float, default=AREA_CM2, help='Fixed unmeasured effective collection area')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--end-us', type=float, default=12.)
    parser.add_argument('--step-ns', type=float, default=.5, help='Fine internal step through 1 µs; later step is ten times larger')
    parser.add_argument('--cells', type=int, default=80)
    args = parser.parse_args(argv)
    run(args.study, count=args.count, seed=args.seed, points=args.points, area_cm2=args.area_cm2,
        workers=args.workers, end_us=args.end_us, step_ns=args.step_ns, cells=args.cells)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
