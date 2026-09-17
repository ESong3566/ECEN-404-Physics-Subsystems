"""Leakage-free PWL export and optional, repository-confined Xyce execution.

Current is in amperes. The default source direction is 0 -> TRIG, so a positive
exported current raises the load voltage for the zero-bias circuit. Physical
trigger time is recovered as t_physical = t_simulation - export_offset_s.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED = frozenset({'BruteForceResults', 'data', 'oldPINN', 'unused', 'venv', 'references', '.git', '.codex', '.agents'})


class XyceUnavailable(RuntimeError):
    """No explicitly selected or safely discovered executable is available."""


def confined_path(path, repository_root=PROJECT_ROOT, *, must_exist=False) -> Path:
    """Resolve symlinks and reject escapes and protected read-only paths."""
    root = Path(repository_root).resolve()
    value = Path(path)
    candidate = value if value.is_absolute() else root / value
    for checked in (candidate.absolute(), candidate.resolve()):
        try:
            relative = checked.relative_to(root)
        except ValueError as exc:
            raise ValueError(f'Path must stay inside repository {root}: {path}') from exc
        if relative.parts and relative.parts[0] in PROTECTED:
            raise ValueError(f'Protected read-only path cannot be a circuit artifact: {path}')
    resolved = candidate.resolve()
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f'Required project-local file does not exist: {resolved}')
    return resolved


def export_pwl(time_s, current_a, output_path, *, current_sign=1.0,
               metadata=None, repository_root=PROJECT_ROOT) -> dict[str, Any]:
    """Write a strict two-column PWL plus reversible time/sign metadata.

    This function accepts predictions only; it has no response-loading API.
    No amplitude fitting, clipping, smoothing, or response-based alignment occurs.
    The sign must be fixed by the model/instrumentation convention, never chosen
    using a held-out response. It is restricted to +1 or -1.
    """
    t = np.asarray(time_s, dtype=np.float64)
    i = np.asarray(current_a, dtype=np.float64)
    if t.ndim != 1 or i.ndim != 1 or t.shape != i.shape or len(t) < 2:
        raise ValueError('PWL requires equal one-dimensional time/current arrays with >=2 samples')
    if not np.isfinite(t).all() or not np.isfinite(i).all():
        raise ValueError('PWL time and current must contain only finite values')
    if not np.all(np.diff(t) > 0):
        raise ValueError('PWL time must be strictly increasing (no duplicates)')
    if current_sign not in (-1.0, 1.0):
        raise ValueError('current_sign must be fixed +1 or -1, never an amplitude multiplier')
    output = confined_path(output_path, repository_root)
    meta_path = confined_path(output.with_suffix('.metadata.json'), repository_root)
    offset = max(0.0, -float(t[0]))
    simulation_t = t + offset
    simulation_i = float(current_sign) * i
    if not np.all(np.diff(simulation_t) > 0):
        raise ValueError('Time offset loses distinct samples at float64 precision')
    prepend = bool(simulation_t[0] > 0)
    if prepend:
        simulation_t = np.r_[0.0, simulation_t]
        simulation_i = np.r_[0.0, simulation_i]
    payload = {
        'schema_version': 1,
        'time_units': 's', 'current_units': 'A',
        'export_offset_s': offset,
        'inverse_time_mapping': 'physical_time_s = simulation_time_s - export_offset_s',
        'physical_start_s': float(t[0]), 'physical_end_s': float(t[-1]),
        'simulation_start_s': float(simulation_t[0]),
        'simulation_end_s': float(simulation_t[-1]),
        'current_sign': float(current_sign),
        'source_direction': '0 -> TRIG',
        'sample_count': int(len(simulation_t)),
        'prepended_zero_origin': prepend,
        'prediction_metadata': {} if metadata is None else metadata,
    }
    # Validate metadata before writing either artifact.
    json.dumps(payload, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, np.column_stack((simulation_t, simulation_i)), fmt='%.17e')
    payload['pwl_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return payload


def resolve_executable(explicit=None) -> str:
    """Choose explicit option, then XYCE_EXE, then PATH/standard installations.

    A missing explicit/environment selection is an error rather than an implicit
    fallback to a different installation. No shell expansion is performed.
    """
    selected = explicit if explicit is not None else os.environ.get('XYCE_EXE')
    if selected:
        selected = str(selected)
        found = shutil.which(selected)
        if found:
            return str(Path(found).resolve())
        candidate = Path(selected).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        raise XyceUnavailable(f'Xyce executable not found: {selected}. Supply --xyce-exe or set XYCE_EXE.')
    for name in ('Xyce', 'xyce', 'xyce.exe'):
        found = shutil.which(name)
        if found:
            return str(Path(found).resolve())
    bases = [Path('/mnt/c/Program Files')]
    if os.environ.get('ProgramFiles'):
        bases.append(Path(os.environ['ProgramFiles']))
    for base in bases:
        candidates = sorted(base.glob('Xyce*/bin/xyce.exe'), reverse=True) if base.is_dir() else []
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate.resolve())
    raise XyceUnavailable('Xyce is unavailable. Export still works; install Xyce and pass --xyce-exe or set XYCE_EXE.')


def prepare_circuit(fold_dir, *, load_ohm, bias_v=0.0, diode='SMAJ400A',
                    pwl_name='pulse.txt', stop_time_s=None,
                    repository_root=PROJECT_ROOT) -> Path:
    """Create a fold-local zero/known-bias diode plus load circuit.

    The library was present in this repository before the refactor; manufacturer
    provenance and the detailed experimental circuit must still be verified.
    """
    fold = confined_path(fold_dir, repository_root)
    if fold == Path(repository_root).resolve():
        raise ValueError('Xyce requires a fold-specific subdirectory')
    load_ohm, bias_v = float(load_ohm), float(bias_v)
    if not np.isfinite(load_ohm) or load_ohm <= 0 or not np.isfinite(bias_v):
        raise ValueError('load_ohm must be finite and positive; bias_v must be finite')
    if diode != 'SMAJ400A':
        raise ValueError('This study circuit supports SMAJ400A only; cross-diode circuits require separate review')
    if Path(pwl_name).name != pwl_name or PureWindowsPath(pwl_name).name != pwl_name or '"' in pwl_name:
        raise ValueError('pwl_name must be a simple local filename')
    pwl = confined_path(fold / pwl_name, repository_root, must_exist=True)
    values = np.loadtxt(pwl, ndmin=2)
    if values.shape[1] != 2 or values.shape[0] < 2 or not np.isfinite(values).all():
        raise ValueError('PWL must have at least two finite time/current rows')
    if values[0, 0] < 0 or not np.all(np.diff(values[:, 0]) > 0):
        raise ValueError('Simulation PWL time must be nonnegative and strictly increasing')
    stop = float(values[-1, 0]) if stop_time_s is None else float(stop_time_s)
    if not np.isfinite(stop) or stop <= 0 or stop > float(values[-1, 0]):
        raise ValueError('stop_time_s must be positive and no later than the frozen PWL end')
    library = confined_path(Path(repository_root) / 'netlists' / '3Diodes.lib', repository_root, must_exist=True)
    target_library = confined_path(fold / '3Diodes.lib', repository_root)
    circuit = confined_path(fold / 'circuit.cir', repository_root)
    fold.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(library, target_library)
    step = min(1e-9, stop / 1000.0)
    circuit.write_text(
        '* SMAJ400A current-source component twin; verify circuit provenance before scientific interpretation\n'
        '.lib "3Diodes.lib" normal\n'
        'XD1 TRIG 0 SMAJ400A\n'
        f'VBIAS BIAS 0 {bias_v:.17e}\n'
        f'RLOAD BIAS TRIG {load_ohm:.17e}\n'
        f'IDR 0 TRIG PWL FILE "{pwl_name}"\n'
        f'.tran {step:.17e} {stop:.17e}\n'
        '.print tran format=csv file=simulation.csv V(TRIG) I(IDR)\n'
        '.options timeint method=gear\n'
        '.end\n'
    )
    return circuit


_ALLOWED_DIRECTIVES = {'.lib', '.endl', '.include', '.inc', '.model', '.subckt', '.ends', '.param',
                       '.global_param', '.global', '.tran', '.print', '.options', '.end', '.ic', '.nodeset', '.temp'}
_TOKEN = re.compile(r'"([^"\n]*)"|\'([^\'\n]*)\'|([^\s=]+)')
_FILE = re.compile(r'\bfile\s*(?:=\s*)?(?:"([^"\n]*)"|\'([^\'\n]*)\'|([^\s]+))', re.IGNORECASE)


def _tokens(line):
    return [next(item for item in match.groups() if item is not None) for match in _TOKEN.finditer(line)]


def _relative_file(raw, base, root):
    if not raw or Path(raw).is_absolute() or PureWindowsPath(raw).is_absolute() or '\\' in raw or ':' in raw:
        raise ValueError(f'Circuit file paths must be relative: {raw}')
    result = confined_path(base / raw, root)
    try:
        result.relative_to(base.resolve())
    except ValueError as exc:
        raise ValueError(f'Circuit dependency/output escapes its staging directory: {raw}') from exc
    return result


def validate_netlist(netlist_path, *, fold_dir, repository_root=PROJECT_ROOT) -> list[Path]:
    """Validate a conservative SPICE subset and all recursive local file inputs.

    Dependencies are interpreted relative to the top-level netlist directory,
    matching the simulation working directory. Output FILE paths must stay in
    the fold; absolute paths, symlink escapes and unsupported directives fail.
    """
    netlist = confined_path(netlist_path, repository_root, must_exist=True)
    fold = confined_path(fold_dir, repository_root)
    base = netlist.parent
    seen = set()
    dependencies = []
    outputs = []

    def visit(path):
        if path in seen:
            return
        seen.add(path)
        dependencies.append(path)
        for original in path.read_text().splitlines():
            line = original.strip()
            if not line or line.startswith('*'):
                continue
            # Existing model libraries use $ comment markers; no path expansion.
            line = line.split(';', 1)[0].strip()
            parts = _tokens(line)
            if not parts:
                continue
            directive = parts[0].lower()
            if directive.startswith('.') and directive not in _ALLOWED_DIRECTIVES:
                raise ValueError(f'Unsupported circuit directive {directive}; only declarative local transient circuits are allowed')
            if directive in ('.include', '.inc') or (directive == '.lib' and len(parts) >= 3):
                if len(parts) < 2:
                    raise ValueError(f'Missing dependency filename in {path.name}')
                child = _relative_file(parts[1], base, repository_root)
                if not child.is_file():
                    raise FileNotFoundError(f'Missing netlist dependency: {child}')
                visit(child)
            # Restrict all file-bearing keyword forms to the audited FILE syntax.
            for word in parts:
                if re.match(r'(?i)\w*file\w*', word) and word.lower() != 'file':
                    raise ValueError(f'Unsupported file-bearing circuit keyword: {word}')
            for match in _FILE.finditer(line):
                raw = next(value for value in match.groups() if value is not None)
                if directive == '.print':
                    outputs.append(_relative_file(raw, fold, repository_root))
                else:
                    child = _relative_file(raw, base, repository_root)
                    if not child.is_file():
                        # A reusable template may refer to the frozen fold PWL.
                        child = _relative_file(raw, fold, repository_root)
                    if not child.is_file():
                        raise FileNotFoundError(f'Missing circuit input file: {raw}')
                    dependencies.append(child)
    visit(netlist)
    staged_inputs = set()
    for dependency in dependencies:
        staged_inputs.add(dependency if dependency.is_relative_to(fold) else fold / dependency.relative_to(base))
    reserved = {fold / 'xyce.log', fold / 'xyce_status.json', fold / 'pulse.metadata.json'}
    if any(output in staged_inputs or output in reserved for output in outputs):
        raise ValueError('Circuit output may not overwrite a frozen input or runner metadata')
    return list(dict.fromkeys(dependencies))


def run_xyce(fold_dir, *, xyce_exe=None, skip=False, netlist_path=None,
             repository_root=PROJECT_ROOT, timeout_s=120) -> dict[str, Any]:
    """Run synchronously; persist stdout, stderr and machine-readable status.

    Return status skipped/unavailable/failed/timeout/completed. Completion means
    process exit zero only; downstream evaluation must validate its CSV output.
    No shell is used, and no installation files are copied or modified.
    """
    fold = confined_path(fold_dir, repository_root)
    if fold == Path(repository_root).resolve():
        raise ValueError('Xyce requires a fold-specific subdirectory')
    fold.mkdir(parents=True, exist_ok=True)
    log_path = confined_path(fold / 'xyce.log', repository_root)
    status_path = confined_path(fold / 'xyce_status.json', repository_root)
    result = {'status': 'skipped' if skip else 'pending', 'fold_dir': str(fold), 'command': None,
              'returncode': None, 'log_path': str(log_path)}
    stdout, stderr = '', ''
    try:
        if not skip:
            executable = resolve_executable(xyce_exe)
            selected = confined_path(netlist_path if netlist_path is not None else fold / 'circuit.cir', repository_root, must_exist=True)
            dependencies = validate_netlist(selected, fold_dir=fold, repository_root=repository_root)
            if selected.parent != fold:
                for source in dependencies:
                    if source.is_relative_to(fold):
                        continue
                    target = confined_path(fold / source.relative_to(selected.parent), repository_root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target != source:
                        if target.exists() and target.read_bytes() != source.read_bytes():
                            raise ValueError(f'Staging would overwrite a different existing fold input: {target}')
                        shutil.copyfile(source, target)
                selected = fold / selected.name
            staged_dependencies = validate_netlist(selected, fold_dir=fold, repository_root=repository_root)
            metadata_path = confined_path(fold / 'pulse.metadata.json', repository_root)
            if metadata_path.is_file():
                staged_dependencies.append(metadata_path)
            result['input_sha256'] = {str(path.relative_to(fold)): hashlib.sha256(path.read_bytes()).hexdigest() for path in staged_dependencies}
            simulation_path = confined_path(fold / 'simulation.csv', repository_root)
            before_stat = simulation_path.stat() if simulation_path.exists() else None
            before_signature = None if before_stat is None else (before_stat.st_mtime_ns, before_stat.st_size)
            command = [executable, selected.name]
            result['command'] = command
            completed = subprocess.run(command, cwd=str(fold), capture_output=True,
                                       text=True, timeout=float(timeout_s), check=False)
            stdout, stderr = completed.stdout or '', completed.stderr or ''
            result.update(status='completed' if completed.returncode == 0 else 'failed', returncode=completed.returncode)
            after_stat = simulation_path.stat() if simulation_path.exists() else None
            after_signature = None if after_stat is None else (after_stat.st_mtime_ns, after_stat.st_size)
            result['simulation_output_updated'] = after_signature is not None and after_signature != before_signature
            if completed.returncode:
                result['error'] = f'Xyce exited with code {completed.returncode}; see xyce.log'
    except XyceUnavailable as exc:
        result.update(status='unavailable', error=str(exc))
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ''
        stderr = exc.stderr or ''
        result.update(status='timeout', error=f'Xyce exceeded timeout of {timeout_s} seconds and was terminated')
    except (OSError, ValueError) as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    if isinstance(stdout, bytes):
        stdout = stdout.decode('utf-8', errors='replace')
    if isinstance(stderr, bytes):
        stderr = stderr.decode('utf-8', errors='replace')
    result['simulation_csv'] = str(fold / 'simulation.csv') if result['status'] == 'completed' and result.get('simulation_output_updated') else None
    if result['simulation_csv'] is not None:
        result['output_sha256'] = hashlib.sha256(Path(result['simulation_csv']).read_bytes()).hexdigest()
    log_path.write_text('COMMAND\n' + json.dumps(result['command']) + '\nSTDOUT\n' + stdout + '\nSTDERR\n' + stderr + '\nSTATUS\n' + json.dumps(result, indent=2) + '\n')
    status_path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


def load_simulation(csv_path, metadata_path, *, repository_root=PROJECT_ROOT):
    """Load finite Xyce TIME,V(TRIG) rows and invert the saved export offset."""
    import pandas as pd
    path = confined_path(csv_path, repository_root, must_exist=True)
    meta = json.loads(confined_path(metadata_path, repository_root, must_exist=True).read_text())
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    if 'TIME' not in frame or 'V(TRIG)' not in frame:
        raise ValueError('Xyce CSV must contain TIME and V(TRIG) columns')
    t = pd.to_numeric(frame['TIME'], errors='coerce').to_numpy(dtype=float)
    v = pd.to_numeric(frame['V(TRIG)'], errors='coerce').to_numpy(dtype=float)
    mask = np.isfinite(t) & np.isfinite(v)
    t, v = t[mask], v[mask]
    order = np.argsort(t, kind='stable')
    t, v = t[order], v[order]
    keep = np.r_[True, np.diff(t) > 0] if len(t) else np.array([], dtype=bool)
    t, v = t[keep], v[keep]
    if len(t) < 2:
        raise ValueError('Xyce CSV has fewer than two finite distinct time samples')
    offset = float(meta['export_offset_s'])
    if not np.isfinite(offset) or offset < 0:
        raise ValueError('Invalid PWL inverse time offset')
    return t - offset, v
