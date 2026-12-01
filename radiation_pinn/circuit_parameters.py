"""Three bounded effective SMAJ400A parameters, without editing its source library.

The factors are exploratory calibration bounds, not manufacturer tolerances.
Only DFOR.CJO, DFOR.TT and DFOR.RS may change. Circuit topology, all other diode
parameters and all other devices in the library remain exactly as supplied.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import math
from numbers import Real
from pathlib import Path
import re

from .path_safety import PROJECT_ROOT, confined_path

from project_paths import circuit_library

DEFAULT_LIBRARY = circuit_library(PROJECT_ROOT)
PARAMETER_NAMES = ("CJO", "TT", "RS")
FACTOR_BOUNDS = (0.1, 10.0)
UNITS = {"CJO": "F", "TT": "s", "RS": "ohm"}


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _factors(values):
    if not isinstance(values, Mapping):
        raise ValueError("Factors must map CJO, TT and/or RS to positive numbers")
    if set(values) - set(PARAMETER_NAMES):
        raise ValueError("Only DFOR CJO, TT and RS factors are supported")
    result = {}
    for name in PARAMETER_NAMES:
        value = values.get(name, 1.0)
        if isinstance(value, bool):
            raise ValueError(f"{name} factor must be finite and within {FACTOR_BOUNDS}")
        try:
            value = float(value)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{name} factor must be finite and within {FACTOR_BOUNDS}") from error
        if not math.isfinite(value) or not FACTOR_BOUNDS[0] <= value <= FACTOR_BOUNDS[1]:
            raise ValueError(f"{name} factor must be finite and within {FACTOR_BOUNDS}")
        result[name] = value
    return result


def validate_parameters(parameters, nominal):
    """Return factors only when every other parsed model/element stays nominal.

    Accepts checkpoint dictionaries as well as parsed libraries; no live file is
    required. All shape/value changes outside the three allowed fields fail.
    """
    if not isinstance(parameters, dict) or not isinstance(nominal, dict):
        raise ValueError("Circuit parameters must be model/element dictionaries")
    candidate = deepcopy(parameters)
    try:
        factors = {}
        for name in PARAMETER_NAMES:
            value = candidate["models"]["DFOR"][name]
            reference = nominal["models"]["DFOR"][name]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError("Circuit parameters must be real numbers")
            value = float(value)
            factor = value / reference
            # Serialized endpoint products can differ by a few machine ULPs.
            if not math.isfinite(factor) or factor <= 0 or (
                    factor < FACTOR_BOUNDS[0] and not math.isclose(factor, FACTOR_BOUNDS[0], rel_tol=1e-14)) or (
                    factor > FACTOR_BOUNDS[1] and not math.isclose(factor, FACTOR_BOUNDS[1], rel_tol=1e-14)):
                raise ValueError(f"DFOR.{name} is outside the fixed factor bounds {FACTOR_BOUNDS}")
            factors[name] = factor
            candidate["models"]["DFOR"][name] = reference
    except (KeyError, TypeError, ZeroDivisionError, OverflowError) as error:
        raise ValueError("Incomplete circuit parameter dictionary") from error
    if candidate != nominal:
        raise ValueError("Only bounded DFOR.CJO, DFOR.TT and DFOR.RS may differ from nominal")
    return factors


def _read_base(base_path):
    # Reuse the native parser's strict numerical/topology checks. The local
    # import avoids a cycle with the constructor's opt-in parameter validation.
    from .voltage_circuit import _load_library
    path = confined_path(base_path, must_exist=True)
    content = path.read_bytes()
    parsed = _load_library(path)[2]
    validate_parameters(parsed, _load_library()[2])
    return path, content, parsed


def describe_plan(base_path=DEFAULT_LIBRARY):
    """Describe fixed bounds before looking at any calibration response."""
    path, content, parsed = _read_base(base_path)
    nominal = {name: parsed["models"]["DFOR"][name] for name in PARAMETER_NAMES}
    return {"schema_version": 1, "device": "SMAJ400A", "model": "DFOR",
        "base_path": str(path), "original_sha256": _digest(content),
        "parameter_names": list(PARAMETER_NAMES), "factor_bounds": list(FACTOR_BOUNDS),
        "parameters": {name: {"nominal": value, "unit": UNITS[name],
            "value_bounds": [value*bound for bound in FACTOR_BOUNDS]}
            for name, value in nominal.items()},
        "interpretation": "Exploratory effective parameter factors, not manufacturer tolerances or identified microscopic properties; topology and all other parameters fixed."}


def _render(content, factors, nominal):
    text = content.decode("utf-8")
    starts = list(re.finditer(r"(?im)^[ \t]*\.SUBCKT[ \t]+SMAJ400A[ \t]+7[ \t]+1[ \t]*\r?$", text))
    if len(starts) != 1:
        raise ValueError("Expected exactly one SMAJ400A 7 1 subcircuit")
    start = starts[0]
    end = re.search(r"(?im)^[ \t]*\.ENDS\b", text[start.end():])
    if end is None:
        raise ValueError("Missing SMAJ400A .ENDS")
    stop = start.end()+end.start()
    body = text[start.end():stop]
    models = list(re.finditer(r"(?im)^[ \t]*\.MODEL[ \t]+DFOR[ \t]+D\b[^\r\n]*", body))
    if len(models) != 1:
        raise ValueError("Expected exactly one DFOR diode model")
    model_start = models[0].start()
    following = re.search(r"(?im)^[ \t]*\.(?:MODEL|ENDS)\b", body[models[0].end():])
    model_stop = len(body) if following is None else models[0].end()+following.start()
    block = body[model_start:model_stop]
    counts = dict.fromkeys(PARAMETER_NAMES, 0)
    pattern = re.compile(r"(?i)(?<![A-Z0-9_])(CJO|TT|RS)([ \t]*=[ \t]*)([^ \t()\r\n;]+)")

    def replace_value(match):
        name = match.group(1).upper()
        counts[name] += 1
        if float(match.group(3)) != nominal[name]:
            raise ValueError(f"DFOR.{name} does not match its parsed value")
        if factors[name] == 1.0:
            return match.group(0)  # Nominal files remain byte-for-byte identical.
        return match.group(1)+match.group(2)+f"{nominal[name]*factors[name]:.17e}"

    replaced = []
    for line in block.splitlines(keepends=True):
        if line.lstrip().startswith("*"):
            replaced.append(line)
        else:
            code, delimiter, comment = line.partition(";")
            replaced.append(pattern.sub(replace_value, code)+delimiter+comment)
    if any(count != 1 for count in counts.values()):
        raise ValueError("DFOR must define each of CJO, TT and RS exactly once")
    modified = body[:model_start]+"".join(replaced)+body[model_stop:]
    return (text[:start.end()]+modified+text[stop:]).encode("utf-8")


def _output(path):
    requested = Path(path)
    requested = requested if requested.is_absolute() else PROJECT_ROOT/requested
    # Reject links even when they resolve somewhere else inside the repository.
    for component in (requested, *requested.parents):
        if component == PROJECT_ROOT.parent:
            break
        if component.is_symlink():
            raise ValueError("Generated library path must not contain symbolic links")
    result = confined_path(requested)
    relative = result.relative_to(PROJECT_ROOT)
    if len(relative.parts) < 3 or relative.parts[0] != "results" or relative.parts[1] == "_archive":
        raise ValueError("Generated libraries belong under results/<study>/ or results/_checks/")
    return result


def write_library(base_path, output_path, factors):
    """Write one new circuit-library snapshot and return its complete provenance.

    Bare factor keys are CJO, TT and RS; omitted factors are one. Existing files
    are never overwritten. Use a unique candidate path for each calibration.
    """
    chosen = _factors(factors)
    output = _output(output_path)
    if output.exists():
        raise FileExistsError(f"Library already exists; choose a new candidate path: {output}")
    base, content, parsed = _read_base(base_path)
    nominal = {name: parsed["models"]["DFOR"][name] for name in PARAMETER_NAMES}
    actual = {name: nominal[name]*chosen[name] for name in PARAMETER_NAMES}
    modified = deepcopy(parsed)
    modified["models"]["DFOR"].update(actual)
    from .voltage_circuit import _load_library
    validate_parameters(modified, _load_library()[2])
    rendered = _render(content, chosen, nominal)
    output.parent.mkdir(parents=True, exist_ok=True)
    _output(output)  # Recheck newly created parent directories before opening.
    with output.open("xb") as stream:
        stream.write(rendered)
    return {"schema_version": 1, "device": "SMAJ400A", "model": "DFOR",
        "base_path": str(base), "output_path": str(output),
        "original_sha256": _digest(content), "output_sha256": _digest(rendered),
        "nominal_parameters": nominal, "parameters": actual, "factors": chosen,
        "factor_bounds": list(FACTOR_BOUNDS), "units": dict(UNITS),
        "interpretation": "Only three effective DFOR parameters varied; fixed bounds are exploratory, not tolerances. Original library is unchanged."}
