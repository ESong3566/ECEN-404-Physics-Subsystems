"""Cached, isolated inference-cost replay for completed internal-circuit runs.

The worker reuses the project's verified PyTorch/native arithmetic profiler.
Receipts live outside the source study; HTTP readers never train or replay.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import signal
import uuid

from .live_results import _config, digest, read_json, saved_file, study_path, verify_fold

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "live-native-inference-cost-v1"
SOURCES = (
    "GUI/live_cost.py", "GUI/live_results.py",
    "radiation_pinn/inference_accounting.py", "radiation_pinn/inference_cost.py",
    "radiation_pinn/pipeline.py", "radiation_pinn/voltage_circuit.py",
    "radiation_pinn/voltage_training.py", "radiation_pinn/baseline.py",
    "radiation_pinn/sampling.py", "radiation_pinn/data.py",
    "PINN/physics.py", "PINN/radiation_input.py",
    "experimental_setup/netlists/3Diodes.lib",
)
COMPONENTS = ("neural_supported_flops", "native_circuit_basic_flops",
              "carrier_core_basic_flops", "solver_linear_algebra_estimated_flops")
SCOPE = {"benchmark": "common_grid", "requested_samples": 4096,
         "horizon_s": [-.2e-6, 1e-6], "unit": "MFLOP / prediction",
         "label": "Covered inference arithmetic estimate",
         "method": "PyTorch FlopCounterMode plus instrumented internal-circuit arithmetic",
         "excludes": "Training, unsupported operators, transcendental-function prices, I/O and runtime overhead"}


def _write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _runtime():
    return {"source_sha256": {name: digest(ROOT / name) for name in SOURCES},
            "versions": {name: version(name) for name in ("torch", "numpy", "scipy")},
            "python": platform.python_version()}


def _identity(root, name):
    study = study_path(root, name)
    config, _, family, known, requested = _config(study)
    if family != "current_pinn" or config.get("prediction_backend") != "native":
        raise ValueError("Inference profiling requires a native current-PINN study")
    complete, barrier = read_json(study, "summary.json"), read_json(study, "prediction_barrier.json")
    ids = [row.get("shot_id") for row in complete.get("folds", []) if isinstance(row, dict)]
    if (complete.get("status") != "completed" or complete.get("prediction_backend") != "native"
            or len(ids) != len(requested) or set(ids) != set(requested)):
        raise ValueError("Inference profiling requires all requested predictions and scores to finish")
    files = barrier.get("files")
    if (barrier.get("status") != "all_requested_predictions_frozen_before_heldout_scoring"
            or not isinstance(files, dict)
            or files.get("study_config.json") != digest(saved_file(study, "study_config.json"))):
        raise ValueError("Inference profiling requires a matching whole-study prediction barrier")
    freezes = {}
    for shot in requested:
        relative = f"folds/{shot}/frozen.json"
        freezes[shot] = digest(saved_file(study, relative))
        if files.get(relative) != freezes[shot]:
            raise ValueError("A fold freeze no longer matches the whole-study prediction barrier")
    identity = {"schema": SCHEMA, "study": name, "scope": SCOPE, "runtime": _runtime(),
                "study_config_sha256": files["study_config.json"],
                "prediction_barrier_sha256": digest(saved_file(study, "prediction_barrier.json")),
                "freeze_sha256": freezes, "shots": requested}
    return study, identity, [shot["shot_id"] for shot in known]


def _cache(root, identity):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    base = Path(root).resolve() / "results"
    path = base / "_checks" / ("live_cost_" + key)
    for part in (base, base / "_checks", path):
        if part.is_symlink() or not part.resolve().is_relative_to(base.resolve()):
            raise ValueError("Linked inference-cost cache directories are not permitted")
    return path


def _process_token(pid):
    try:
        # Linux start time prevents an unrelated reused PID appearing live.
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def _empty(shots, status="not_profiled", error=None):
    return {"cost_status": status, "cost_completed_rows": 0, "cost_expected_rows": len(shots),
            "cost_scope": SCOPE, "cost_error": error,
            "rows": {shot: {"inference_mflop": None, "cost_status": status,
                             "cost_error": error} for shot in shots}}


def _checked_row(row, shot):
    if (row.get("shot_id") != shot or row.get("benchmark") != "common_grid"
            or row.get("requested_samples") != SCOPE["requested_samples"]
            or row.get("horizon_s") != SCOPE["horizon_s"]
            or row.get("status") != "verified_covered_arithmetic_estimate"
            or row.get("bitwise_replay") is not True):
        raise ValueError("Cached inference-cost row has an incompatible identity or scope")
    counts = [row.get(key) for key in (*COMPONENTS, "covered_arithmetic_estimate")]
    if (any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in counts)
            or counts[-1] <= 0 or sum(counts[:-1]) != counts[-1]):
        raise ValueError("Cached inference-cost row contains invalid operation counts")
    return counts[-1] / 1e6


def _verified_fold(study, shot, cohort):
    fold = saved_file(study, f"folds/{shot}/frozen.json").parent
    frozen = verify_fold(fold, shot_id=shot, family="current_pinn", cohort=cohort,
                         prediction_backend="native")
    barrier = read_json(study, "prediction_barrier.json")["files"]
    if any(barrier.get(f"folds/{shot}/{filename}") != digest(saved_file(fold, filename))
           for filename in (*frozen["files"], "frozen.json")):
        raise ValueError("Frozen fold differs from the whole-study prediction barrier")
    return fold


def cost_snapshot(root, name):
    """Read a compatible cache without inference or any source-study writes."""
    study, identity, cohort = _identity(root, name)
    result = _empty(identity["shots"])
    cache = _cache(root, identity)
    if not (cache / "current.json").exists():
        return result
    try:
        pointer = read_json(cache, "current.json")
        attempt = pointer.get("attempt")
        if not isinstance(attempt, str) or len(attempt) != 32 or any(c not in "0123456789abcdef" for c in attempt):
            raise ValueError("Invalid inference-cost attempt identifier")
        receipt = read_json(cache, f"{attempt}/receipt.json")
        if receipt.get("identity") != identity or receipt.get("status") not in {"profiling", "completed", "failed"}:
            raise ValueError("Inference-cost receipt does not match this frozen study and source")
        status = receipt["status"]
        if status == "profiling" and (not receipt.get("process_token") or
                _process_token(receipt.get("pid")) != receipt["process_token"]):
            status = "failed"
            receipt["error"] = "Inference profiling stopped before all folds finished"
        result = _empty(identity["shots"], status, receipt.get("error"))
        rows = receipt.get("rows")
        if not isinstance(rows, dict) or set(rows) - set(identity["shots"]):
            raise ValueError("Inference-cost receipt contains an invalid fold set")
        for shot, row in rows.items():
            if not isinstance(row, dict):
                raise ValueError("Invalid inference-cost row")
            if row.get("status") == "failed":
                result["rows"][shot] = dict(inference_mflop=None, cost_status="failed", cost_error=row.get("error"))
            else:
                try:
                    _verified_fold(study, shot, cohort)
                    profiles = read_json(cache, f"{attempt}/{shot}.json").get("profiles", [])
                    common = [profile for profile in profiles if profile.get("benchmark") == "common_grid"]
                    if common != [row]:
                        raise ValueError("Cached count differs from its saved profiler output")
                    value = _checked_row(row, shot)
                    result["rows"][shot] = dict(inference_mflop=value, cost_status="completed", cost_error=None)
                    result["cost_completed_rows"] += 1
                except (OSError, ValueError, TypeError, KeyError) as error:
                    result["rows"][shot] = dict(inference_mflop=None, cost_status="failed", cost_error=str(error))
                    result["cost_status"] = "failed"
        if status == "completed" and result["cost_completed_rows"] != len(identity["shots"]):
            result["cost_status"] = "failed"
            result["cost_error"] = "Completed inference-cost receipt is missing valid folds"
        return result
    except (OSError, ValueError, TypeError, KeyError) as error:
        return _empty(identity["shots"], "failed", str(error))


def profile_study(root, name):
    """Run in a dedicated process: global profiler patches must never touch HTTP threads."""
    import fcntl
    from radiation_pinn.inference_cost import LIMITATIONS, profile_pinn_fold

    study, identity, cohort = _identity(root, name)
    cache = _cache(root, identity)
    cache.mkdir(parents=True, exist_ok=True)
    lock_path = cache / "profile.lock"
    if lock_path.is_symlink():
        raise ValueError("Linked inference-cost locks are not permitted")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return cost_snapshot(root, name)
        if cost_snapshot(root, name)["cost_status"] == "completed":
            return cost_snapshot(root, name)
        attempt = uuid.uuid4().hex
        output = cache / attempt
        output.mkdir()
        receipt = {"identity": identity, "status": "profiling", "rows": {}, "error": None,
                   "pid": os.getpid(), "process_token": _process_token(os.getpid()),
                   "started_at": datetime.now(timezone.utc).isoformat(), "limitations": LIMITATIONS}
        _write(output / "receipt.json", receipt)
        _write(cache / "current.json", {"attempt": attempt})
        def stopped(signum, frame):
            raise KeyboardInterrupt("Inference profiling cancelled")
        previous_handler = signal.signal(signal.SIGTERM, stopped)
        try:
            for shot in identity["shots"]:
                try:
                    fold = _verified_fold(study, shot, cohort)
                    profiles = profile_pinn_fold(fold, "current_pinn", name, root=Path(root).resolve())
                    common = next(row for row in profiles if row["benchmark"] == "common_grid")
                    _checked_row(common, shot)
                    _write(output / f"{shot}.json", {"profiles": profiles})
                    receipt["rows"][shot] = common
                except Exception as error:
                    receipt["rows"][shot] = dict(status="failed", error=f"{type(error).__name__}: {error}")
                _write(output / "receipt.json", receipt)
                print(f"Inference cost: {len(receipt['rows'])}/{len(identity['shots'])} folds", flush=True)
            _, after, _ = _identity(root, name)
            if after != identity:
                raise ValueError("Study or inference source changed during cost replay")
            receipt["status"] = "failed" if any(row.get("status") == "failed" for row in receipt["rows"].values()) else "completed"
        except BaseException as error:
            receipt["status"], receipt["error"] = "failed", f"{type(error).__name__}: {error}"
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
            receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
            _write(output / "receipt.json", receipt)
        return cost_snapshot(root, name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--root", type=Path, default=ROOT)
    options = parser.parse_args(argv)
    result = profile_study(options.root.resolve(), options.study)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, allow_nan=False), flush=True)
    return 0 if result["cost_status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
