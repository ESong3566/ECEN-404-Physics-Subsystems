"""Read saved PINN comparisons without training, refreshing or opening raw data.

The browser receives display arrays and saved native-circuit scores separately.
"""
from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
SHOT = re.compile(r"shot[0-9]+\Z")
REFERENCE = "pinn_pcd1000_all21_20261105"
CONDITIONS = ("diode", "load_ohm", "bias_v", "dose_rate_rad_s", "exposure_s", "trigger_s", "polarity")


def study_path(root, name):
    if not isinstance(name, str) or not NAME.fullmatch(name) or name in (".", ".."):
        raise ValueError("Choose a saved study name, not a path")
    base = Path(root).resolve() / "results"
    path = base / name
    if path.is_symlink() or path.resolve().parent != base.resolve():
        raise ValueError("Study path escapes the results directory")
    if not path.is_dir():
        raise FileNotFoundError(f"No saved study: {name}")
    return path.resolve()


def saved_file(base, relative):
    base = Path(base).resolve()
    if not isinstance(relative, str) or Path(relative).is_absolute() or "\\" in relative:
        raise ValueError("Invalid saved artifact path")
    path = base / relative
    resolved = path.resolve()
    if not resolved.is_relative_to(base) or resolved == base:
        raise ValueError("Artifact escapes its study")
    # No links, even to another artifact inside the study: provenance names a file.
    cursor = path
    while cursor != base:
        if cursor.is_symlink():
            raise ValueError("Linked artifacts are not exposed by the web reader")
        cursor = cursor.parent
    if not path.is_file():
        raise FileNotFoundError(relative)
    return resolved


def read_json(base, name):
    path = saved_file(base, name)
    if path.stat().st_size > 20_000_000:
        raise ValueError("Saved metadata exceeds the web reader's size limit")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Saved metadata must be a JSON object")
    return value


def read_csv(base, name):
    path = saved_file(base, name)
    if path.stat().st_size > 100_000_000:
        raise ValueError("Saved table exceeds the web reader's size limit")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


@lru_cache(maxsize=512)
def _digest(path, size, modified, changed):
    del size, modified, changed
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            digest.update(part)
    return digest.hexdigest()


def digest(path):
    stat = path.stat()
    return _digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def verify_fold(fold, *, shot_id, family, cohort, prediction_backend=None):
    frozen = read_json(fold, "frozen.json")
    if prediction_backend == "native":
        expected_kind = ("early_pinn_prediction_freeze" if family == "early_pinn"
                         else "native_circuit_prediction_freeze")
        if frozen.get("kind") != expected_kind or frozen.get("prediction_backend") != "native":
            raise ValueError("Native study has an incompatible prediction freeze")
    identity = frozen.get("target_id" if family == "early_pinn" else "heldout_id")
    if identity != shot_id:
        raise ValueError("Frozen held-out identity does not match the requested shot")
    if family == "early_pinn":
        if frozen.get("kind") != "early_pinn_prediction_freeze" or frozen.get("prediction_ids") != [shot_id]:
            raise ValueError("Fold has no supported early-PINN prediction freeze")
    elif frozen.get("status") != "prediction_frozen_before_heldout_response_access":
        raise ValueError("Fold was not frozen before held-out response access")
    training = frozen.get("training_shots")
    if (not isinstance(training, list) or not all(isinstance(value, str) for value in training)
            or len(set(training)) != len(training) or set(training) != set(cohort) - {shot_id}):
        raise ValueError("Frozen training cohort must contain exactly the other known shots")
    files = frozen.get("files")
    required = {"prediction.npz", "checkpoint.pt"}
    if frozen.get("kind") == "native_circuit_prediction_freeze":
        if frozen.get("prediction_backend") != "native":
            raise ValueError("Native freeze has an incompatible prediction backend")
        required.update({"prediction.csv", "circuit_model.json", "3Diodes.lib"})
    if family == "early_pinn" and frozen.get("prediction_backend") == "native":
        required.update({"prediction.csv", "circuit_model.json", "3Diodes.lib", "circuit_library.lib",
                         "training_context.npz", "training_fit.json", "training_history.json"})
    if not isinstance(files, dict) or not required.issubset(files):
        raise ValueError("Fold has no supported prediction freeze")
    for name, expected in files.items():
        if digest(saved_file(fold, name)) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    return frozen


def _config(study):
    config = read_json(study, "study_config.json")
    family = config.get("model_family", "current_pinn")
    run = config.get("run_config", config.get("config", {}))
    if not isinstance(run, dict):
        raise ValueError("No valid saved run configuration")
    if family not in ("current_pinn", "early_pinn"):
        raise ValueError("Unsupported model family")
    if family == "current_pinn" and (run.get("target_mode") != "voltage" or run.get("circuit_mode") != "report-node"):
        raise ValueError("This workspace compares report-node voltage studies")
    shots = config.get("known_shots", config.get("shots", []))
    if isinstance(shots, dict):
        shots = list(shots.values())
    if (not isinstance(shots, list) or not shots
            or not all(isinstance(s, dict) and isinstance(s.get("shot_id"), str)
                       and SHOT.fullmatch(s["shot_id"]) for s in shots)):
        raise ValueError("No valid saved cohort")
    cohort = [s["shot_id"] for s in shots]
    if len(set(cohort)) != len(cohort):
        raise ValueError("Duplicate known shots in saved cohort")
    requested = config.get("requested_fold_ids", config.get("fold_ids", cohort))
    if (not isinstance(requested, list) or not requested
            or not all(isinstance(s, str) and SHOT.fullmatch(s) for s in requested)
            or len(set(requested)) != len(requested) or not set(requested).issubset(cohort)):
        raise ValueError("No valid saved fold selection")
    return config, run, family, shots, requested


def _score_rows(study, family):
    if family == "early_pinn":
        try:
            rows = read_csv(study, "metrics.csv")
        except FileNotFoundError:
            return []
        return [dict(shot_id=r["shot_id"], backend=r["backend"],
                     full=number(r.get("full_record_nrmse_pct")), pulse=number(r.get("pulse_nrmse_pct")))
                for r in rows if SHOT.fullmatch(r.get("shot_id", "")) and r.get("backend") == "native"]
    try:
        rows = read_csv(study, "loocv_summary.csv")
    except FileNotFoundError:
        return []
    result = []
    for r in rows:
        if not SHOT.fullmatch(r.get("shot_id", "")):
            continue
        for backend, full, pulse in (("native", "surrogate_voltage_nrmse", "surrogate_first_pulse_nrmse_pct"),):
            supported = r.get("surrogate_full_prediction_support")
            available = (str(r.get("requested", "")).strip().lower() == "true"
                         and r.get("status") == "prediction_frozen"
                         and str(supported).strip().lower() == "true")
            full_score = number(r.get(full)) if available else None
            result.append(dict(shot_id=r["shot_id"], backend=backend,
                               full=None if full_score is None else full_score*100,
                               pulse=number(r.get(pulse)) if available else None))
    return result


def _aggregate(rows, backend, requested):
    selected = [r for r in rows if r["backend"] == backend and r["shot_id"] in requested]
    if len({r["shot_id"] for r in selected}) != len(selected):
        raise ValueError("Duplicate saved scores for the same excluded shot")
    result = {"backend": backend}
    for key in ("full", "pulse"):
        values = [r[key] for r in selected if r[key] is not None]
        result[key] = dict(mean=mean(values) if values else None, count=len(values), expected=len(requested))
    return result


@lru_cache(maxsize=16)
def _metric_export(path, size, modified, changed):
    del size, modified, changed
    path = saved_file(Path(path).parent, Path(path).name)
    # Verified comparison exports contain seven sets of display waveforms and
    # exceed the ordinary metadata limit. Keep a separate bounded reader here.
    if path.stat().st_size > 100_000_000:
        raise ValueError("Saved metric export exceeds the web reader's size limit")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Saved metric export must be a JSON object")
    # Do not retain display arrays from up to sixteen reports in the cache.
    datasets = []
    for dataset in value.get("datasets", []):
        if not isinstance(dataset, dict) or not isinstance(dataset.get("rows"), list):
            continue
        rows = []
        for row in dataset["rows"]:
            if not isinstance(row, dict):
                raise ValueError("Saved metric export contains an invalid row")
            metrics = row.get("metrics")
            event = metrics.get("first_event") if isinstance(metrics, dict) else None
            rows.append(dict(shot_id=row.get("shot_id"), backend=row.get("backend"),
                             metrics={"first_event": event}))
        datasets.append(dict(source_study=dataset.get("source_study"),
                             model_family=dataset.get("model_family"), rows=rows))
    return {"datasets": datasets}


def _valid_first_event(event):
    from .comparison_metrics import FIRST_EVENT_POLICY_ID
    if (not isinstance(event, dict) or event.get("policy_id") != FIRST_EVENT_POLICY_ID
            or event.get("window_source") not in {"complete_first_pulse", "declared_step_fallback", "unavailable"}):
        return False
    value = event.get("nrmse_pct")
    if value is not None and (not isinstance(value, (int, float)) or number(value) is None):
        return False
    bounds = event.get("window_s")
    return (event["window_source"] == "unavailable" or
            isinstance(bounds, list) and len(bounds) == 2
            and all(isinstance(v, (int, float)) and number(v) is not None for v in bounds)
            and bounds[0] < bounds[1])


def _first_events(root, study, config, family, known, requested):
    """Read saved first-response scores; never score raw or display arrays here."""
    events, verified = {}, set()
    for shot in requested:
        try:
            fold = saved_file(study, f"folds/{shot}/frozen.json").parent
            verify_fold(fold, shot_id=shot, family=family, cohort=[s["shot_id"] for s in known],
                        prediction_backend=config.get("prediction_backend"))
            verified.add(shot)
            record = read_json(fold, "metrics.json")
            if config.get("prediction_backend") == "native" and record.get("shot_id") != shot:
                raise ValueError("Saved native metrics do not match their fold")
            native = record.get("native")
            event = native.get("first_event") if isinstance(native, dict) else None
            if config.get("prediction_backend") == "native" and _valid_first_event(event):
                events[shot] = event
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if set(events) == set(requested):
        return events
    return events


def study_summary(root, name):
    study = study_path(root, name)
    config, run, family, shots, requested = _config(study)
    rows = _score_rows(study, family)
    native = _aggregate(rows, "native", requested)
    from .comparison_metrics import aggregate
    events = _first_events(root, study, config, family, shots, requested)
    event_summary = aggregate([{"first_event": events.get(shot, {})} for shot in requested],
                              expected=len(requested))["first_event"]
    native["first_event"] = {**event_summary["nrmse_pct"], "window_counts": event_summary["window_counts"]}
    architecture = run.get("model", run)
    if not isinstance(architecture, dict):
        raise ValueError("No valid saved architecture")
    completed = native["full"]["count"] == len(requested)
    return dict(name=name, label=("Early PINN adaptation" if family == "early_pinn" else "Current PINN") + f" · {name}",
                model_family=family, complete=completed, epochs=run.get("epochs"), hidden=architecture.get("hidden"),
                depth=architecture.get("depth"), shots=requested, cohort_size=len(shots),
                summary=native, native_summary=native,
                viewer_url=f"/saved/{name}/viewer.html" if config.get("prediction_backend") == "native" and (study/"viewer.html").is_file() else None,
                modified_at=study.stat().st_mtime,
                created_at_utc=config.get("created_at_utc"),
                provenance=config.get("origin", config.get("upstream", {"commit": config.get("origin_commit")})),
                note="Saved scores; full record and complete first pulse use separate measured voltage ranges.")


def list_studies(root):
    base = Path(root).resolve() / "results"
    if not base.is_dir():
        return []
    studies = []
    for path in base.iterdir():
        if path.name.startswith("_") or path.is_symlink() or not path.is_dir() or not (path/"study_config.json").is_file():
            continue
        try:
            studies.append(study_summary(root, path.name))
        except (ValueError, OSError, KeyError, TypeError):
            continue
    studies.sort(key=lambda item: item["modified_at"], reverse=True)
    # Keep the reference accessible even after many interactive runs.
    return [s for s in studies if s["name"] == REFERENCE] + [s for s in studies if s["name"] != REFERENCE][:99]


def _curve(time, voltage):
    from radiation_pinn.display_sampling import display_curve
    time, voltage = np.asarray(time, dtype=float), np.asarray(voltage, dtype=float)
    valid = np.isfinite(time) & np.isfinite(voltage)
    time, voltage = time[valid], voltage[valid]
    if len(time) < 2:
        raise ValueError("Fewer than two finite waveform points")
    order = np.argsort(time, kind="stable")
    time, voltage = time[order], voltage[order]
    keep = np.r_[True, np.diff(time) > 0]
    return display_curve(time[keep], voltage[keep])


def _pulse_window(fold):
    try:
        record = read_json(fold, "first_pulse_metrics.json")
        for backend in ("native", "surrogate"):
            scores = record.get(backend) or {}
            window = scores.get("window") or {}
            if window.get("valid") and number(window.get("onset_s")) is not None and number(window.get("end_s")) is not None:
                return dict(start_s=window["onset_s"], end_s=window["end_s"])
    except FileNotFoundError:
        pass
    # The isolated early-PINN report stores the same post-freeze detector window
    # alongside its two backend scores rather than in the current report layout.
    try:
        window = read_json(fold, "metrics.json").get("pulse_window", {})
        if window.get("valid") and number(window.get("onset_s")) is not None and number(window.get("end_s")) is not None:
            return dict(start_s=window["onset_s"], end_s=window["end_s"])
    except FileNotFoundError:
        pass
    return None


def comparison(root, studies, shot_id):
    if not isinstance(shot_id, str) or not SHOT.fullmatch(shot_id):
        raise ValueError("Choose a valid shot")
    if not studies or len(studies) > 6 or len(set(studies)) != len(studies):
        raise ValueError("Choose one to six distinct saved studies")
    result = dict(shot_id=shot_id, conditions={}, measured=None, series=[], pulse_window=None, warnings=[])
    response_identity = None
    for name in studies:
        study = study_path(root, name)
        config, run, family, known, requested = _config(study)
        if shot_id not in requested:
            result["warnings"].append(f"{name}: {shot_id} was not an evaluated exclusion")
            continue
        try:
            fold = saved_file(study, f"folds/{shot_id}/frozen.json").parent
            # Frozen identity is checked before any post-freeze measured arrays.
            verify_fold(fold, shot_id=shot_id, family=family, cohort=[s["shot_id"] for s in known],
                        prediction_backend=config.get("prediction_backend"))
            metric_rows = [r for r in _score_rows(study, family) if r["shot_id"] == shot_id]
            if not any(r["full"] is not None for r in metric_rows):
                raise ValueError("Held-out scoring is not complete")
            meta = next((s for s in known if s["shot_id"] == shot_id), {})
            conditions = {k: meta[k] for k in CONDITIONS if k in meta}
            if result["conditions"] and conditions != result["conditions"]:
                result["warnings"].append(f"{name}: saved operating conditions or time reference differ; compare cautiously")
            else:
                result["conditions"] = conditions
            measurements = read_csv(fold, "comparison.csv")
            time = [float(r["physical_time_s"]) for r in measurements]
            voltage = [float(r["measured_voltage_V"]) for r in measurements]
            measured = _curve(time, voltage)
            # A single measured curve is used only for the same saved response identity.
            metrics = read_json(fold, "metrics.json")
            identity = metrics.get("response_file_sha256_after_freeze", metrics.get("response_sha256"))
            if result["measured"] is None:
                result["measured"] = measured
                response_identity = identity
            elif identity and response_identity and identity != response_identity:
                result["warnings"].append(f"{name}: measured response identity differs from the displayed measurement")
                continue
            if result["pulse_window"] is None:
                result["pulse_window"] = _pulse_window(fold)
            backend = "native"
            with np.load(saved_file(fold, "prediction.npz"), allow_pickle=False) as values:
                t, v = values["time_s"], values["voltage_v"]
            score = next((r for r in metric_rows if r["backend"] == backend), {})
            if score.get("full") is None:
                raise ValueError(f"No saved {backend} score for this waveform")
            label = "Early PINN" if family == "early_pinn" else "Current PINN"
            event = _first_events(root, study, config, family, known, [shot_id]).get(shot_id)
            result["series"].append(dict(study=name, label=f"{label} · {run.get('epochs', '?')} updates · {backend}",
                backend=backend, model_family=family, **_curve(t, v),
                metrics={"full": {"nrmse_pct": score["full"]}, "pulse": {"nrmse_pct": score.get("pulse")},
                         "first_event": event}))
        except (ValueError, OSError, KeyError, TypeError) as error:
            result["warnings"].append(f"{name}: result unavailable ({error})")
    return result
