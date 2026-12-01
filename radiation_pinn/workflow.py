"""CLI parsing and saved-study bookkeeping for the short top-level main.py."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
import math

from experiments import get_experiments, load_ohms, select_folds
from training_setup import build_config, apply_report_pcd
from .data import Shot, load_time_grid
from .pipeline import PROJECT_ROOT, RunConfig, safe_output, sha256, write_json


# Study is the hand-off object between top-level stages: one output directory,
# one cohort, its requested folds, and the validated settings used to train them.
@dataclass
class Study:
    directory: Path
    images: Path
    shots: list
    fold_ids: list
    config: RunConfig
    metadata: dict


# CLI flags override editable defaults in main.py. Stage flags make it possible to
# debug training, native prediction freeze, or reporting independently.
def arguments(argv=None, *, defaults=None):
    defaults = defaults or {}
    parser = argparse.ArgumentParser(
        description="Train whole-shot PINN folds, freeze native-circuit predictions, compare voltage.",
        allow_abbrev=False)
    parser.add_argument("--study", default=defaults.get("study", "debug"),
                        help="Study name under results/")
    parser.add_argument("--stage", choices=("run", "train", "export", "compare", "check"),
                        default="run", help="run: complete sequence; other choices restart/inspect a stage")
    parser.add_argument("--profile", choices=("smoke", "full"),
                        help="Preset in training_setup.py (default: smoke for a new study)")
    parser.add_argument("--epochs", type=int, help="Fixed epoch count, chosen before held-out scoring")
    parser.add_argument("--hidden", type=int, help="Neurons per hidden layer for a NEW training study")
    parser.add_argument("--depth", type=int, help="Hidden layers for a NEW training study")
    parser.add_argument("--target", choices=("voltage",),
                        help="Current demo uses voltage training; the early PINN has its own workflow")
    parser.add_argument("--data-weight", type=float,
                        help="Positive multiplier on training data loss; saved studies retain their setting")
    parser.add_argument("--circuit-mode", choices=("diode-node", "load-node", "report-node"),
                        help="Measurement topology; existing diode-node mapping remains provisional")
    parser.add_argument("--setup", choices=("report-pcd",),
                        help="Opt in to the reported circuit + independent PCD input; full-waveform training")
    parser.add_argument("--refine-current-init", action="store_true", default=None,
                        help="refine initialization using admitted training voltages only")
    parser.add_argument("--learn-prompt-ratio", action="store_true", default=None,
                        help="learn a bounded prompt/delayed current ratio; new study only")
    parser.add_argument("--workers", type=int, default=1,
                        help="Independent fold processes; each retains its saved thread setting")
    parser.add_argument("--load", type=load_ohms,
                        help="Select known load before choosing a cohort, e.g. 81.3 or 1M ohms")
    parser.add_argument("--data-dir", type=Path,
                        help="Repository-local CSV folder, e.g. data; saved studies retain their paths")
    parser.add_argument("--n-experiments", type=int, help="First N eligible IDs in the selected load cohort")
    parser.add_argument("--experiment-ids", nargs="+", help="Explicit cohort instead of first N")
    parser.add_argument("--max-folds", type=int, help="Run first N folds without reducing the training cohort")
    parser.add_argument("--shot", help="One held-out fold from the selected cohort")
    parser.add_argument("--resume", action="store_true", help="Continue identical saved training")
    args = parser.parse_args(argv)
    for name in ("hidden", "depth"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name} must be a positive integer")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.data_weight is not None and (not math.isfinite(args.data_weight) or args.data_weight <= 0):
        parser.error("--data-weight must be positive and finite")
    if args.resume and args.stage not in ("run", "train"):
        parser.error("--resume is only used with --stage run or train")
    args.postprocess = args.stage in ("export", "compare")
    args.defaults = defaults
    return args


def _relative_input(path, root):
    if path is None:
        return None
    path = Path(path)
    return (path if path.is_absolute() else Path(root) / path).resolve()


# Source hashes make a saved study traceable. They intentionally include comments,
# so resume rejects source edits; choose a new study name after changing code.
def _source_hashes(root):
    from project_paths import source_files
    return {str(path.relative_to(root)): sha256(path) for path in source_files(root)}


def _recorded_shots(metadata):
    return [Shot(**row) for row in metadata["known_shots"]]


def _input_path(path, root):
    """Keep alternate measurement inputs inside the repository, including links."""
    path = Path(path)
    requested = path if path.is_absolute() else root / path
    forbidden = {"references", "venv", "oldpinn", "unused", "bruteforceresults",
                 ".git", ".agents", ".codex"}
    for candidate in (requested.absolute(), requested.resolve()):
        try:
            relative = candidate.relative_to(root)
        except ValueError as error:
            raise ValueError("--data-dir inputs must stay inside the repository") from error
        if any(part.lower() in forbidden for part in relative.parts):
            raise ValueError("--data-dir cannot use private, environment, or archived source folders")
    return requested.resolve()


def _data_directory(path, root):
    directory = _input_path(path, root)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing --data-dir folder: {directory}")
    return directory


def _remap_shots(shots, directory, root):
    """Change CSV locations only; known conditions, trigger and polarity stay fixed."""
    import pandas as pd
    result = []
    for shot in shots:
        csv_path = _input_path(directory / shot.csv_path.name, root)
        if not csv_path.is_file():
            raise FileNotFoundError(f"{shot.shot_id}: missing CSV {csv_path}")
        columns = pd.read_csv(csv_path, nrows=0).columns
        missing = {shot.time_col, shot.response_col}.difference(columns)
        if missing:
            raise ValueError(f"{shot.shot_id}: missing columns {sorted(missing)}")
        result.append(replace(shot, csv_path=csv_path))
    return result


# This is the single place where a cohort and fold list are selected or reopened.
# Reopening a post-processing study uses its frozen metadata instead of re-reading
# command-line choices that might describe a different experiment.
def prepare_study(args, *, root=PROJECT_ROOT, manifest=None):
    """Select or reopen a study; never choose inputs using measured responses."""
    root = Path(root).resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.study):
        raise ValueError("--study must be a directory name (letters, digits, _, - and .)")
    directory = safe_output(root / "results" / args.study, root)
    images = safe_output(directory / "images", root)
    saved_path = directory / "study_config.json"
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else None
    if args.postprocess and saved is None:
        raise FileNotFoundError(f"No saved study at {saved_path}; train first")
    if saved is not None and saved.get("format_version") != 1:
        raise ValueError("Unsupported saved study format")
    if saved and args.postprocess:
        # Scoring uses the exact metadata frozen at study creation.
        if saved.get("prediction_backend") != "native":
            raise ValueError("Historical studies are read-only in this demo; open their saved viewer or use a fresh study")
        if any(value is not None for value in (
                args.epochs, args.profile, args.n_experiments, args.experiment_ids,
                getattr(args, "hidden", None), getattr(args, "depth", None),
                getattr(args, "data_weight", None),
                getattr(args, "target", None), getattr(args, "circuit_mode", None),
                getattr(args, "load", None), getattr(args, "data_dir", None),
                getattr(args, "setup", None),
                getattr(args, "refine_current_init", None),
                getattr(args, "learn_prompt_ratio", None))):
            raise ValueError("Postprocessing uses saved training settings; omit profile/epoch/cohort overrides")
        shots = _recorded_shots(saved)
        if manifest:
            current = get_experiments(_relative_input(manifest, root),
                                      shot_ids=saved["cohort_shot_ids"])
            if saved.get("data_dir") is not None:
                current = _remap_shots(current, _data_directory(saved["data_dir"], root), root)
            if [shot.to_dict() for shot in current] != [shot.to_dict() for shot in shots]:
                raise ValueError("Manifest conditions or file paths differ from the saved study")
        config = RunConfig(**saved["run_config"]).validate()
        available = [sid for sid in saved["requested_fold_ids"]
                     if (directory / "folds" / sid / "checkpoint.pt").exists()]
        if args.shot is not None or args.max_folds is not None:
            ids = select_folds([s for s in shots if s.shot_id in available],
                               shot_id=args.shot, max_folds=args.max_folds)
        else:
            ids = available
        if not ids:
            raise ValueError("No trained folds exist in this study")
        return Study(directory, images, shots, ids, config, saved)

    profile = args.profile or (saved["profile"] if saved else args.defaults.get("profile", "smoke"))
    manifest = _relative_input(manifest, root) if manifest else (
        Path(saved["manifest"]) if saved and saved["manifest"] else None)
    if saved and args.epochs is None and (args.profile is None or args.profile == saved["profile"]):
        config = RunConfig(**saved["run_config"]).validate()
    else:
        config = build_config(profile, epochs=args.epochs)
    if getattr(args, "setup", None) == "report-pcd":
        if getattr(args, 'target', None) == 'proxy':
            raise ValueError('--setup report-pcd cannot use a V/R proxy target')
        config = apply_report_pcd(config)
    model = dict(config.model or {})
    for name in ("hidden", "depth"):
        if getattr(args, name, None) is not None:
            model[name] = getattr(args, name)
    if getattr(args, "learn_prompt_ratio", None) is not None:
        model["learn_prompt_ratio"] = args.learn_prompt_ratio
    overrides={"model": model}
    if getattr(args, "refine_current_init", None) is not None:
        overrides["refine_current_initialization"] = args.refine_current_init
    if getattr(args, "target", None) is not None:
        overrides["target_mode"]=args.target
    if getattr(args, "data_weight", None) is not None:
        overrides["data_weight"]=args.data_weight
    if getattr(args, "circuit_mode", None) is not None:
        overrides["circuit_mode"]=args.circuit_mode
        if args.circuit_mode == "report-node":
            overrides["calibrate_observation"]=False
    config = replace(config, **overrides).validate()
    if config.target_mode != "voltage":
        raise ValueError("Current native demo requires voltage training; use the early PINN workflow for its historical proxy model")
    n = args.n_experiments if args.n_experiments is not None else (
        None if saved else args.defaults.get("n_experiments"))
    chosen_ids = args.experiment_ids
    if chosen_ids is not None and args.n_experiments is None:
        n = None
    if saved and n is None and chosen_ids is None:
        chosen_ids = saved["cohort_shot_ids"]
    selected_load = getattr(args, "load", None)
    if selected_load is None and saved:
        selected_load = saved.get("load_selection_ohm")
    if saved and selected_load != saved.get("load_selection_ohm"):
        raise ValueError("Cannot resume: load_selection_ohm changed; choose a new study")
    requested_data_dir = getattr(args, "data_dir", None)
    data_dir = (_data_directory(requested_data_dir, root) if requested_data_dir is not None
                else _data_directory(saved["data_dir"], root)
                if saved and saved.get("data_dir") is not None else None)
    if saved and (str(data_dir) if data_dir is not None else None) != saved.get("data_dir"):
        raise ValueError("Cannot resume: data_dir changed; choose a new study")
    shots = get_experiments(manifest, n_experiments=n, shot_ids=chosen_ids,
                            load_ohm=selected_load)
    if data_dir is not None:
        shots = _remap_shots(shots, data_dir, root)
    max_folds = args.max_folds if args.max_folds is not None else args.defaults.get("max_folds")
    if args.shot is not None and args.max_folds is None:
        max_folds = None
    ids = select_folds(shots, shot_id=args.shot, max_folds=max_folds)
    metadata = {
        "format_version": 1,
        "model_family": "current_pinn",
        "prediction_backend": "native",
        "protocol": "whole-shot within-diode LOOCV",
        "profile": profile,
        "manifest": str(manifest) if manifest else None,
        "database": str(root / "experiments.py") if manifest is None else str(manifest),
        "load_selection_ohm": selected_load,
        "data_dir": str(data_dir) if data_dir is not None else None,
        "cohort_shot_ids": [s.shot_id for s in shots],
        "requested_fold_ids": ids,
        "known_shots": [s.to_dict() for s in shots],
        "run_config": asdict(config),
        "source_sha256": _source_hashes(root),
        "training_rule": "Fresh model on every other cohort shot; fixed last epoch; no held-out selection",
    }
    if saved:
        if not args.resume and args.stage != "check":
            raise FileExistsError(f"{directory} exists; use --resume or a new --study")
        if saved.get("prediction_backend") != "native" and args.stage != "check":
            raise ValueError("Historical studies are read-only; choose a fresh native study")
        if (args.stage != "check" and (directory / "prediction_barrier.json").exists()
                and set(ids) - set(saved["requested_fold_ids"])):
            raise ValueError("Cannot extend an already-scored study; choose a fresh study name")
        for key in ("cohort_shot_ids", "known_shots", "run_config", "source_sha256"):
            previous=asdict(RunConfig(**saved[key]).validate()) if key == "run_config" else saved[key]
            if previous != metadata[key]:
                raise ValueError(f"Cannot resume: {key} changed; choose a new study")
        metadata["requested_fold_ids"] = [
            s.shot_id for s in shots
            if s.shot_id in set(saved["requested_fold_ids"]) | set(ids)]
    elif directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Directory has no study_config.json but contains files: {directory}")
    if args.stage != "check":
        directory.mkdir(parents=True, exist_ok=True)
        write_json(saved_path, metadata)
    return Study(directory, images, shots, ids, config, metadata)


# --stage check reports versions, diode assumptions and time-grid sizes
# without training or writing outputs. It is the quickest environment sanity check.
def check_study(study):
    """Read time columns, never held-out diode-response values."""
    import sys
    import torch
    from diodes import DIODE_DB
    from .physics import ModelConfig
    info = {
        "project_root": str(PROJECT_ROOT),
        "study_directory": str(study.directory),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "device": "cpu", "dtype": "float64",
        "diode": "SMAJ400A",
        "diode_parameters": asdict(DIODE_DB["SMAJ400A"]),
        "physical_model": ModelConfig.from_dict(study.config.model).to_dict(),
        "load_selection_ohm": study.metadata.get("load_selection_ohm"),
        "data_dir": study.metadata.get("data_dir"),
        "cohort_shot_ids": [s.shot_id for s in study.shots],
        "requested_fold_ids": study.fold_ids,
        "training_experiments_per_fold": len(study.shots) - 1,
        "time_grid_samples": {s.shot_id: len(load_time_grid(s)) for s in study.shots},
        "run_config": asdict(study.config),
        "prediction_backend": "native differentiable circuit",
    }
    return info
