"""Editable experiment selection and the existing whole-shot cohort helpers.

Edit experiments.csv for future studies; provenance.json records the original
metadata sources. Reading this database never opens a measured waveform.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = Path(__file__).with_name("experiments.csv")
DATABASE_COLUMNS = (
    "enabled", "shot_id", "diode", "csv_path", "dose_rate_rad_s", "exposure_s",
    "bias_v", "load_ohm", "time_col", "response_col", "trigger_s", "polarity",
    "trigger_verified", "exclusion_reason",
)
NUMERIC_COLUMNS = ("dose_rate_rad_s", "exposure_s", "bias_v", "load_ohm", "trigger_s", "polarity")


def _boolean(value: str, name: str, context: str) -> bool:
    value = value.strip().lower()
    if value not in ("true", "false"):
        raise ValueError(f"{context}: {name} must be true or false")
    return value == "true"


def _number(value: str, name: str, context: str) -> float:
    try:
        number = json.loads(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context}: {name} must be a finite number") from error
    if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
        raise ValueError(f"{context}: {name} must be a finite number")
    return number


def read_database(path: str | Path | None = None,
                  provenance_path: str | Path | None = None) -> dict:
    """Return a fresh legacy-format manifest from the editable CSV.

    CSV paths are repository-relative. Disabled rows are retained with
    eligible=False, so load_shots can filter them without deleting their facts.
    An alternate CSV uses a sibling provenance.json unless explicitly supplied.
    Existing studies replay their saved cohort and do not consult these edits.
    """
    path = Path(path) if path is not None else DEFAULT_DATABASE
    provenance_path = Path(provenance_path) if provenance_path is not None else path.with_name("provenance.json")
    manifest = json.loads(provenance_path.read_text(encoding="utf-8-sig"))
    provenance = manifest.pop("provenance_by_shot")
    shots, seen = [], set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(reader.fieldnames) != len(DATABASE_COLUMNS) or set(reader.fieldnames) != set(DATABASE_COLUMNS):
            raise ValueError(f"{path}: expected columns {', '.join(DATABASE_COLUMNS)}")
        for line, row in enumerate(reader, start=2):
            context = f"{path.name}:{line}"
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{context}: wrong number of CSV fields")
            row = {key: value.strip() for key, value in row.items()}
            for name in ("shot_id", "diode", "csv_path", "time_col", "response_col"):
                if not row[name]:
                    raise ValueError(f"{context}: {name} is required")
            shot_id = row["shot_id"]
            if shot_id in seen:
                raise ValueError(f"Duplicate shot ID: {shot_id}")
            seen.add(shot_id)
            csv_path = PurePosixPath(row["csv_path"].replace("\\", "/"))
            if (not csv_path.parts or csv_path.is_absolute() or ".." in csv_path.parts
                    or ":" in csv_path.parts[0]):
                raise ValueError(f"{context}: csv_path must stay relative to the repository")
            item = {key: row[key] for key in ("shot_id", "diode", "csv_path", "time_col", "response_col")}
            item["csv_path"] = str(csv_path)
            item.update({name: _number(row[name], name, context) for name in NUMERIC_COLUMNS})
            if item["dose_rate_rad_s"] < 0 or item["exposure_s"] <= 0 or item["load_ohm"] <= 0:
                raise ValueError(f"{context}: dose must be nonnegative; exposure and load positive")
            if item["polarity"] not in (-1, 1):
                raise ValueError(f"{context}: polarity must be +1 or -1")
            item["trigger_verified"] = _boolean(row["trigger_verified"], "trigger_verified", context)
            item["provenance"] = provenance.get(shot_id, {})
            if not _boolean(row["enabled"], "enabled", context):
                item["eligible"] = False
            if row["exclusion_reason"]:
                item["exclusion_reason"] = row["exclusion_reason"]
            shots.append(item)
    manifest["shots"] = shots
    return manifest


# Compatibility for callers importing the old constant. New studies call
# read_database() so an edited enabled flag is read when the study is created.
EXPERIMENT_DATABASE = read_database()


def load_ohms(value):
    """Parse a known nominal load in ohms; 1M is a convenience alias."""
    if isinstance(value, bool):
        raise ValueError("load must be positive and finite (e.g. 81.3 or 1M)")
    try:
        load = 1e6 if str(value).strip().lower() == "1m" else float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("load must be a number in ohms or 1M") from error
    if not math.isfinite(load) or load <= 0:
        raise ValueError("load must be positive and finite")
    return load


# Cohort selection happens before any response CSV is opened. The returned list
# is the same-diode population used by whole-shot leave-one-out validation.
def get_experiments(manifest=None, *, n_experiments=None, shot_ids=None, load_ohm=None):
    """Select a same-diode cohort using metadata only, before seeing responses.

    load_ohm first filters by the known nominal resistance. n_experiments then
    selects the first N eligible IDs in sorted order; shot_ids selects an
    explicit cohort within that load. --max-folds changes only the fold list.
    """
    from radiation_pinn.data import load_shots
    shots = load_shots(manifest, diode="SMAJ400A")
    if n_experiments is not None and shot_ids is not None:
        raise ValueError("Choose n_experiments or explicit experiment IDs")
    if load_ohm is not None:
        load_ohm = load_ohms(load_ohm)
        shots = [shot for shot in shots if shot.load_ohm == load_ohm]
    if shot_ids is not None:
        if len(set(shot_ids)) != len(shot_ids):
            raise ValueError("Duplicate experiment IDs")
        missing = set(shot_ids) - {shot.shot_id for shot in shots}
        if missing:
            load_note = f" for load {load_ohm:g} ohm" if load_ohm is not None else ""
            raise ValueError(f"Unknown or ineligible SMAJ400A experiments{load_note}: {sorted(missing)}")
        wanted = set(shot_ids)
        shots = [shot for shot in shots if shot.shot_id in wanted]
    if n_experiments is not None:
        if isinstance(n_experiments, bool) or not isinstance(n_experiments, int) or not 2 <= n_experiments <= len(shots):
            raise ValueError(f"n_experiments must be between 2 and {len(shots)}")
        shots = shots[:n_experiments]
    if len(shots) < 2:
        raise ValueError("Whole-shot LOOCV requires at least two eligible experiments")
    return shots


# A fold choice changes which shot is held out, not which shots belong to training.
def select_folds(shots, *, shot_id=None, max_folds=None):
    """Choose held-out folds without changing the training cohort."""
    ids = [shot.shot_id for shot in shots]
    if shot_id is not None and max_folds is not None:
        raise ValueError("Choose one --shot or --max-folds")
    if shot_id is not None:
        if shot_id not in ids:
            raise ValueError(f"Requested fold {shot_id} is not in the study cohort")
        return [shot_id]
    if max_folds is not None:
        if isinstance(max_folds, bool) or not isinstance(max_folds, int) or not 1 <= max_folds <= len(ids):
            raise ValueError(f"max_folds must be between 1 and {len(ids)}")
        return ids[:max_folds]
    return ids


# This optional listing is a metadata sanity check; it does not train or score.
if __name__ == "__main__":
    for shot in get_experiments():
        print(f"{shot.shot_id:12} {shot.diode:10} dose={shot.dose_rate_rad_s:.4g} rad(Si)/s  "
              f"width={shot.exposure_s:.4g} s  bias={shot.bias_v:g} V  load={shot.load_ohm:g} ohm")
