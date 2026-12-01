"""Whole-shot metadata and response-isolated CSV loading.

All times and conditions use SI units except radiation dose rate (rad(Si)/s).
CSV voltage is raw instrument voltage; callers apply a documented circuit
observation model. This module never learns alignment from diode responses.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = None  # The canonical Python database is experiments.EXPERIMENT_DATABASE.


# Shot stores known conditions and the location of one complete experimental
# record. frozen=True makes it harder for later code to change fold metadata
# after the study has been created.
@dataclass(frozen=True)
class Shot:
    shot_id: str
    diode: str
    csv_path: Path
    time_col: str
    response_col: str
    dose_rate_rad_s: float
    exposure_s: float
    bias_v: float
    load_ohm: float
    trigger_s: float = 0.0
    polarity: float = 1.0
    trigger_verified: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)
    eligible: bool = True
    exclusion_reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "csv_path", Path(self.csv_path))
        if not self.shot_id or not self.diode:
            raise ValueError("Shot ID and diode are required")
        values = [self.dose_rate_rad_s, self.exposure_s, self.bias_v,
                  self.load_ohm, self.trigger_s, self.polarity]
        if not np.isfinite(values).all():
            raise ValueError(f"{self.shot_id}: conditions must be finite")
        if self.dose_rate_rad_s < 0 or self.exposure_s <= 0 or self.load_ohm <= 0:
            raise ValueError(f"{self.shot_id}: dose must be nonnegative; exposure and load positive")
        if self.polarity not in (-1.0, 1.0):
            raise ValueError(f"{self.shot_id}: fixed instrumentation polarity must be +1 or -1")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["csv_path"] = str(self.csv_path)
        return result


# Loading a manifest first checks IDs and CSV headers. Header-only reads confirm
# the requested columns without looking at any waveform response values.
def load_shots(config_path: str | Path | None = None, diode: str | None = "SMAJ400A",
               eligible_only: bool = True) -> list[Shot]:
    """Discover shots from a manifest; relative paths resolve against its root.

    A manifest contains ``project_root`` (relative to the manifest's directory)
    and ``shots``. Configuring another diode must be a separately labelled study.
    Only headers are read here, never response values.
    """
    if config_path is None:
        from experimental_setup.experiments import read_database
        manifest = read_database()
        base = PROJECT_ROOT
    else:
        path = Path(config_path).resolve()
        manifest = json.loads(path.read_text())
        base = (path.parent / manifest.get("project_root", ".")).resolve()
    result: list[Shot] = []
    seen: set[str] = set()
    for row in manifest["shots"]:
        item = dict(row)
        item["csv_path"] = (base / item["csv_path"]).resolve()
        shot = Shot(**item)
        if shot.shot_id in seen:
            raise ValueError(f"Duplicate shot ID: {shot.shot_id}")
        seen.add(shot.shot_id)
        if diode is not None and shot.diode != diode:
            continue
        if eligible_only and not shot.eligible:
            continue
        if not shot.csv_path.is_file():
            raise FileNotFoundError(f"{shot.shot_id}: missing CSV {shot.csv_path}")
        columns = pd.read_csv(shot.csv_path, nrows=0).columns
        missing = {shot.time_col, shot.response_col}.difference(columns)
        if missing:
            raise ValueError(f"{shot.shot_id}: missing columns {sorted(missing)}")
        result.append(shot)
    return sorted(result, key=lambda shot: shot.shot_id)


# The same finite mask, sort order, and duplicate-time average is applied to every
# aligned column, so a timestamp never becomes separated from its voltage.
def clean_aligned(time_s: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Apply one finite mask, stable time sort and duplicate-time means.

    Every aligned signal receives exactly the same finite mask and ordering.
    Means are computed jointly for duplicates after filtering, never independently
    deduplicated. Negative timestamps are retained. At least two times are required.
    """
    values = [np.asarray(time_s, dtype=np.float64)]
    values.extend(np.asarray(value, dtype=np.float64) for value in arrays)
    if any(value.ndim != 1 for value in values):
        raise ValueError("Aligned arrays must be one dimensional")
    if any(len(value) != len(values[0]) for value in values):
        raise ValueError("Aligned arrays must have equal lengths")
    keep = np.logical_and.reduce([np.isfinite(value) for value in values])
    values = [value[keep] for value in values]
    if len(values[0]) < 2:
        raise ValueError("Need at least two finite aligned time samples")
    order = np.argsort(values[0], kind="stable")
    values = [value[order] for value in values]
    unique, first, counts = np.unique(values[0], return_index=True, return_counts=True)
    if len(unique) < 2:
        raise ValueError("Need at least two distinct finite timestamps")
    result = [unique]
    result.extend(np.add.reduceat(value, first) / counts for value in values[1:])
    return tuple(result)


def _read_numeric(shot: Shot, columns: list[str]) -> list[np.ndarray]:
    try:
        frame = pd.read_csv(shot.csv_path, usecols=columns)
    except (ValueError, FileNotFoundError) as error:
        raise ValueError(f"{shot.shot_id}: cannot load requested columns {columns}: {error}") from error
    return [pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
            for column in columns]


# The time-only path is allowed for a held-out shot because it uses requested
# input coordinates, not the held-out diode response. Negative pre-trigger times
# remain valid after the fixed trigger subtraction.
def load_time_grid(shot: Shot) -> np.ndarray:
    """Read ONLY requested time values, independent of response NaNs or changes."""
    (time,) = _read_numeric(shot, [shot.time_col])
    return _clean_for_shot(shot, [shot.time_col], time - shot.trigger_s)[0]


# Training responses can be loaded while fitting. The caller must delay reading
# a held-out response until that fold's prediction has been frozen.
def load_response(shot: Shot) -> tuple[np.ndarray, np.ndarray]:
    """Load raw voltage for training, or evaluation AFTER prediction is frozen.

    This function has no access-control magic. The LOOCV orchestrator must enforce
    the training/evaluation boundary. Raw voltage is neither polarity corrected,
    shifted, smoothed, clipped nor baseline-subtracted here.
    """
    time, voltage = _read_numeric(shot, [shot.time_col, shot.response_col])
    time, voltage = _clean_for_shot(shot, [shot.time_col, shot.response_col], time - shot.trigger_s, voltage)
    return time, voltage


def _clean_for_shot(shot: Shot, columns: list[str], *values: np.ndarray) -> tuple[np.ndarray, ...]:
    try:
        return clean_aligned(*values)
    except ValueError as error:
        lengths = [len(value) for value in values]
        finite_counts = [int(np.isfinite(value).sum()) for value in values]
        joint_count = int(np.logical_and.reduce([np.isfinite(value) for value in values]).sum())
        distinct_time_count = len(np.unique(values[0][np.isfinite(values[0])]))
        raise ValueError(
            f"{shot.shot_id}: file={shot.csv_path}, columns={columns}, input_lengths={lengths}, "
            f"finite_counts={finite_counts}, joint_finite_count={joint_count}, "
            f"distinct_finite_times={distinct_time_count}: {error}"
        ) from error
