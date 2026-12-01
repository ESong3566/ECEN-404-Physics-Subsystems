"""Read-only measurement-folder selection, independent of response values."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from radiation_pinn.data import load_time_grid


def input_path(path, root):
    """Reject repository escapes and private/environment folders, including links."""
    root = Path(root).resolve()
    path = Path(path)
    requested = path if path.is_absolute() else root / path
    forbidden = {"references", "venv", "oldpinn", "unused", "bruteforceresults",
                 ".git", ".agents", ".codex", "_archive"}
    for candidate in (requested.absolute(), requested.resolve()):
        try:
            relative = candidate.relative_to(root)
        except ValueError as error:
            raise ValueError("--data-dir inputs must stay inside the repository") from error
        if any(part.lower() in forbidden for part in relative.parts):
            raise ValueError("--data-dir cannot use private, environment, or archived folders")
    return requested.resolve()


def select_source(shots, data_dir, root):
    """Remap CSV basenames only; validate headers and times before any outputs.

    Header reads check that a response column exists without reading its values.
    Time-only reads also catch unusable requested grids without inspecting NaNs
    or any other values in a held-out response. No source files are written.
    """
    directory = None if data_dir is None else input_path(data_dir, root)
    if directory is not None and not directory.is_dir():
        raise FileNotFoundError(f"Missing --data-dir folder: {directory}")
    selected, validation = [], {}
    for shot in shots:
        if directory is not None:
            path = input_path(directory / shot.csv_path.name, root)
            if not path.is_file():
                raise FileNotFoundError(f"{shot.shot_id}: missing CSV {path}")
            columns = pd.read_csv(path, nrows=0).columns
            missing = {shot.time_col, shot.response_col}.difference(columns)
            if missing:
                raise ValueError(f"{shot.shot_id}: missing columns {sorted(missing)}")
            shot = replace(shot, csv_path=path)
        time = load_time_grid(shot)
        validation[shot.shot_id] = {"requested_time_samples": len(time),
            "first_time_s": float(time[0]), "last_time_s": float(time[-1]),
            "response_values_read": False}
        selected.append(shot)
    return selected, directory, validation
