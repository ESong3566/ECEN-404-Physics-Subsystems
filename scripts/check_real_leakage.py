#!/usr/bin/env python3
"""Run a bit-exact real-data held-out-response mutation audit.

The held-out response is opened by this audit only to create a deliberately
corrupted COPY, after verifying an existing full-study prediction freeze. The
training/prediction path is guarded against held-out load_response calls. The
original data directory remains read-only. No scores or response-selected model
settings are produced. Run with Python -B to keep the existing environment read-only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from radiation_pinn import pipeline
from radiation_pinn.data import load_shots

HELDOUT_ID = "shot27271"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _update_cells(digest, cells) -> None:
    # Length-independent JSON encoding keeps embedded delimiter/newline text
    # unambiguous. Values remain strings, preserving original numeric spelling.
    digest.update(json.dumps(cells, ensure_ascii=False, separators=(",", ":")).encode())
    digest.update(b"\n")


def make_mutant(source_path: Path, target_path: Path, response_col: str, time_col: str) -> dict:
    import csv

    original_other = hashlib.sha256()
    copied_other = hashlib.sha256()
    original_time = hashlib.sha256()
    copied_time = hashlib.sha256()
    row_count = changed = huge_count = nan_count = 0
    with source_path.open("r", newline="") as source, target_path.open("x", newline="") as target:
        reader = csv.reader(source)
        writer = csv.writer(target, lineterminator="\n")
        header = next(reader)
        response_index, time_index = header.index(response_col), header.index(time_col)
        writer.writerow(header)
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Malformed CSV row {row_count + 2}: expected {len(header)} cells, got {len(row)}")
            replacement = "1e12" if row_count % 2 == 0 else "NaN"
            _update_cells(original_other, row[:response_index] + row[response_index + 1:])
            _update_cells(original_time, [row[time_index]])
            changed += row[response_index] != replacement
            row[response_index] = replacement
            huge_count += replacement == "1e12"
            nan_count += replacement == "NaN"
            writer.writerow(row)
            row_count += 1
    # Re-read the COPY to verify serialization preserved every other cell,
    # especially the original timestamp text. No float roundtrip occurs here.
    with target_path.open("r", newline="") as copied:
        reader = csv.reader(copied)
        if next(reader) != header:
            raise AssertionError("CSV header changed while making the mutant")
        copied_rows = 0
        for row in reader:
            _update_cells(copied_other, row[:response_index] + row[response_index + 1:])
            _update_cells(copied_time, [row[time_index]])
            copied_rows += 1
    if not row_count or changed != row_count or row_count != copied_rows:
        raise AssertionError("The mutation must change every response value and preserve row count")
    if original_other.digest() != copied_other.digest() or original_time.digest() != copied_time.digest():
        raise AssertionError("Mutation changed a nonresponse cell or original timestamp spelling")
    return {"csv_rows": row_count, "changed_response_values": changed,
            "replacement_1e12_rows": huge_count, "replacement_NaN_rows": nan_count,
            "response_column": response_col, "time_column": time_col,
            "all_nonresponse_cells_identical": True, "timestamp_strings_identical": True,
            "nonresponse_cells_sha256": original_other.hexdigest(),
            "timestamp_strings_sha256": original_time.hexdigest(),
            "mutation": "Even-indexed response cells replaced with literal 1e12; odd-indexed cells with literal NaN; all other cell strings unchanged"}


def run_audit(run_id: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("run-id may contain only letters, digits, underscore, and hyphen")
    output = PROJECT_ROOT / "artifacts" / "leakage_audit" / run_id
    if output.exists():
        raise FileExistsError(f"Audit output already exists: {output}; choose a new --run-id")
    proof_dir = PROJECT_ROOT / "runs" / "full" / HELDOUT_ID
    proof = pipeline.verify_frozen(proof_dir)
    if proof["heldout_id"] != HELDOUT_ID:
        raise AssertionError("Existing freeze proof does not match the predetermined held-out shot")
    shots = load_shots()
    if len(shots) != 21:
        raise ValueError(f"This recorded real-data audit expects the verified 21-shot manifest, found {len(shots)}")
    matches = [shot for shot in shots if shot.shot_id == HELDOUT_ID]
    if len(matches) != 1:
        raise ValueError("Predetermined held-out shot must occur exactly once")
    heldout = matches[0]
    config = replace(pipeline.load_run_config(PROJECT_ROOT / "configs" / "full.json"),
                     epochs=2, checkpoint_every=1, samples_per_shot=32,
                     collocation_per_shot=8, calibrate_observation=True,
                     study_notes="Real-data leakage audit; two fixed epochs; no evaluation or model selection.")
    config.validate()
    output.mkdir(parents=True)
    pipeline.write_json(output / "audit_config.json", asdict(config))
    source_before = sha256(heldout.csv_path)
    mutation_path = output / f"{HELDOUT_ID}_mutated.csv"
    mutation = make_mutant(heldout.csv_path, mutation_path, heldout.response_col, heldout.time_col)
    mutant = replace(heldout, csv_path=mutation_path)
    mutated_shots = [mutant if shot.shot_id == HELDOUT_ID else shot for shot in shots]
    response_loader = pipeline.load_response
    access_log = {"original": [], "mutated": []}
    attempts = []
    begin = time.monotonic()
    for label, inputs in (("original", shots), ("mutated", mutated_shots)):
        def guarded_response(shot, _label=label):
            if shot.shot_id == HELDOUT_ID:
                attempts.append({"run": _label, "shot_id": shot.shot_id})
                raise AssertionError("Held-out response access attempted inside train_fold")
            access_log[_label].append(shot.shot_id)
            return response_loader(shot)

        with patch.object(pipeline, "load_response", side_effect=guarded_response):
            pipeline.train_fold(inputs, HELDOUT_ID, config, output / label)
    original = pipeline.load_checkpoint(output / "original" / "checkpoint.pt")
    mutated = pipeline.load_checkpoint(output / "mutated" / "checkpoint.pt")
    checks = {}
    checks["semantic_model_hash_identical"] = pipeline.semantic_model_hash(original) == pipeline.semantic_model_hash(mutated)
    checks["all_model_state_tensors_bit_exact"] = (original["model_state"].keys() == mutated["model_state"].keys()
        and all(torch.equal(value, mutated["model_state"][key]) for key, value in original["model_state"].items()))
    for key in ("preprocessing", "source_calibration", "baseline", "history", "training_file_sha256", "model_config", "heldout_conditions", "requested_time_s"):
        checks[f"{key}_identical"] = original[key] == mutated[key]
    arrays = {}
    with np.load(output / "original" / "prediction.npz") as first, np.load(output / "mutated" / "prediction.npz") as second:
        checks["prediction_array_names_identical"] = first.files == second.files
        for key in first.files:
            checks[f"prediction_{key}_bit_exact"] = np.array_equal(first[key], second[key])
            arrays[key] = {"shape": list(first[key].shape), "dtype": str(first[key].dtype),
                           "original_sha256": hashlib.sha256(first[key].tobytes()).hexdigest(),
                           "mutated_sha256": hashlib.sha256(second[key].tobytes()).hexdigest(),
                           "maximum_absolute_difference": float(np.max(np.abs(first[key] - second[key])))}
    original_pulse = output / "original" / "pulse.txt"
    mutated_pulse = output / "mutated" / "pulse.txt"
    checks["pulse_bytes_identical"] = original_pulse.read_bytes() == mutated_pulse.read_bytes()
    checks["original_protected_csv_unchanged"] = sha256(heldout.csv_path) == source_before
    checks["heldout_response_access_attempts_zero"] = not attempts
    expected_train = [shot.shot_id for shot in shots if shot.shot_id != HELDOUT_ID]
    checks["only_original_20_training_responses_loaded"] = access_log["original"] == expected_train and access_log["mutated"] == expected_train
    for label in ("original", "mutated"):
        pipeline.verify_frozen(output / label)
    report = {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
              "tolerance": {"absolute": 0, "relative": 0, "comparison": "Exact torch.equal/np.array_equal and PWL byte equality"},
              "heldout_id": HELDOUT_ID, "eligible_shots": len(shots), "training_shots": expected_train,
              "configuration": asdict(config), "mutation": mutation,
              "frozen_prediction_proof_before_mutation": {"path": str(proof_dir.relative_to(PROJECT_ROOT)), "model_sha256": proof["model_sha256"], "frozen_at_utc": proof["frozen_at_utc"]},
              "original_response_file": str(heldout.csv_path.relative_to(PROJECT_ROOT)),
              "mutated_response_file": str(mutation_path.relative_to(PROJECT_ROOT)),
              "original_response_file_sha256": source_before, "mutated_response_file_sha256": sha256(mutation_path),
              "semantic_model_sha256": {"original": pipeline.semantic_model_hash(original), "mutated": pipeline.semantic_model_hash(mutated)},
              "preprocessing_sha256": json_hash(original["preprocessing"]),
              "source_calibration_sha256": json_hash(original["source_calibration"]),
              "baseline_sha256": json_hash(original["baseline"]),
              "pulse_sha256": {"original": sha256(original_pulse), "mutated": sha256(mutated_pulse)},
              "prediction_arrays": arrays, "response_load_access_log": access_log,
              "guarded_heldout_access_attempts": attempts,
              "prediction_grid": original["prediction_grid"],
              "runtime_s": time.monotonic() - begin,
              "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              "run_command": f"venv/bin/python -B scripts/check_real_leakage.py --run-id {run_id}",
              "script_sha256": sha256(Path(__file__)),
              "source_sha256": original["reproducibility"]["source_sha256"],
              "interpretation": "Real-data causal isolation check for two deterministic bounded training runs. Checkpoint timestamps/serialization are not the criterion; learned state, all prediction arrays, and PWL bytes must be unchanged. No held-out score is computed."}
    pipeline.write_json(output / "audit.json", report)
    if not all(checks.values()):
        raise AssertionError(f"Real-data leakage audit failed: {[key for key, passed in checks.items() if not passed]}; see {output / 'audit.json'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="real", help="Fresh directory name under artifacts/leakage_audit (default: real)")
    args = parser.parse_args()
    report = run_audit(args.run_id)
    print(f"Real-data leakage audit PASSED: {len(report['checks'])} exact checks; {report['mutation']['changed_response_values']} held-out response values mutated; zero tolerance.")
    print(f"Report: artifacts/leakage_audit/{args.run_id}/audit.json")


if __name__ == "__main__":
    main()
