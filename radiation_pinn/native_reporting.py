"""Score frozen native-circuit predictions after a whole-study freeze barrier."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np

from GUI.comparison_metrics import aggregate, metric_bundle, GROUP_METRICS
from radiation_pinn.data import load_response
from radiation_pinn.pipeline import (PROJECT_ROOT, known_shot, load_checkpoint,
                                    safe_native_output, sha256, verify_native_frozen, write_json)


def _display(time, voltage, limit=2200):
    """Time-only display thinning; calculations have already used original samples."""
    t, v = np.asarray(time), np.asarray(voltage)
    ids = np.unique(np.linspace(0, len(t)-1, min(limit, len(t))).round().astype(int))
    # Preserve the event's independently declared fixed display region as well.
    event = np.flatnonzero((t >= -.2e-6) & (t <= 2e-6))
    if len(event) > limit:
        event = event[np.linspace(0, len(event)-1, limit).round().astype(int)]
    ids = np.unique(np.r_[ids, event])
    return {"time_s": t[ids].tolist(), "voltage_v": v[ids].tolist()}


def compare_study(study_dir, shots, *, images_dir=None, root=PROJECT_ROOT):
    """New native studies only. Historical scored studies remain immutable."""
    root = Path(root).resolve()
    study = safe_native_output(study_dir, root)
    if any(path.is_symlink() for path in study.rglob("*")):
        raise ValueError("Native study artifacts must not be symlinks")
    config = json.loads((study / "study_config.json").read_text())
    if config.get("prediction_backend") != "native":
        raise ValueError("Historical studies are read-only; create a fresh native study")
    shots = list(shots)
    lookup = {s.shot_id: s for s in shots}
    if len(lookup) != len(shots) or [s.to_dict() for s in shots] != config["known_shots"]:
        raise ValueError("Scoring cohort must equal the saved study cohort")
    requested = config["requested_fold_ids"]
    if not requested or len(set(requested)) != len(requested) or not set(requested).issubset(lookup):
        raise ValueError("Invalid requested fold identities")
    identities = {"study_config.json": sha256(study / "study_config.json")}
    frozen_folds, checkpoints = {}, {}
    # Every requested prediction is verified before opening any response values.
    for sid in requested:
        fold = study / "folds" / sid
        frozen = verify_native_frozen(fold, root=root)
        if frozen["heldout_id"] != sid or frozen["prediction_inputs"] != known_shot(lookup[sid]):
            raise ValueError("Frozen prediction conditions changed")
        cp = load_checkpoint(fold / "checkpoint.pt")
        if (frozen["model_sha256"] != cp["model_sha256"]
                or frozen["completed_epochs"] != cp["completed_epochs"]
                or frozen["circuit_model"] != cp["circuit_model"]):
            raise ValueError("Native receipt does not match the saved checkpoint")
        training = frozen["training_shots"]
        if (len(set(training)) != len(training) or set(training) != set(lookup) - {sid}
                or cp["training_shots"] != training):
            raise ValueError("Training membership must contain exactly the other whole shots")
        if cp["heldout_conditions"] != known_shot(lookup[sid]):
            raise ValueError("Checkpoint held-out conditions changed")
        conditions = {r["shot_id"]: r for r in cp["training_conditions"]}
        if len(cp["training_conditions"]) != len(training) or set(conditions) != set(training):
            raise ValueError("Checkpoint training conditions do not match fold membership")
        for admitted in training:
            if known_shot(lookup[admitted]) != conditions.get(admitted):
                raise ValueError("Training conditions changed since fitting")
        for filename in (*frozen["files"], "frozen.json"):
            identities[f"folds/{sid}/{filename}"] = sha256(fold / filename)
        frozen_folds[sid] = frozen
        checkpoints[sid] = cp
    # A training CSV in one fold is another fold's excluded response. Hash those
    # bytes only after every requested prediction has passed the freeze checks.
    for cp in checkpoints.values():
        for admitted in cp["training_shots"]:
            if sha256(lookup[admitted].csv_path) != cp["training_file_sha256"][admitted]:
                raise ValueError("Training data changed since fitting")
    barrier = study / "prediction_barrier.json"
    if barrier.exists():
        if json.loads(barrier.read_text())["files"] != identities:
            raise ValueError("Study prediction barrier changed")
    else:
        write_json(barrier, dict(kind="native_whole_study_prediction_barrier",
            status="all_requested_predictions_frozen_before_heldout_scoring", files=identities))
    images = safe_native_output(images_dir or study / "images", root)
    images.mkdir(parents=True, exist_ok=True)
    rows, table, scalar_rows = [], [], []
    for sid in requested:
        shot, fold = lookup[sid], study / "folds" / sid
        with np.load(fold / "prediction.npz", allow_pickle=False) as saved:
            pt, pv = saved["time_s"].copy(), saved["voltage_v"].copy()
        t, measured = load_response(shot)
        y = shot.polarity * measured
        metrics = metric_bundle(t, y, pt, pv, exposure_s=shot.exposure_s,
                                trigger_verified=shot.trigger_verified)
        write_json(fold / "metrics.json", dict(shot_id=sid, prediction_backend="native",
            evaluated_after_prediction_freeze=True, training_shots=frozen_folds[sid]["training_shots"],
            response_file_sha256_after_freeze=sha256(shot.csv_path), native=metrics))
        write_json(fold / "first_pulse_metrics.json", {"native": {
            "window": metrics["pulse_window"], **metrics["complete_first_pulse"]}})
        with (fold / "comparison.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["physical_time_s", "measured_voltage_V", "native_voltage_V"])
            # Scores above use all original timestamps. Never extrapolate a curve.
            values = np.interp(t, pt, pv, left=np.nan, right=np.nan)
            writer.writerows(zip(t, y, ("" if not np.isfinite(v) else v for v in values)))
        row = dict(shot_id=sid, backend="native", status="available", declared_exception=None,
            training_shots=frozen_folds[sid]["training_shots"], conditions=known_shot(shot), metrics=metrics,
            measured=_display(t, y), prediction=_display(pt, pv), computation_cost={"value": None,
            "status": "no_comparable_saved_cost_receipt", "note": "No comparable inference-cost receipt was recorded."})
        rows.append(row)
        full = metrics["full_record"]["nrmse_pct"]
        table.append(dict(shot_id=sid, requested=True, status="prediction_frozen",
            surrogate_voltage_nrmse=None if full is None else full / 100,
            surrogate_first_pulse_nrmse_pct=metrics["complete_first_pulse"]["nrmse_pct"],
            surrogate_full_prediction_support=metrics["coverage"]["full_record"]))
        for group, names in GROUP_METRICS.items():
            for metric in names:
                record = metrics[group]
                scalar_rows.append(dict(dataset="current_pinn", role="loocv", shot_id=sid,
                    backend="native", window=group, metric=metric, value=record.get(metric),
                    status=record.get("metric_status", {}).get(metric, record["status"])))
        from GUI.viewer_artifacts import save_voltage_image
        save_voltage_image(images / f"{sid}_native.png", sid, row["measured"], row["prediction"],
                           metrics["full_record"], prediction_label="Differentiable circuit")
    summary = aggregate([r["metrics"] for r in rows], expected=len(requested))
    dataset = dict(id="current_pinn", label=f"Current PINN · {config['run_config']['epochs']:,} updates",
        model_family="current_pinn", role="loocv", source_study=study.name, cohort_size=len(shots),
        rows=rows, summary={"native": summary})
    payload = dict(kind="native-pinn-study-v1", name=study.name, created_at_utc=datetime.now(timezone.utc).isoformat(),
                   datasets=[dataset], saved_nrmse_checks=len(rows), note="Frozen native differentiable-circuit predictions.")
    write_json(study / "metrics.json", payload)
    (study / "data.js").write_text("window.MODEL_METRICS_DATA=" + json.dumps(payload, allow_nan=False).replace("<", "\\u003c") + ";\n")
    for filename, records in (("loocv_summary.csv", table), ("metrics.csv", scalar_rows)):
        with (study / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    for source, destination in (("model_metrics.html", "viewer.html"), ("model_metrics.js", "viewer.js"), ("live.css", "viewer.css")):
        shutil.copyfile(root / "GUI" / source, study / destination)
    result = dict(status="completed", prediction_backend="native", folds=table,
        validation_error=summary["full_record"]["nrmse_pct"],
        coverage={"requested": len(requested), "known_cohort": len(shots),
                  "full_record": summary["full_record"]["nrmse_pct"]["count"],
                  "complete_pulse": summary["complete_first_pulse"]["nrmse_pct"]["count"]})
    write_json(study / "summary.json", result)
    report = ["# Native-circuit PINN results", "", "Whole-shot LOOCV; each fold trains on the other cohort shots.", "",
              "| Scoring window | Mean NRMSE | Available |", "|---|---:|---:|"]
    for group in ("full_record", "complete_first_pulse"):
        score = summary[group]["nrmse_pct"]
        mean = "Unavailable" if score["mean"] is None else f"{score['mean']:.4f}%"
        report.append(f"| {group} | {mean} | {score['count']}/{len(requested)} |")
    report += ["", "Metrics use original measured timestamps and voltages after every requested prediction is frozen.",
               "Plot zoom does not alter scoring. See metrics.csv/metrics.json for additional errors and unavailable reasons.", ""]
    (study / "REPORT.md").write_text("\n".join(report))
    return result
