"""Read verified saved score tables without loading waveform plot data."""
from .live_results import (
    _config, _valid_first_event, digest, number, read_json, saved_file, study_path, verify_fold,
)


def study_scores(root, name):
    """Read completed native score tables without loading waveform CSVs/arrays.

    A completed workflow can contain a subsequently damaged fold. Keep that
    row unavailable, while verifying every other fold against its freeze and
    the whole-study prediction barrier before opening post-freeze metrics.
    """
    study = study_path(root, name)
    config, run, family, known, requested = _config(study)
    if family != "current_pinn" or config.get("prediction_backend") != "native":
        raise ValueError("Score tables require a completed native current-PINN study")
    try:
        completion = read_json(study, "summary.json")
        barrier = read_json(study, "prediction_barrier.json")
    except FileNotFoundError as error:
        raise ValueError("Held-out scores require a completed workflow and prediction barrier") from error
    completed_ids = [row.get("shot_id") for row in completion.get("folds", []) if isinstance(row, dict)]
    if (completion.get("status") != "completed" or completion.get("prediction_backend") != "native"
            or len(completed_ids) != len(requested) or set(completed_ids) != set(requested)):
        raise ValueError("Held-out scores require the complete requested fold set")
    identities = barrier.get("files")
    if (barrier.get("status") != "all_requested_predictions_frozen_before_heldout_scoring"
            or not isinstance(identities, dict)
            or identities.get("study_config.json") != digest(saved_file(study, "study_config.json"))):
        raise ValueError("The completed study has no matching prediction barrier")
    cohort = [shot["shot_id"] for shot in known]
    rows = []
    for shot in requested:
        row = {"shot_id": shot, "metrics": {}, "error": None}
        try:
            fold = saved_file(study, f"folds/{shot}/frozen.json").parent
            frozen = verify_fold(fold, shot_id=shot, family=family, cohort=cohort,
                                 prediction_backend="native")
            for filename in (*frozen["files"], "frozen.json"):
                if identities.get(f"folds/{shot}/{filename}") != digest(saved_file(fold, filename)):
                    raise ValueError("Frozen fold does not match the whole-study prediction barrier")
            record = read_json(fold, "metrics.json")
            if (record.get("shot_id") != shot or record.get("prediction_backend") != "native"
                    or record.get("evaluated_after_prediction_freeze") is not True
                    or record.get("training_shots") != frozen["training_shots"]):
                raise ValueError("Saved scores do not match the verified held-out fold")
            native = record.get("native")
            event = native.get("first_event") if isinstance(native, dict) else None
            if not _valid_first_event(event):
                raise ValueError("Saved first-response metrics are unavailable or incompatible")
            for key in ("nrmse_pct", "r2", "peak_error_pct", "rms_error_pct", "phase_lag_ns"):
                value = event.get(key)
                if value is not None and (not isinstance(value, (int, float)) or number(value) is None):
                    raise ValueError("Saved metrics must contain finite numbers or explicit nulls")
            row["metrics"] = {
                "first_event": event,
                "full": {"nrmse_pct": native.get("full_record", {}).get("nrmse_pct")},
                "pulse": {"nrmse_pct": native.get("complete_first_pulse", {}).get("nrmse_pct")}}
        except (OSError, ValueError, KeyError, TypeError) as error:
            row["error"] = str(error)
        rows.append(row)
    architecture = run.get("model", {})
    if not isinstance(architecture, dict):
        raise ValueError("No valid saved architecture")
    available = sum(row["error"] is None for row in rows)
    from .live_cost import cost_snapshot
    try:
        cost = cost_snapshot(root, name)
    except (OSError, ValueError, TypeError, KeyError) as error:
        cost = {"cost_status": "failed", "cost_error": str(error),
                "cost_completed_rows": 0, "cost_expected_rows": len(requested), "rows": {}}
    for row in rows:
        row.update(cost["rows"].get(row["shot_id"], dict(inference_mflop=None,
            cost_status=cost["cost_status"], cost_error=cost.get("cost_error"))))
        if row["error"]:
            row.update(inference_mflop=None, cost_status="failed", cost_error=row["error"])
    return dict(name=name, model_family=family, prediction_backend="native", workflow_complete=True,
                complete=available == len(requested), shots=requested, cohort_size=len(known),
                epochs=run.get("epochs"), hidden=architecture.get("hidden"), depth=architecture.get("depth"),
                available_rows=available, expected_rows=len(requested), rows=rows,
                **{key: value for key, value in cost.items() if key != "rows"})


