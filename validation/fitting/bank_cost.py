"""Inference-only cost receipts for the 200-record synthetic-bank experiment.

This adapter calls the established native profiler without changing its accounting
rules. It writes a separate study, including a copy of the scientific metrics with
the sixth metric attached. Original checkpoints, scores and targets stay read-only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import re
import traceback

import numpy as np
import scipy
import torch

from radiation_pinn import inference_cost as counter
from radiation_pinn.pipeline import sha256

ROOT = Path(__file__).resolve().parents[2]
KIND = "bank-native-inference-cost-v1"
GROUPS = {
    "bank200_synthetic": "synthetic",
    "bank200_mixed_measured": "mixed_measured",
    "bank200_mixed_synthetic": "mixed_synthetic",
}
EXPECTED = {"synthetic": 200, "mixed_measured": 21, "mixed_synthetic": 200}
PRIMARY = ("nrmse_pct", "r2", "peak_error_pct", "rms_error_pct", "phase_lag_ns", "estimated_flops")
WINDOWS = ("first_event", "complete_first_pulse", "full_record", "supported_record")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Use a simple fresh study name")
    return value


def _source_study(value, root):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Source study must be a name under results/")
    if len(path.parts) == 2 and path.parts[0] == "_checks":
        _name(path.name)
    elif len(path.parts) != 1:
        raise ValueError("Only a study name or _checks/study is supported")
    else:
        _name(str(path))
    return counter._safe(Path(root) / "results" / path, root)


def verify_model_links(study, document, *, root=ROOT):
    """Independently audit parent weights, case inputs and fixed update budgets.

    This supplements the captured experiment verifier without editing a running
    study's source snapshot. No response samples or predictions are recomputed.
    """
    from radiation_pinn import pipeline
    from radiation_pinn.data import Shot
    from validation.fitting.learnability_curve import learned_state_hash
    study, root = Path(study).resolve(), Path(root).resolve()
    inputs = _read(study / "inputs.json")
    budget = document["protocol"]["epochs"]
    models, cases = 0, 0
    for job in document["jobs"]:
        folder = study / "groups" / job["group"] / "folds" / job["fold_id"]
        record = _read(folder / "job_freeze.json")
        parent_path = folder / "model" / "checkpoint.pt"
        frozen = pipeline.verify_native_frozen(parent_path.parent, root=root)
        parent_hash = sha256(parent_path)
        parent = pipeline.load_checkpoint(parent_path)
        if record["model_checkpoint_sha256"] != parent_hash:
            raise ValueError("Parent model changed after its job freeze")
        if (parent["completed_epochs"] != budget or frozen["completed_epochs"] != budget
                or parent["run_config"] != document["protocol"]["run_config"]
                or parent["training_shots"] != job["train_ids"]
                or frozen["training_shots"] != job["train_ids"]
                or parent["heldout_conditions"]["shot_id"] != job["test_ids"][0]):
            raise ValueError("Parent budget, configuration or exclusion differs from the protocol")
        learned_hash = learned_state_hash(parent)
        for identity in job["test_ids"]:
            saved = record["predictions"][identity]
            expected = (folder / "predictions" / identity).resolve()
            location = counter._safe(root / saved["path"], root)
            if location != expected:
                raise ValueError("Case capsule is not in its declared parent fold")
            case_frozen = pipeline.verify_native_frozen(location, root=root)
            checkpoint = pipeline.load_checkpoint(location / "checkpoint.pt")
            conditions = pipeline.known_shot(Shot(**inputs["shots"][identity]))
            linkage = checkpoint.get("input_capsule", {})
            if (learned_state_hash(checkpoint) != learned_hash
                    or linkage.get("learned_state_sha256") != learned_hash
                    or linkage.get("parent_checkpoint_sha256") != parent_hash
                    or linkage.get("trained_again") is not False):
                raise ValueError("Held-out capsule is not linked to the same frozen parent weights")
            if (checkpoint["completed_epochs"] != budget or case_frozen["completed_epochs"] != budget
                    or checkpoint["heldout_conditions"] != conditions
                    or case_frozen["heldout_id"] != identity
                    or case_frozen["prediction_inputs"] != conditions
                    or checkpoint["radiation_profiles"][identity] != inputs["profiles"][identity]):
                raise ValueError("Held-out capsule budget or known input identity differs")
            cases += 1
        models += 1
    return dict(status="verified", parent_models=models, prediction_capsules=cases,
                completed_updates_per_model=budget, learned_state_and_parent_identity_verified=True)


def verify_completed_study(study, *, root=ROOT):
    """Read-only public audit usable before any cost profiling is launched."""
    from validation.fitting.bank_mixed import verify_study
    document, _ = verify_study(study, root=root)
    return verify_model_links(study, document, root=root)


def select_jobs(payload, study, *, root=ROOT, check=False, groups=None, limit=None):
    """Bind every metric row to its own frozen inference capsule."""
    root, study = Path(root).resolve(), Path(study).resolve()
    if payload.get("status") != "completed":
        raise ValueError("A completed scientific metrics report is required")
    datasets = payload.get("datasets", [])
    ids = [dataset.get("id") for dataset in datasets]
    if len(ids) != len(set(ids)) or set(ids) - set(GROUPS):
        raise ValueError("Unknown or duplicate bank experiment dataset")
    if not check and set(ids) != set(GROUPS):
        raise ValueError("All three completed bank experiment groups are required")
    selected = set(groups or GROUPS.values())
    if selected - set(GROUPS.values()) or (not check and (limit is not None or selected != set(GROUPS.values()))):
        raise ValueError("Partial cost runs must use --check")
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise ValueError("Limit must be positive")
    jobs = []
    for dataset in datasets:
        group = GROUPS[dataset["id"]]
        rows = dataset.get("rows", [])
        cases = [row.get("shot_id") for row in rows]
        if len(cases) != len(set(cases)) or any(not isinstance(case, str) for case in cases):
            raise ValueError("Duplicate or missing held-out case identity")
        if not check and len(rows) != EXPECTED[group]:
            raise ValueError(f"Incomplete held-out cohort: {group}")
        if group not in selected:
            continue
        for row in rows:
            _name(row["shot_id"])
            provenance = row.get("provenance", {})
            relative = provenance.get("checkpoint_path")
            if not isinstance(relative, str):
                raise ValueError("Metric row needs a frozen checkpoint path")
            checkpoint = counter._safe(root / relative, root)
            capsule = checkpoint.parent
            if (checkpoint.name != "checkpoint.pt" or not capsule.is_relative_to(study)
                    or capsule.name != row["shot_id"]):
                raise ValueError("Checkpoint is outside its scientific study or belongs to another case")
            frozen = capsule / "frozen.json"
            cp_hash, freeze_hash = sha256(checkpoint), sha256(frozen)
            if provenance.get("checkpoint_sha256", cp_hash) != cp_hash:
                raise ValueError("Metric checkpoint identity changed")
            if provenance.get("frozen_sha256", freeze_hash) != freeze_hash:
                raise ValueError("Metric freeze identity changed")
            jobs.append(dict(group=group, dataset_id=dataset["id"], shot_id=row["shot_id"],
                source_study=study.name, capsule=capsule.relative_to(root).as_posix(),
                checkpoint_sha256=cp_hash, freeze_sha256=freeze_hash,
                expected_updates=None if check else 25))
    jobs.sort(key=lambda job: (job["group"], job["shot_id"]))
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        raise ValueError("No completed inference capsules selected")
    return jobs


def validate_receipt(receipt, job, fingerprint):
    """Reject changed checkpoints, mismatched grids, and incomplete estimates."""
    if (receipt.get("kind") != KIND or receipt.get("job") != job
            or receipt.get("declaration_sha256") != fingerprint):
        raise ValueError("Cost receipt belongs to a different job or accounting declaration")
    rows = receipt.get("rows", [])
    if len(rows) != 2 or {row.get("benchmark") for row in rows} != {"saved_grid", "common_grid"}:
        raise ValueError("Each capsule must have saved and common request receipts")
    for row in rows:
        provenance = row.get("provenance", {})
        if (row.get("group") != job["group"] or row.get("shot_id") != job["shot_id"]
                or row.get("source_study") != job["source_study"]
                or row.get("policy_id") != counter.POLICY_ID
                or row.get("status") != "verified_covered_arithmetic_estimate"
                or row.get("bitwise_replay") is not True
                or row.get("original_source_current_and_baseline_bitwise") is not True
                or provenance.get("checkpoint_sha256") != job["checkpoint_sha256"]
                or provenance.get("freeze_sha256") != job["freeze_sha256"]
                or provenance.get("fold") != job["capsule"]):
            raise ValueError("Cost evidence is not bound to the frozen prediction")
        if job.get("expected_updates") is not None and row.get("completed_updates") != job["expected_updates"]:
            raise ValueError("Cost receipt uses a different completed training budget")
        values = [row.get(key) for key in counter.COMPONENTS]
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not np.isfinite(value) or value < 0 for value in values):
            raise ValueError("Cost components must be finite nonnegative numbers")
        if sum(values[:-1]) != values[-1]:
            raise ValueError("Covered arithmetic does not equal its declared components")
        if row["benchmark"] == "common_grid" and (
                row.get("requested_grid") != counter.array_identity(counter.COMMON_GRID)
                or row.get("requested_samples") != len(counter.COMMON_GRID)
                or row.get("horizon_s") != [-.2e-6, 1e-6]):
            raise ValueError("Common output request differs from the established cost benchmark")
    return rows


def _worker(args):
    job, root, fingerprint = args
    torch.set_num_threads(1)
    capsule = Path(root) / job["capsule"]
    if sha256(capsule / "checkpoint.pt") != job["checkpoint_sha256"] or sha256(capsule / "frozen.json") != job["freeze_sha256"]:
        raise ValueError("Frozen capsule changed before profiling")
    rows = counter.profile_pinn_fold(capsule, job["group"], job["source_study"], root=root)
    receipt = dict(kind=KIND, job=job, declaration_sha256=fingerprint, rows=rows)
    validate_receipt(receipt, job, fingerprint)
    return receipt


def attach_costs(metrics, receipts, *, cost_study, source_study, partial=False):
    """Return a copy; all accuracy values and original arrays remain untouched."""
    result = deepcopy(metrics)
    rows = [row for receipt in receipts for row in receipt["rows"]]
    records = {(row["group"], row["shot_id"], row["benchmark"]): row for row in rows}
    if len(records) != len(rows):
        raise ValueError("Duplicate cost result")
    attached = 0
    for dataset in result["datasets"]:
        group = GROUPS[dataset["id"]]
        values = []
        for row in dataset["rows"]:
            record = records.get((group, row["shot_id"], "common_grid"))
            if record is None:
                if not partial:
                    raise ValueError("Missing sixth metric for a completed held-out case")
                row["computation_cost"] = {"estimated_flops": None, "status": "not_profiled_in_development_check"}
                continue
            if record["source_study"] != source_study:
                raise ValueError("Cost belongs to a different training study")
            expected = row.get("provenance", {}).get("checkpoint_path")
            if expected != record["provenance"]["fold"] + "/checkpoint.pt":
                raise ValueError("Cost belongs to a different checkpoint capsule")
            row["computation_cost"] = deepcopy(record)
            row["computation_cost"].update(
                estimated_flops=record["covered_arithmetic_estimate"], status="scoped_estimate",
                note="Covered inference arithmetic for 4,096 requested times from -0.2 to 1 microsecond. Partial operation estimate, not runtime or training cost.",
                saved_grid=deepcopy(records[(group, row["shot_id"], "saved_grid")]))
            values.append(record["covered_arithmetic_estimate"])
            attached += 1
        dataset["computation_cost_summary"] = dict(count=len(values), expected=len(dataset["rows"]),
            mean=float(np.mean(values)) if values else None, median=float(np.median(values)) if values else None,
            min=min(values) if values else None, max=max(values) if values else None,
            unit="covered FLOP estimate per common output request")
    result.update(cost_report=cost_study, cost_policy_id=counter.POLICY_ID,
                  primary_metrics=list(PRIMARY), cost_status="partial_development_check" if partial else "completed",
                  cost_attached_cases=attached)
    return result


def _dependency_hashes(root):
    import torch.utils.flop_counter as flop_module
    import scipy.integrate._ivp.bdf as bdf
    import scipy.integrate._ivp.common as ivp_common
    import scipy.integrate._ivp.base as ivp_base
    import scipy.integrate._ivp.ivp as ivp_dispatch
    import scipy.sparse.linalg._dsolve._superlu as superlu
    return {str(Path(module.__file__).resolve()): sha256(module.__file__)
            for module in (flop_module, bdf, ivp_common, ivp_base, ivp_dispatch, superlu)}


def _verify_hashes(identities, root):
    for relative, expected in identities.items():
        path = Path(relative)
        if not path.is_absolute():
            path = Path(root) / path
        if sha256(path) != expected:
            raise ValueError(f"Source artifact changed during profiling: {relative}")


def build(name, *, study, root=ROOT, workers=2, check=False, groups=None, limit=None, resume=False):
    """Profile completed native capsules and publish a separate six-metric copy."""
    root = Path(root).resolve()
    _name(name)
    if workers not in range(1, 9):
        raise ValueError("Use one to eight profiling workers")
    source = _source_study(study, root)
    model_link_audit = verify_completed_study(source, root=root)
    metrics = _read(source / "metrics.json")
    jobs = select_jobs(metrics, source, root=root, check=check, groups=groups, limit=limit)
    output = root / "results" / ("_checks" if check else "") / name
    if output.is_symlink() or (output.exists() and not resume):
        raise FileExistsError("Use a fresh cost study, or explicitly resume the same unfinished declaration")
    source_files = counter._snapshot(source, root)
    code = {name_: sha256(root / name_) for name_ in (*counter.SOURCE_FILES,
        "validation/fitting/bank_cost.py", "validation/fitting/bank_mixed.py")}
    dependencies = _dependency_hashes(root)
    declaration = dict(kind=KIND, policy_id=counter.POLICY_ID, source_study=source.relative_to(root).as_posix(),
        source_metrics_sha256=sha256(source / "metrics.json"), source_artifacts_sha256=_fingerprint(source_files),
        common_grid=counter.array_identity(counter.COMMON_GRID), common_horizon_s=[-.2e-6, 1e-6],
        jobs=jobs, development_check=bool(check), source_sha256=code, dependency_source_sha256=dependencies,
        model_link_audit=model_link_audit,
        limits=counter.LIMITATIONS, environment=dict(python=platform.python_version(), numpy=np.__version__,
            scipy=scipy.__version__, torch=torch.__version__, precision="float64", device="CPU"))
    fingerprint = _fingerprint(declaration)
    if output.exists():
        if _read(output / "DECLARED_POLICY.json") != declaration or _read(output / "original_artifacts.json") != source_files:
            raise ValueError("Resume requires the identical study, source code, dependencies and output request")
    else:
        output.mkdir(parents=True)
        (output / "receipts").mkdir()
        _write(output / "DECLARED_POLICY.json", declaration)
        _write(output / "original_artifacts.json", source_files)
    progress_path = output / "progress.json"
    progress = _read(progress_path) if progress_path.exists() else {"receipts": {}}
    receipts, pending = [], []
    for job in jobs:
        relative = f"receipts/{job['group']}__{job['shot_id']}.json"
        path = output / relative
        digest = progress.get("receipts", {}).get(relative)
        if digest is not None:
            if sha256(path) != digest:
                raise ValueError("Saved cost receipt changed before resume")
            receipt = _read(path)
            validate_receipt(receipt, job, fingerprint)
            receipts.append(receipt)
        else:
            pending.append(job)
    completed_manifest = output / "cost_manifest.json"
    if completed_manifest.exists():
        manifest = _read(completed_manifest)
        if pending or manifest.get("status") != "completed":
            raise ValueError("Completed cost manifest has missing jobs")
        for relative, expected in manifest["artifacts"].items():
            if sha256(output / relative) != expected:
                raise ValueError("Completed cost publication changed")
        return output
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = {pool.submit(_worker, (job, str(root), fingerprint)): job for job in pending}
            try:
                for future in as_completed(tasks):
                    receipt = future.result()
                    job = tasks[future]
                    relative = f"receipts/{job['group']}__{job['shot_id']}.json"
                    _write(output / relative, receipt)
                    receipts.append(receipt)
                    progress["receipts"][relative] = sha256(output / relative)
                    progress.update(completed_waveforms=len(receipts), expected_waveforms=len(jobs))
                    _write(progress_path, progress)
                    print(f"Cost replay {len(receipts)}/{len(jobs)}: {job['group']} {job['shot_id']}; saved/common verified", flush=True)
            except BaseException:
                for task in tasks:
                    task.cancel()
                raise
        _verify_hashes({**source_files, **code, **dependencies}, root)
        receipts.sort(key=lambda item: (item["job"]["group"], item["job"]["shot_id"]))
        rows = [row for receipt in receipts for row in receipt["rows"]]
        cost = dict(kind=KIND, status="completed", policy=declaration, rows=rows, groups=counter.aggregate(rows),
            source_artifacts_unchanged=True, development_check=bool(check))
        _write(output / "inference_cost.json", cost)
        enriched = attach_costs(metrics, receipts, cost_study=name, source_study=source.name, partial=check)
        _write(output / "metrics.json", enriched)
        fields = ["group", "benchmark", "shot_id", "source_study", "requested_samples", "integration_samples", *counter.COMPONENTS, "bitwise_replay"]
        with (output / "inference_cost.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(rows)
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["dataset", "shot_id", "window", *PRIMARY])
            writer.writeheader()
            for dataset in enriched["datasets"]:
                for row in dataset["rows"]:
                    for window in WINDOWS:
                        values = row["metrics"].get(window, {})
                        writer.writerow(dict(dataset=dataset["id"], shot_id=row["shot_id"], window=window,
                            **{key: row["computation_cost"].get(key) if key == "estimated_flops" else values.get(key) for key in PRIMARY}))
        report = ["# Synthetic-bank inference cost", "", "Covered inference arithmetic for frozen native predictions. Accuracy scores are copied unchanged from the completed training study.", "",
            "| Group | Request | Cases | Mean covered MFLOP |", "|---|---|---:|---:|"]
        for group in cost["groups"]:
            report.append(f"| {group['group']} | {group['benchmark']} | {group['rows']} | {group['summary']['covered_arithmetic_estimate']['mean']/1e6:.6f} |")
        report.extend(["", *["- " + item for item in counter.LIMITATIONS], "",
            "Every saved prediction replays bit for bit. Every common-grid prediction matches its uninstrumented computation. No response loading, training or external simulator runs inside profiling.",
            "The 25-update experiments and the earlier 1,000-update studies are distinct training budgets."])
        (output / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        _verify_hashes({**source_files, **code, **dependencies}, root)
        artifacts = {path.relative_to(output).as_posix(): sha256(path) for path in output.rglob("*") if path.is_file()}
        _write(completed_manifest, dict(kind=KIND, status="completed", policy_id=counter.POLICY_ID,
            declaration_sha256=fingerprint, source_study=source.relative_to(root).as_posix(),
            sources=code, artifacts=artifacts, source_artifacts_unchanged=True,
            verified_waveforms=len(receipts), verified_requests=len(rows), development_check=bool(check)))
    except BaseException:
        failures = output / "failures"
        failures.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        _write(failures / f"{stamp}.json", dict(traceback=traceback.format_exc(), completed_waveforms=len(receipts)))
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?")
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--groups", nargs="+", choices=tuple(GROUPS.values()))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify-only", action="store_true", help="Audit the completed source study without writing or profiling")
    args = vars(parser.parse_args(argv))
    if args.pop("verify_only"):
        print(json.dumps(verify_completed_study(_source_study(args["study"], ROOT)), indent=2))
        return
    if args["name"] is None:
        parser.error("A fresh cost study name is required unless using --verify-only")
    print(build(**args))


if __name__ == "__main__":
    main()
