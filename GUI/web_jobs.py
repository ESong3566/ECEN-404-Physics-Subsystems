"""Owned local CLI jobs; no training equations or response-reading code here."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import hashlib
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"current_pinn": {"label": "PINN", "defaults": {"epochs": 1000, "hidden": 8, "depth": 8, "workers": 1}}}
TERMINAL = {"completed", "failed", "cancelled"}
MAX_LOG_BYTES = 24000
MAX_HISTORY_BYTES = 64 * 1024 * 1024


def study_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError("Use a study name of 1–80 letters, digits, dots, underscores or hyphens; start with a letter or digit.")
    return value


def confined(path, base):
    base = Path(base).resolve()
    path = Path(path)
    resolved = path.resolve()
    if not resolved.is_relative_to(base) or resolved == base:
        raise ValueError("Path must remain inside its permitted results directory.")
    return resolved


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_known_shots():
    from experiments import get_experiments
    return [{key: getattr(shot, key) for key in (
        "shot_id", "diode", "dose_rate_rad_s", "exposure_s", "bias_v", "load_ohm")}
        for shot in get_experiments()]


def validate_request(payload, shots, *, max_workers=None):
    if not isinstance(payload, dict):
        raise ValueError("The job request must be a JSON object.")
    allowed = {"model", "study", "epochs", "hidden", "depth", "workers", "shot_ids"}
    if set(payload) - allowed:
        raise ValueError("Unknown job fields: " + ", ".join(sorted(set(payload) - allowed)))
    model = payload.get("model")
    if not isinstance(model, str) or model not in MODELS:
        raise ValueError("Choose current_pinn.")
    result = {"model": model, "study": study_name(payload.get("study")), **MODELS[model]["defaults"]}
    limits = {"epochs": 100000, "hidden": 512, "depth": 32,
              "workers": max_workers or min(16, os.cpu_count() or 1)}
    for name, maximum in limits.items():
        value = payload.get(name, result[name])
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer from 1 to {maximum}.")
        result[name] = value
    cohort = [shot["shot_id"] for shot in shots]
    ids = payload.get("shot_ids", cohort)
    if not isinstance(ids, list) or not ids or any(not isinstance(s, str) for s in ids):
        raise ValueError("shot_ids must contain one known shot or the complete cohort.")
    if len(set(ids)) != len(ids) or set(ids) - set(cohort):
        raise ValueError("Evaluated shots must be unique members of the known cohort.")
    if len(ids) != 1 and set(ids) != set(cohort):
        raise ValueError("Select all folds or one excluded shot; the full training cohort is retained.")
    result["shot_ids"] = [s for s in cohort if s in set(ids)]
    return result


def command_for(config, *, root=ROOT, python=sys.executable):
    if config["model"] == "current_pinn":
        argv = [str(python), "-B", "-u", str(Path(root) / "main.py"),
                "--stage", "run", "--profile", "full", "--setup", "report-pcd",
                "--refine-current-init", "--data-dir", "data"]
    else:
        raise ValueError("Only the current PINN is available on this branch")
    for key in ("study", "epochs", "hidden", "depth", "workers"):
        argv.extend(["--" + key, str(config[key])])
    if len(config["shot_ids"]) == 1:
        argv.extend(["--shot", config["shot_ids"][0]])
    return argv


def finite_number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def normalize_history(rows):
    if isinstance(rows, dict):
        rows = rows.get("history", [])
    if not isinstance(rows, list):
        return []
    result = []
    for row in rows:
        if not isinstance(row, dict) or finite_number(row.get("epoch")) is None:
            continue
        result.append({"epoch": row["epoch"],
            "total": finite_number(row.get("total", row.get("loss"))),
            "data": finite_number(row.get("data", row.get("data_loss"))),
            "physics": finite_number(row.get("physics", row.get("pde", row.get("pde_loss"))))})
    # Keep the first/last epoch and a fixed-size display trace. No scores change.
    if len(result) > 1200:
        indices = sorted({round(i * (len(result)-1) / 1199) for i in range(1200)})
        result = [result[i] for i in indices]
    return result


@dataclass
class Job:
    id: str
    config: dict
    argv: list
    folder: Path
    created_at: str = field(default_factory=utc_now)
    started: float = field(default_factory=time.monotonic)
    ended: float | None = None
    process: subprocess.Popen | None = None
    status: str = "running"
    returncode: int | None = None
    error: str | None = None
    cancel_requested: bool = False
    history_cache: dict = field(default_factory=dict)
    monitor: threading.Thread | None = None
    canceller: threading.Thread | None = None


class JobManager:
    """One active CLI job, with fold parallelism delegated to existing training."""

    def __init__(self, root=ROOT, *, shots=None, python=None, command_builder=None,
                 cancel_grace_s=2.0, cohort_loader=None, profile_command_builder=None):
        if os.name != "posix":
            raise RuntimeError("Start this local training server in WSL/Linux using venv/bin/python.")
        self.root = Path(root).resolve()
        self.results = confined(self.root / "results", self.root)
        self.results.mkdir(exist_ok=True)
        self._cohort_loader = load_known_shots if shots is None else cohort_loader
        self.shots = load_known_shots() if shots is None else list(shots)
        if len(self.shots) < 2 or len({s["shot_id"] for s in self.shots}) != len(self.shots):
            raise ValueError("At least two distinct known shots are required.")
        self.python = str(python or sys.executable)
        self._metadata_files = [self.root / "experimental_setup" / name
                                for name in ("experiments.csv", "provenance.json")]
        self._metadata_identity = self._metadata_hashes()
        self.command_builder = command_builder or command_for
        self.profile_command_builder = profile_command_builder
        self.cancel_grace_s = cancel_grace_s
        self.lock = threading.RLock()
        self.jobs = {}
        self.profiles = {}
        self.closed = False
        self.session = confined(self.results / "_checks" / ("web_server_" + uuid.uuid4().hex), self.results)
        self.session.mkdir(parents=True, exist_ok=False)
        self.preferences = confined(self.results / "_checks" / "gui_preferences", self.results)
        self.preferences.mkdir(exist_ok=True)
        self.hidden_file = confined(self.preferences / "hidden_runs.json", self.preferences)
        self._hidden = set()
        if self.hidden_file.exists():
            names = json.loads(self.hidden_file.read_text(encoding="utf-8"))
            if not isinstance(names, list):
                raise ValueError("Invalid hidden-run preferences")
            self._hidden = {study_name(name) for name in names}

    def _metadata_hashes(self):
        return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self._metadata_files if path.is_file()}

    def create(self, payload):
        config = validate_request(payload, self.shots)
        study = confined(self.results / config["study"], self.results)
        with self.lock:
            if self.closed:
                raise RuntimeError("The training server is shutting down.")
            if (self._metadata_hashes() != self._metadata_identity or
                    (self._cohort_loader is not None and self._cohort_loader() != self.shots)):
                raise ValueError("Experiment metadata changed since this server started. Restart the local server and review the updated cohort before training.")
            if study.exists() or any(j.config["study"] == config["study"] for j in self.jobs.values()):
                raise FileExistsError("That study name already exists. Choose a fresh name.")
            if any(j.status not in TERMINAL for j in self.jobs.values()):
                raise FileExistsError("A training job is already running. Wait for it or cancel it first.")
            identity = uuid.uuid4().hex
            folder = self.session / identity
            folder.mkdir()
            argv = self.command_builder(config, root=self.root, python=self.python)
            job = Job(identity, config, argv, folder)
            self.jobs[identity] = job
            try:
                with (folder / "job.log").open("ab", buffering=0) as log:
                    job.process = subprocess.Popen(argv, cwd=self.root, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, shell=False, start_new_session=True)
                job.monitor = threading.Thread(target=self._monitor, args=(job,), name="job-" + identity, daemon=True)
                job.monitor.start()
            except OSError as error:
                job.status, job.error, job.ended = "failed", str(error), time.monotonic()
            self._persist(job)
            return self._snapshot(job)

    def _persist(self, job):
        write_json(job.folder / "job.json", {"id": job.id, "config": job.config,
            "argv": job.argv, "created_at": job.created_at, "status": job.status,
            "returncode": job.returncode, "error": job.error})

    @staticmethod
    def _signal(job, sig):
        if job.process is None or job.process.pid == os.getpgrp():
            return
        try:
            os.killpg(job.process.pid, sig)
        except ProcessLookupError:
            pass

    @staticmethod
    def _group_exists(job):
        try:
            os.killpg(job.process.pid, 0)
            return True
        except ProcessLookupError:
            return False

    def _stop_group(self, job):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            self._signal(job, sig)
            deadline = time.monotonic() + self.cancel_grace_s
            while time.monotonic() < deadline:
                if not self._group_exists(job):
                    return
                time.sleep(.05)

    def _monitor(self, job):
        code = job.process.wait()
        # A child that outlives its CLI still belongs to this owned process group.
        if self._group_exists(job):
            self._signal(job, signal.SIGTERM)
            time.sleep(.1)
            if self._group_exists(job):
                self._signal(job, signal.SIGKILL)
        with self.lock:
            job.returncode, job.ended = code, time.monotonic()
            job.status = "cancelled" if job.cancel_requested else "completed" if code == 0 else "failed"
            if job.status == "failed":
                job.error = f"Workflow exited with status {code}. Inspect the job and fold logs."
            self._persist(job)

    def cancel(self, identity):
        with self.lock:
            job = self._get(identity)
            if job.status not in TERMINAL and not job.cancel_requested:
                job.cancel_requested, job.status = True, "cancelling"
                job.canceller = threading.Thread(target=self._stop_group, args=(job,), daemon=True)
                job.canceller.start()
                self._persist(job)
            return self._snapshot(job)

    def _get(self, identity):
        if identity not in self.jobs:
            raise KeyError("Unknown job.")
        return self.jobs[identity]

    def active_studies(self):
        with self.lock:
            return {job.config["study"] for job in self.jobs.values() if job.status not in TERMINAL}

    def get(self, identity):
        with self.lock:
            return self._snapshot(self._get(identity))

    def list(self):
        with self.lock:
            return [self._snapshot(job) for job in reversed(list(self.jobs.values()))
                    if job.config["study"] not in self._hidden]

    def hidden_studies(self):
        with self.lock:
            return set(self._hidden)

    def hide(self, identity):
        """Remove a finished run from the picker without changing study files."""
        with self.lock:
            if identity.startswith("saved:"):
                name = study_name(identity.removeprefix("saved:"))
                from .live_results import _config, study_path
                config, _, family, _, _ = _config(study_path(self.root, name))
                if family != "current_pinn" or config.get("prediction_backend") != "native":
                    raise ValueError("Only current PINN demo runs can be removed here.")
            else:
                name = self._get(identity).config["study"]
            if name in self.active_studies() or self.profile_status(name).get("status") == "profiling":
                raise FileExistsError("Wait for this run and its cost calculation to finish before removing it.")
            updated = self._hidden | {name}
            write_json(self.hidden_file, sorted(updated))
            self._hidden = updated
            return {"id": identity, "study": name, "hidden": True}

    def profile_status(self, name):
        with self.lock:
            job = self.profiles.get(name)
            if job is None:
                return {}
            status = "profiling" if job.status not in TERMINAL else job.status
            return {"study": name, "status": status, "error": job.error}

    def profile(self, name):
        """Run inference accounting in an owned, isolated process."""
        study_name(name)
        from .live_cost import cost_snapshot
        from .live_scores import study_scores
        with self.lock:
            if self.closed:
                raise RuntimeError("The training server is shutting down.")
            if name in self.active_studies():
                raise FileExistsError("Wait for training and scoring to finish before calculating MFLOP.")
            if self.profile_status(name).get("status") == "profiling":
                return self.profile_status(name)
            # Verify the completed workflow before starting any profiler process.
            study_scores(self.root, name)
            cached = cost_snapshot(self.root, name)
            if cached.get("cost_status") == "completed":
                return {"study": name, "status": "completed", "cached": True}
            if any(job.status not in TERMINAL for job in self.profiles.values()):
                raise FileExistsError("Another run's MFLOP calculation is still active.")
            identity = "profile_" + uuid.uuid4().hex
            folder = self.session / identity
            folder.mkdir()
            argv = (self.profile_command_builder(name, root=self.root, python=self.python)
                    if self.profile_command_builder else
                    [self.python, "-B", "-u", "-m", "GUI.live_cost", name, "--root", str(self.root)])
            job = Job(identity, {"study": name, "model": "inference_cost"}, argv, folder)
            self.profiles[name] = job
            try:
                with (folder / "job.log").open("ab", buffering=0) as log:
                    job.process = subprocess.Popen(argv, cwd=self.root, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, shell=False, start_new_session=True)
                job.monitor = threading.Thread(target=self._monitor, args=(job,),
                                               name=identity, daemon=True)
                job.monitor.start()
            except OSError as error:
                job.status, job.error, job.ended = "failed", str(error), time.monotonic()
            self._persist(job)
            return self.profile_status(name)

    def _snapshot(self, job):
        folds = []
        study = confined(self.results / job.config["study"], self.results)
        for shot in job.config["shot_ids"]:
            folder = confined(study / "folds" / shot, self.results)
            history = []
            path = confined(folder / "training_history.json", self.results)
            try:
                info = path.stat()
                identity = (info.st_mtime_ns, info.st_size)
                previous = job.history_cache.get(shot)
                if previous and previous[0] == identity:
                    history = previous[1]
                elif info.st_size <= MAX_HISTORY_BYTES:
                    history = normalize_history(json.loads(path.read_text()))
                    job.history_cache[shot] = (identity, history)
            except (OSError, ValueError, TypeError):
                pass  # An absent or interrupted progress file is unavailable, not zero loss.
            epoch = int(history[-1]["epoch"]) if history else 0
            frozen = confined(folder / "frozen.json", self.results).is_file()
            trained = confined(folder / "checkpoint.pt", self.results).is_file()
            status = "frozen" if frozen else "trained" if trained else "training" if history else "waiting"
            if job.status == "cancelled" and status in {"training", "waiting"}:
                status = "cancelled"
            folds.append({"shot_id": shot, "epoch": epoch, "status": status, "history": history})
        completed = sum(row["status"] in {"frozen", "trained"} for row in folds)
        phase = job.status if job.status in TERMINAL or job.cancel_requested else (
            "prediction freeze / reporting" if completed == len(folds) else "training")
        with (job.folder / "job.log").open("rb") as log:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - MAX_LOG_BYTES))
            tail = log.read(MAX_LOG_BYTES).decode("utf-8", errors="replace")
        return {"id": job.id, "study": job.config["study"], "model": job.config["model"],
            "status": job.status, "phase": phase, "argv": job.argv, "created_at": job.created_at,
            "elapsed_s": round((job.ended or time.monotonic()) - job.started, 2),
            "returncode": job.returncode, "error": job.error,
            "progress": {"completed_folds": completed, "total_folds": len(folds),
                         "epochs": job.config["epochs"], "folds": folds}, "log_tail": tail}

    def close(self):
        with self.lock:
            self.closed = True
            jobs = list(self.jobs.values()) + list(self.profiles.values())
            for job in jobs:
                if job.status not in TERMINAL and not job.cancel_requested:
                    job.cancel_requested, job.status = True, "cancelling"
                    job.canceller = threading.Thread(target=self._stop_group, args=(job,), daemon=True)
                    job.canceller.start()
                    self._persist(job)
        for job in jobs:
            if job.canceller:
                job.canceller.join(3 * self.cancel_grace_s + 1)
            if job.monitor:
                job.monitor.join(3 * self.cancel_grace_s + 1)
            if job.process is not None and job.process.poll() is None:
                self._signal(job, signal.SIGKILL)
                job.process.wait(timeout=5)
