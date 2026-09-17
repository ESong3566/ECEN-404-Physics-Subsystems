"""Fixed-grid post-training physics diagnostics; never a model-selection step.

This module consumes a checkpoint dictionary only. It does not open data files,
inspect held-out responses, optimize parameters, or choose a checkpoint. The
fixed grids differ from random training collocation points. Thresholds below are
transparent warning heuristics, not proofs of convergence or acceptance tests.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

SPATIAL_POINTS = 9
PULSE_TIME_POINTS = 24
TAIL_TIME_POINTS = 24
TAIL_LIFETIMES = 8.0
RELATIVE_RESIDUAL_WARNING = 0.1


def _number(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _statistics(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float).reshape(-1)
    finite = np.isfinite(values)
    result = {"samples": int(values.size), "finite_samples": int(finite.sum()),
              "all_finite": bool(finite.all()), "rms": None, "max_abs": None}
    if values.size and finite.all():
        magnitude = float(np.max(np.abs(values)))
        # A scaled norm avoids overflow in the square for very poor models.
        result["rms"] = magnitude * float(np.sqrt(np.mean((values / magnitude)**2))) if magnitude else 0.0
        result["max_abs"] = magnitude
    return result


def _history_summary(checkpoint: dict[str, Any]) -> dict[str, Any]:
    history = checkpoint.get("history", [])
    clip = _number(checkpoint.get("run_config", {}).get("grad_clip"))
    keys = ("loss", "data_loss", "pde_loss", "gradient_norm_before_clip")
    initial = {key: _number(history[0].get(key)) for key in keys} if history else None
    final = {key: _number(history[-1].get(key)) for key in keys} if history else None
    gradients = [_number(row.get("gradient_norm_before_clip")) for row in history]
    valid_gradients = [value for value in gradients if value is not None]
    clipped = sum(value > clip for value in valid_gradients) if clip is not None else None
    recent = [_number(row.get("data_loss")) for row in history[-10:]]
    recent_change = None
    if len(recent) >= 2 and all(value is not None for value in recent):
        recent_change = (recent[-1] - recent[0]) / max(abs(recent[0]), 1e-15)
    return {"recorded_epochs": len(history), "completed_epochs": checkpoint.get("completed_epochs"),
            "initial": initial, "final": final,
            "recent_data_loss_relative_change": recent_change,
            "recent_window_epochs": len(recent), "grad_clip_threshold": clip,
            "finite_gradient_epochs": len(valid_gradients), "clipped_epochs": clipped,
            "clipping_fraction": clipped / len(valid_gradients) if valid_gradients and clipped is not None else None,
            "nonfinite_or_missing_history_values": sum(_number(row.get(key)) is None for row in history for key in keys),
            "loss_definition": "data_loss is the recorded mean per-shot RMS-scaled current-proxy MSE; pde_loss is the recorded dose-normalized collocation MSE",
            "recent_change_definition": "(last minus first data_loss) / max(abs(first data_loss),1e-15) within the final min(10,recorded_epochs) epochs"}


def diagnose_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-safe audit using training conditions and frozen model only.

    Does not alter model weights, checkpoint contents, optimizer state, or torch
    RNG state. The model is reconstructed locally and discarded after use.
    """
    # Local import avoids a module-level cycle if the pipeline later calls us.
    from .pipeline import model_from_checkpoint, tensor_inputs

    conditions = checkpoint.get("training_conditions", [])
    if not conditions:
        raise ValueError("Physics diagnostics require saved training_conditions")
    shot_ids = [item["shot_id"] for item in conditions]
    if len(set(shot_ids)) != len(shot_ids):
        raise ValueError("Physics diagnostics require unique training shot IDs")
    if checkpoint.get("training_shots") is not None and shot_ids != checkpoint["training_shots"]:
        raise ValueError("Saved training_conditions do not match training_shots")
    reports = []
    pooled: dict[str, list[np.ndarray]] = {"all": [], "pulse": [], "tail": []}
    # Reconstruction initializes an MLP before loading weights. Preserve RNG so
    # even running this audit between independent folds cannot change training.
    with torch.random.fork_rng(devices=[]):
        model = model_from_checkpoint(checkpoint)
        config = model.config
        for item in conditions:
            exposure = float(item["exposure_s"])
            dose_ratio = float(item["dose_rate_rad_s"]) / config.dose_reference_rad_s
            if not math.isfinite(exposure) or exposure <= 0 or not math.isfinite(dose_ratio) or dose_ratio <= 0:
                raise ValueError(f"{item['shot_id']}: fixed-grid diagnostics require positive finite exposure and dose")
            pulse = (np.arange(PULSE_TIME_POINTS) + 0.5) / PULSE_TIME_POINTS * exposure
            tail = exposure + (np.arange(TAIL_TIME_POINTS) + 0.5) / TAIL_TIME_POINTS * TAIL_LIFETIMES * config.tail_time_s
            time = np.concatenate((pulse, tail))
            space = (np.arange(SPATIAL_POINTS) + 0.5) / SPATIAL_POINTS
            grid_t = np.repeat(time, SPATIAL_POINTS)
            grid_x = np.tile(space, len(time))
            t, features, dose, width = tensor_inputs(grid_t, item, checkpoint["preprocessing"])
            xi = torch.as_tensor(grid_x, dtype=t.dtype).reshape(-1, 1)
            with torch.enable_grad():
                terms = model.residual_terms(xi, t, features, dose, width)
            relative_scale = config.time_scale_s / config.carrier_scale_cm3 / dose_ratio
            relative = terms["physical"].detach().cpu().numpy().reshape(-1) * relative_scale
            split = SPATIAL_POINTS * PULSE_TIME_POINTS
            subsets = {"all": relative, "pulse": relative[:split], "tail": relative[split:]}
            for name, values in subsets.items():
                pooled[name].append(values)
            reports.append({"shot_id": item["shot_id"], "dose_rate_rad_s": float(item["dose_rate_rad_s"]),
                            "exposure_s": exposure,
                            "residual": {name: _statistics(values) for name, values in subsets.items()},
                            "relative_term_rms": {name: _statistics(value.detach().cpu().numpy() * relative_scale)["rms"]
                                                  for name, value in terms.items()
                                                  if name in ("temporal", "diffusion", "drift", "recombination", "generation")}})
        area = _number(model.area_cm2.detach().cpu())
        low, high = config.area_min_cm2, config.area_max_cm2
        position = math.log(area / low) / math.log(high / low) if area is not None and area > 0 else None
        inside = bool(area is not None and low * (1 - 1e-12) <= area <= high * (1 + 1e-12))
    aggregate = {name: _statistics(np.concatenate(values)) for name, values in pooled.items()}
    history = _history_summary(checkpoint)
    warnings = []
    if not aggregate["all"]["all_finite"]:
        warnings.append("Nonfinite fixed-grid PDE residual: this checkpoint has a numerical failure.")
    elif aggregate["all"]["rms"] > RELATIVE_RESIDUAL_WARNING:
        warnings.append("Fixed-grid dose-normalized residual RMS exceeds 0.1; the recorded training run does not establish an accurate PDE solution.")
    if not inside:
        warnings.append("Effective collection area is nonfinite or outside configured bounds.")
    elif position is not None and (position < 0.02 or position > 0.98):
        warnings.append("Effective collection area is within 2% of a log-space bound; amplitude may be constrained by the prior.")
    if not history["recorded_epochs"]:
        warnings.append("No training history is available; optimization progress cannot be assessed.")
    if history["nonfinite_or_missing_history_values"]:
        warnings.append("Training history contains missing or nonfinite losses/gradient norms.")
    if history["clipping_fraction"] is not None and history["clipping_fraction"] > 0.5:
        warnings.append("More than half of recorded optimizer steps clipped gradients; optimizer dynamics may be constrained.")
    if history["final"] and history["final"]["data_loss"] is not None and history["final"]["data_loss"] >= 1:
        warnings.append("Final mean training current-proxy MSE is at least one in per-shot RMS units; the training fit remains poor.")
    return {"diagnostic_version": 1, "protocol": "post-training fixed-grid audit; no checkpoint selection or optimization",
            "uses_heldout_response": False, "training_shots": shot_ids,
            "grid": {"spatial_points": SPATIAL_POINTS, "pulse_time_points": PULSE_TIME_POINTS,
                     "tail_time_points": TAIL_TIME_POINTS, "tail_lifetimes": TAIL_LIFETIMES,
                     "coordinate_rule": "uniform cell midpoints strictly inside xi=(0,1), t=(0,exposure), and t=(exposure,exposure+8*tail_time)",
                     "weighting": "equal points per shot; equal pulse and tail point counts, not a physical-time integral"},
            "residual_normalization": "physical cm^-3 s^-1 residual * time_scale/carrier_scale / (dose_rate/dose_reference), equivalent to residual/plateau_generation_rate",
            "aggregate_residual": aggregate, "per_training_shot": reports,
            "area": {"value_cm2": area, "minimum_cm2": low, "maximum_cm2": high,
                     "inside_bounds": inside, "log_bound_fraction": position,
                     "interpretation": "effective collecting area; not an independently measured die area"},
            "training_history": history, "warnings": warnings,
            "convergence_claim": "Convergence is not certified. Residuals, fit losses, and clipping are diagnostic evidence only; no warning-free pass implies experimental or circuit validation.",
            "warning_thresholds": {"relative_residual_rms": RELATIVE_RESIDUAL_WARNING,
                                  "area_log_bound_margin": 0.02, "clipping_fraction": 0.5,
                                  "final_training_data_loss": 1.0}}
