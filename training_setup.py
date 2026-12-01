"""Edit training settings here; all values are frozen before held-out scoring.

Smoke/full share LOOCV rules but differ in budget and training-only calibration.
The PDE model and bounded physical priors live in radiation_pinn/physics.py.
"""
from copy import deepcopy
from dataclasses import replace

from radiation_pinn.pipeline import RunConfig

# Smoke uses a very small fixed budget for checking the plumbing. It is useful
# for syntax and path debugging, but its few epochs are not a quality claim.
SMOKE = {
    "seed": 1729,
    "epochs": 5,
    "learning_rate": 0.001,
    "samples_per_shot": 64,
    "collocation_per_shot": 16,
    # Relative importance of voltage fit; this never rescales the measurements.
    "data_weight": 1.0,
    "physics_weight": 0.1,
    "grad_clip": 10.0,
    "checkpoint_every": 5,
    "threads": 1,
    "target_mode": "voltage",
    # Provisional until the instrument measurement terminals are confirmed.
    "circuit_mode": "diode-node",
    "model": {
        "hidden": 8,
        "depth": 8,
    },
    "study_notes": "Fixed before any held-out scoring. Budget revised for 21 verified eligible shots. Deterministic CPU; fixed final epoch; no held-out model selection.",
}
# New studies fit measured training voltage through the differentiable circuit.
# --target proxy retains the historical V/R objective for comparison.
# Full keeps the same loss and LOOCV rules while spending more epochs and samples.
# Calibration, when enabled here, is fitted from training shots inside each fold.
FULL = {
    **SMOKE,
    "epochs": 100,
    "samples_per_shot": 128,
    "collocation_per_shot": 32,
    "checkpoint_every": 25,
    "calibrate_observation": True,
    "study_notes": "Exploratory bounded study after TRAINING-only smoke diagnostics exposed polarity and area-bound mismatch. Every polarity/DC/area calibration is re-fitted exclusively within each fold; no held-out score chooses settings.",
}
PROFILES = {"smoke": SMOKE, "full": FULL}


# A fresh RunConfig is returned for each study, so changing one command does not
# mutate the preset dictionaries used by later folds.
def build_config(profile="smoke", *, epochs=None):
    """Return an independent validated settings object for this study."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    config = RunConfig(**deepcopy(PROFILES[profile]))
    if epochs is not None:
        config = replace(config, epochs=epochs)
    return config.validate()


def apply_report_pcd(config):
    """Opt-in corrected setup; full-waveform voltage training stays unchanged.

    PCD is an additional independent measured input, not the diode response.
    Existing presets/checkpoints keep their historical behavior unless selected.
    """
    if config.target_mode != 'voltage':
        raise ValueError('The report-pcd setup requires measured-voltage training')
    return replace(config, circuit_mode='report-node', calibrate_observation=False,
        model={**config.model, 'radiation_input':'pcd'}, data_weight=100.,
        evaluation_window='first-pulse', training_target='raw',
        study_notes='PCD-conditioned nonlinear ADE with reported electrode/readout mapping; '
            'full-waveform voltage training, fixed positive K-to-A direction, training-only area; '
            'first-pulse held-out scoring; ideal bias supply and no cable.').validate()
