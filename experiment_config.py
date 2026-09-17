"""Compatibility metadata view; configs/shots.json is the canonical study manifest.

No shot-specific amplitude multipliers, clipping values, or response-based shifts
are used by the active workflow.
"""
from radiation_pinn.data import Shot as ExperimentConfig, load_shots

EXPERIMENTS = {shot.shot_id: shot for shot in load_shots()}
