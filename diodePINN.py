"""Public nonlinear ADE model. Legacy global single-shot model was removed.

Recover the original implementation from the initial Git checkpoint if needed.
Inference uses the self-contained fold checkpoint through radiation_pinn.pipeline.
"""
from radiation_pinn.physics import ModelConfig, RadiationPINN
from radiation_pinn.pipeline import load_checkpoint, predict_checkpoint

__all__ = ['ModelConfig', 'RadiationPINN', 'load_checkpoint', 'predict_checkpoint']
