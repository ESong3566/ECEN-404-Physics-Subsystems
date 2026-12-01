"""Measured-voltage supervision through the existing diode circuit.

This module holds the new training objective; pipeline.py still owns the fold
boundary. Only admitted training shots are passed here. Xyce is never needed
for training, and no equivalent-current target is reconstructed.
"""
from dataclasses import dataclass
import numpy as np
import torch

from .voltage_circuit import CircuitConfig, SMAJ400ACircuit


@dataclass
class VoltageBatch:
    shot: object
    inputs: tuple
    time_s: torch.Tensor
    measured_v: torch.Tensor
    measured_indices: torch.Tensor
    scale_v: float
    end_s: float
    radiation_profile: object = None


def make_batches(shots, responses, preprocessing, config, circuit,
                 tensor_inputs, training_indices, *, profiles=None):
    """Keep measured samples for loss; add time-only points for circuit dynamics."""
    from .pipeline import radiation_grid_options
    profiles = profiles or {}
    batches = []
    for shot, (time, voltage) in zip(shots, responses):
        profile = profiles.get(shot.shot_id)
        options = {} if profile is None else {'radiation_profile': profile}
        selected = training_indices(time, shot.exposure_s, config.samples_per_shot, **options)
        measured_time = time[selected]
        grid = circuit.integration_grid(measured_time, shot.exposure_s,
                                        **radiation_grid_options(profile))
        indices = np.searchsorted(grid, measured_time)
        if not np.array_equal(grid[indices], measured_time):
            raise ValueError("Circuit grid must preserve measured timestamps exactly")
        batches.append(VoltageBatch(
            shot=shot,
            inputs=tensor_inputs(grid, {
                'dose_rate_rad_s': shot.dose_rate_rad_s,
                'exposure_s': shot.exposure_s, 'bias_v': shot.bias_v,
                'load_ohm': shot.load_ohm}, preprocessing),
            time_s=torch.as_tensor(grid, dtype=torch.float64),
            measured_v=torch.as_tensor(shot.polarity * voltage[selected], dtype=torch.float64),
            measured_indices=torch.as_tensor(indices, dtype=torch.long),
            scale_v=preprocessing['training_voltage_scale_V'][shot.shot_id],
            end_s=max(float(time[-1]), 5 * shot.exposure_s),
            radiation_profile=profile))
    return batches


def voltage_loss(current_a, batch, circuit):
    """Normalized voltage MSE. Raw voltage retains its DC level and polarity."""
    predicted = circuit.simulate(batch.time_s, current_a.reshape(-1),
                                 load_ohm=batch.shot.load_ohm,
                                 bias_v=batch.shot.bias_v)
    residual = (predicted[batch.measured_indices] - batch.measured_v) / batch.scale_v
    return torch.mean(residual.square())


def initialize_current(model, batches, circuit, *, calibrate_sign, refine_area=False):
    """Fit one shared initial area through voltage, using TRAINING shots only.

    A small fixed logarithmic search avoids initializing against incompatible
    V/R targets. Circuit parameters and physical area bounds remain fixed.
    Optional source orientation is selected per known bias, as in the legacy
    workflow, but its criterion is now the measured-voltage loss. Enabling the
    prompt-ratio readout also enables local area refinement, even when
    refine_area is false; the original default branch remains unchanged.
    """
    if refine_area or model.config.learn_prompt_ratio:
        return _initialize_refined_current(model, batches, circuit, calibrate_sign=calibrate_sign)
    low, high = model.config.area_min_cm2, model.config.area_max_cm2
    areas = np.unique(np.r_[np.geomspace(low, high, 7),
                            model.config.area_initial_cm2])
    # Current is exactly proportional to area for a fixed initial carrier field.
    initial_area = float(model.area_cm2.detach())
    currents = [model(*batch.inputs,radiation_profile=batch.radiation_profile).detach().reshape(-1) / initial_area
                for batch in batches]
    biases = sorted({batch.shot.bias_v for batch in batches})
    signs = (1., -1.) if calibrate_sign else (1.,)
    candidates = []
    for area in areas:
        losses = {}
        for sign in signs:
            with torch.no_grad():
                losses[sign] = [float(voltage_loss(shape * float(area) * sign, batch, circuit))
                                for shape, batch in zip(currents, batches)]
        group_signs = {
            bias: min(signs, key=lambda sign: sum(
                value for value, batch in zip(losses[sign], batches)
                if batch.shot.bias_v == bias))
            for bias in biases}
        score = float(np.mean([losses[group_signs[batch.shot.bias_v]][i]
                               for i, batch in enumerate(batches)]))
        fallback = min(signs, key=lambda sign: sum(losses[sign]))
        candidates.append((score, float(area), group_signs, fallback))
    score, area, group_signs, fallback = min(candidates, key=lambda row: row[0])
    fraction = np.clip(np.log(area / low) / np.log(high / low), .001, .999)
    with torch.no_grad():
        model.area_raw.fill_(float(np.log(fraction / (1. - fraction))))
    actual_area = float(model.area_cm2.detach())
    with torch.no_grad():
        actual_loss = float(np.mean([
            float(voltage_loss(shape * actual_area * group_signs[batch.shot.bias_v], batch, circuit))
            for shape, batch in zip(currents, batches)]))
    return {
        'method': 'Training-only voltage-loss search of shared area and optional source sign',
        'fallback_sign': fallback,
        'bias_groups': [{'bias_v': bias, 'sign': group_signs[bias],
                         'training_shots': [b.shot.shot_id for b in batches
                                            if b.shot.bias_v == bias]}
                        for bias in biases],
        'initial_area_cm2': actual_area,
        'area_bounds_cm2': [low, high],
        'initial_voltage_loss': actual_loss,
        'area_search': [{'area_cm2': row[1], 'voltage_loss': row[0]} for row in candidates],
        'interpretation': ('Fixed documented K-to-A source; effective area initialized from training voltages only'
            if circuit.config.measurement_mode=='report-node' else
            'Empirical source orientation; measurement mapping remains provisional.')
    }



def _initialize_refined_current(model, batches, circuit, *, calibrate_sign):
    """Refine TRAINING-only area and, optionally, prompt/delayed balance.

    The carrier field is fixed during this small search. All trials use the same
    voltage loss as training; no response reconstruction or held-out data enters.
    """
    low, high = model.config.area_min_cm2, model.config.area_max_cm2
    areas = np.unique(np.r_[np.geomspace(low, high, 7), model.config.area_initial_cm2])
    initial_area = float(model.area_cm2.detach())
    initial_ratio = float(model.prompt_ratio.detach())
    with torch.no_grad():
        terms = [model.current(*b.inputs, radiation_profile=b.radiation_profile) for b in batches]
    prompt = [v["prompt"].detach().reshape(-1) / initial_area / initial_ratio for v in terms]
    delayed = [v["delayed"].detach().reshape(-1) / initial_area for v in terms]
    # Starting with unity gives deterministic preference to the simpler readout
    # when two settings tie. Endpoints are moved slightly inside for gradients.
    ratios = [1.0]
    if model.config.learn_prompt_ratio:
        ratios += [float(v) for v in np.geomspace(model.config.prompt_ratio_min,
                    model.config.prompt_ratio_max, 5) if not np.isclose(v, 1.0)]
    biases = sorted({b.shot.bias_v for b in batches})
    signs = (1., -1.) if calibrate_sign else (1.,)
    trials = []

    def evaluate(area, ratio):
        fraction = np.clip(np.log(area / low) / np.log(high / low), .001, .999)
        with torch.no_grad():
            model.area_raw.fill_(float(np.log(fraction / (1. - fraction))))
        actual_area = float(model.area_cm2.detach())
        currents = [(p * ratio + d) * actual_area for p, d in zip(prompt, delayed)]
        with torch.no_grad():
            losses = {sign: [float(voltage_loss(current * sign, batch, circuit))
                            for current, batch in zip(currents, batches)] for sign in signs}
        group_signs = {bias: min(signs, key=lambda sign: sum(
            value for value, batch in zip(losses[sign], batches) if batch.shot.bias_v == bias))
            for bias in biases}
        score = float(np.mean([losses[group_signs[b.shot.bias_v]][i] for i,b in enumerate(batches)]))
        trial = dict(area_cm2=actual_area, prompt_ratio=ratio, voltage_loss=score,
                     group_signs=group_signs, fallback=min(signs,key=lambda sign:sum(losses[sign])),
                     area_raw=float(model.area_raw.detach()))
        trials.append(trial)
        return trial

    for requested_ratio in ratios:
        if model.config.learn_prompt_ratio:
            model.set_prompt_ratio(requested_ratio)
        ratio = float(model.prompt_ratio.detach())
        coarse = [evaluate(area, ratio) for area in areas]
        best_index = min(range(len(coarse)), key=lambda i: coarse[i]["voltage_loss"])
        # One local log refinement between adjacent coarse levels. Retain all
        # coarse candidates, so refinement cannot discard the starting solution.
        left, right = areas[max(0,best_index-1)], areas[min(len(areas)-1,best_index+1)]
        for area in np.geomspace(left, right, 9):
            if not np.any(np.isclose(area, areas, rtol=1e-12, atol=0)):
                evaluate(float(area), ratio)
    best = min(trials, key=lambda row: row["voltage_loss"])
    with torch.no_grad():
        model.area_raw.fill_(best["area_raw"])
    if model.config.learn_prompt_ratio:
        model.set_prompt_ratio(best["prompt_ratio"])
    # Record the actual initialized model, including rounding at bounded maps.
    with torch.no_grad():
        actual_loss = float(np.mean([float(voltage_loss(
            model(*batch.inputs, radiation_profile=batch.radiation_profile).reshape(-1)
            * best["group_signs"][batch.shot.bias_v], batch, circuit)) for batch in batches]))
    return {
        "method": "Training-only local log-area refinement with optional prompt/delayed readout calibration",
        "fallback_sign": best["fallback"],
        "bias_groups": [{"bias_v":bias,"sign":best["group_signs"][bias],
                         "training_shots":[b.shot.shot_id for b in batches if b.shot.bias_v==bias]}
                        for bias in biases],
        "fitted_on_shots": [b.shot.shot_id for b in batches],
        "initial_area_cm2": float(model.area_cm2.detach()), "area_bounds_cm2": [low,high],
        "initial_prompt_ratio": float(model.prompt_ratio.detach()),
        "prompt_ratio_bounds": ([model.config.prompt_ratio_min,model.config.prompt_ratio_max]
                                if model.config.learn_prompt_ratio else [1.,1.]),
        "requested_prompt_ratio_grid": ratios,
        "initial_voltage_loss": actual_loss,
        "area_search": [{k:row[k] for k in ("area_cm2","prompt_ratio","voltage_loss")} for row in trials],
        "interpretation": "Effective output calibration fitted only on training voltage; not measured diode geometry. "
                          "Carrier equations, circuit and source-direction rule are unchanged.",
    }


def circuit_from_checkpoint(checkpoint):
    """Rebuild fixed circuit equations without any measurement or library file."""
    metadata = checkpoint.get('circuit_model')
    if metadata is None:
        raise ValueError("Checkpoint was trained in proxy mode; no training circuit is stored")
    options = {}
    if metadata.get('library_variant'):
        if metadata['library_variant'] != 'bounded_dfor_calibration':
            raise ValueError('Unsupported saved circuit-library variant')
        # These values are semantic-hash-bound to the checkpoint and its
        # frozen library copy, rather than reloaded from a mutable source file.
        options = {'library_parameters': metadata['library_parameters'],
                   'allow_calibrated_parameters': True}
    circuit = SMAJ400ACircuit(CircuitConfig.from_dict(metadata['config']), **options)
    if circuit.library_parameters != metadata['library_parameters']:
        raise ValueError("Saved circuit parameters differ from this solver implementation")
    return circuit
