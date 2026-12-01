"""Unfitted diode-electrode mapping control from the reported measurement setup.

The direct control excludes the coax; the line control includes an ideal lossless
coax. Both exclude the finite reverse-bias supply network.
It tests the electrode/current convention using the existing full diode laws,
not the simpler constant-C bare RC calculation. No measured response is read.
"""
from __future__ import annotations

import numpy as np
import torch

from radiation_pinn.voltage_circuit import (
    CircuitConfig, PROJECT_ROOT, SMAJ400ACircuit, _solve_step,
)


def calculate(time_s, current_magnitude_a, *, load_ohm, bias_v):
    """Return scope voltage and audit for a known nonnegative K-to-A source.

    The library coordinate is u = V_anode - V_cathode.
    Zero bias: the anode is grounded and the cathode is observed, so V_scope=-u.
    Reverse bias: an ideal cathode supply holds +B=-bias_v; the anode is
    observed across R to ground, so V_scope=u+B=u-bias_v.

    In both cases the physical radiation source flows cathode to anode. It
    enters the existing u-coordinate solver with positive sign. The zero-bias
    result is NOT obtained by merely flipping the old negative-source output;
    positive source must be solved first so the diode conducts in the correct
    direction. Signed metadata bias is zero or negative (reverse bias).

    Time/current are the complete requested integration grid; the existing
    implicit solver does not add internal timesteps. The first current must
    be zero for initialization at the known no-radiation DC operating point.
    """
    time = np.asarray(time_s, dtype=np.float64)
    current = np.asarray(current_magnitude_a, dtype=np.float64)
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)):
        raise ValueError('Time must be a finite, strictly increasing vector')
    if (current.shape != time.shape or not np.isfinite(current).all()
            or np.any(current < 0) or current[0] != 0):
        raise ValueError('Use a finite nonnegative K-to-A current, aligned with time and initially zero')
    load, bias = float(load_ohm), float(bias_v)
    if not np.isfinite([load, bias]).all() or load <= 0 or bias > 0:
        raise ValueError('Load must be positive; signed reverse bias must be nonpositive')

    circuit = SMAJ400ACircuit(CircuitConfig(measurement_mode='diode-node'),
                             library_path=PROJECT_ROOT/'experimental_setup/netlists/3Diodes.lib')
    with torch.no_grad():
        terminal, state = circuit.simulate(time, current, load_ohm=load,
                                           bias_v=bias, return_state=True)
    u = terminal.numpy()
    zero_bias = bias == 0.
    voltage = -u if zero_bias else u-bias
    diode_current = state['diode_current_a'].numpy()
    # Native-coordinate charge balance is also a direct circuit-level check.
    residual = current-(u-bias)/load-diode_current
    audit = {
        'model': 'Reported electrode mapping with existing SMAJ400A diode laws',
        'load_ohm': load, 'signed_metadata_bias_v': bias,
        'source_direction': 'Nonnegative radiation current from cathode to anode',
        'solver_source_sign': 1,
        'native_coordinate': 'u = anode voltage minus cathode voltage',
        'measurement': 'cathode-to-ground' if zero_bias else 'anode-to-ground',
        'grounded_electrode': 'anode' if zero_bias else None,
        'ideal_cathode_voltage_v': None if zero_bias else -bias,
        'observation_equation': 'V_scope = -u' if zero_bias else 'V_scope = u - bias_v',
        'initial_scope_voltage_v': float(voltage[0]),
        'native_junction_min_v': float(state['junction_voltage_v'].min()),
        'native_junction_max_v': float(state['junction_voltage_v'].max()),
        'scope_voltage_min_v': float(voltage.min()),
        'scope_voltage_max_v': float(voltage.max()),
        'max_kcl_residual_a': float(np.max(abs(residual))),
        'xyce_used': False, 'fitted_parameters': 0,
        'library_sha256': circuit.library_sha256,
        'circuit': circuit.provenance(),
        'limitations': [
            'No cable delay, distributed impedance, loss, or reflections',
            'Scope termination treated as a pure resistor without input capacitance',
            'Reverse-bias cathode supply ideal; reported 1 kOhm/1.45 uF network omitted',
            'Carrier current prescribed independently of circuit voltage',
            'Uses supplied grid and existing backward-Euler integration; convergence must be checked',
            'Known setup convention is a control, not proof of waveform agreement',
        ],
    }
    return voltage, audit


def calculate_line(time_s, current_magnitude_a, *, load_ohm, bias_v,
                   delay_s, impedance_ohm=50.):
    """Reported electrode mapping with an ideal lossless coax to the scope.

    ``delay_s`` is ONE-WAY cable delay (75 or 90 ns in the reported range).
    At the DUT, outgoing/returning waves obey v=a+b and i=(a-b)/Z0.
    A pure resistive scope returns b(t)=Gamma*a(t-2*delay_s), where
    Gamma=(R-Z0)/(R+Z0). Scope voltage is (1+Gamma)*a(t-delay_s).
    Its first possible arrival is delay_s after a DUT event; its first echo
    is 3*delay_s after that event. Successive echo spacing is 2*delay_s.

    For zero bias the waves use the diode's anode-minus-cathode coordinate;
    the measured cathode voltage has the opposite sign. For reverse bias
    the waves use the physical anode voltage with an ideal fixed cathode.
    Native diode voltage u is then v+bias_v, giving the solver a known
    Thevenin bias 2*b+bias_v and resistance Z0 at each step.

    Prehistory is the no-radiation DC operating point, including library
    leakage, rather than an artificial zero or a measured offset. Extra
    integration points limit delay interpolation to strictly past states.
    Current between supplied knots is linearly interpolated; this cannot
    restore an input pulse that the supplied current grid failed to resolve.
    No response alignment, fitting, Xyce, or measured voltage is used.
    """
    time = np.asarray(time_s, dtype=np.float64)
    current = np.asarray(current_magnitude_a, dtype=np.float64)
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)):
        raise ValueError('Time must be a finite, strictly increasing vector')
    if (current.shape != time.shape or not np.isfinite(current).all()
            or np.any(current < 0) or current[0] != 0):
        raise ValueError('Use a finite nonnegative K-to-A current, aligned with time and initially zero')
    load, bias = float(load_ohm), float(bias_v)
    delay, impedance = float(delay_s), float(impedance_ohm)
    if (not np.isfinite([load, bias, delay, impedance]).all()
            or load <= 0 or bias > 0 or delay <= 0 or impedance <= 0):
        raise ValueError('Load, one-way delay and impedance must be positive; signed bias nonpositive')
    # Keep every supplied knot. At most delay/4 per integration step prevents
    # interpolation of returning waves from accessing the step being solved.
    intervals = np.maximum(1, np.ceil(np.diff(time)/(delay/4)).astype(int))
    if int(intervals.sum()) > 500_000:
        raise ValueError('Line grid exceeds 500,000 steps; request a shorter diagnostic window')
    grid = np.r_[time[0], np.concatenate([
        np.linspace(left, right, int(count)+1)[1:]
        for left, right, count in zip(time[:-1], time[1:], intervals)])]
    source = np.interp(grid, time, current)
    gamma = (load-impedance)/(load+impedance)
    circuit = SMAJ400ACircuit(CircuitConfig(measurement_mode='diode-node'),
                             library_path=PROJECT_ROOT/'experimental_setup/netlists/3Diodes.lib')
    laws = circuit._laws
    junction, diode_current, charge, _ = _solve_step(
        laws, 0., load, bias, 0., 0., bias, None)
    u_initial = bias-load*diode_current
    # Native-coordinate line voltage equals u at zero bias, u-bias otherwise.
    line_bias = 0. if bias == 0. else bias
    port_initial = u_initial-line_bias
    outgoing_initial = .5*port_initial*(1+impedance/load)
    returning_initial = .5*port_initial*(1-impedance/load)
    outgoing = np.empty(len(grid), dtype=float)
    outgoing[0] = outgoing_initial
    junction_min = junction_max = float(junction)
    max_residual = 0.
    for k in range(1, len(grid)):
        delayed_time = grid[k]-2*delay
        returning = (returning_initial if delayed_time < grid[0]
                     else gamma*np.interp(delayed_time, grid[:k], outgoing[:k]))
        step_bias = line_bias+2*returning
        junction, diode_current, charge, _ = _solve_step(
            laws, source[k], impedance, step_bias, diode_current, charge,
            junction, grid[k]-grid[k-1])
        native_voltage = impedance*(source[k]-diode_current)+step_bias
        port_voltage = native_voltage-line_bias
        outgoing[k] = port_voltage-returning
        line_current = (outgoing[k]-returning)/impedance
        max_residual = max(max_residual, abs(source[k]-diode_current-line_current))
        junction_min = min(junction_min, junction)
        junction_max = max(junction_max, junction)
    received = (1+gamma)*np.interp(time-delay, grid, outgoing,
                                  left=outgoing_initial)
    voltage = -received if bias == 0. else received
    audit = {
        'model': 'Reported electrode mapping, existing diode laws, ideal lossless coax',
        'load_ohm': load, 'signed_metadata_bias_v': bias,
        'source_direction': 'Nonnegative radiation current from cathode to anode',
        'solver_source_sign': 1,
        'measurement': 'cathode-to-ground' if bias == 0. else 'anode-to-ground',
        'ideal_cathode_voltage_v': None if bias == 0. else -bias,
        'line_impedance_ohm': impedance, 'line_one_way_delay_s': delay,
        'scope_reflection_coefficient': gamma,
        'first_arrival_after_DUT_event_s': delay,
        'first_echo_after_DUT_event_s': 3*delay,
        'echo_spacing_s': 2*delay,
        'line_DC_history': 'Computed zero-source diode/load equilibrium, including leakage',
        'initial_scope_voltage_v': float(voltage[0]),
        'native_junction_min_v': float(junction_min),
        'native_junction_max_v': float(junction_max),
        'scope_voltage_min_v': float(voltage.min()),
        'scope_voltage_max_v': float(voltage.max()),
        'max_kcl_residual_a': float(max_residual),
        'integration_points': len(grid),
        'max_integration_step_s': float(np.diff(grid).max()),
        'xyce_used': False, 'fitted_parameters': 0,
        'library_sha256': circuit.library_sha256,
        'circuit': circuit.provenance(),
        'limitations': [
            'Ideal lossless line; no attenuation, dispersion, connectors or stray branches',
            'Scope termination is a pure resistor without input capacitance',
            'Reverse-bias cathode supply ideal; reported 1 kOhm/1.45 uF network omitted',
            'Carrier current prescribed independently of circuit voltage',
            'Backward-Euler diode integration and linear wave-history interpolation require convergence checks',
            'Physical propagation delay retained; PCD-to-DUT timing reference still unverified',
            'Known setup convention is a control, not proof of waveform agreement',
        ],
    }
    return voltage, audit
