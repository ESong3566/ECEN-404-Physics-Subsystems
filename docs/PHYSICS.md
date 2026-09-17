# Nonlinear ADE implementation and assumptions

`radiation_pinn/physics.py` implements a single effective quasi-neutral silicon
slab. It is a constrained behavioral model for a within-SMAJ400A LOOCV study.
The hidden field and fitted collection area are not measurements of the die.
A good waveform fit would not identify the actual doping profile, geometry,
lifetimes, or electric field.

## Coordinates, units, and interfaces

The physical coordinate is `x = L * xi`, where `0 <= xi <= 1`, `L` is in cm,
and physical time `t_s` is in seconds relative to the independent trigger.
The network receives `xi`, `t_s / time_scale_s`, and externally standardized
experimental features. No normalization statistics are fitted in the physics
module. The training pipeline must fit its feature transform on training shots
and save that transform alongside `ModelConfig.to_dict()` and `state_dict()`.

`forward(t_s, features, dose_rate, exposure_s)` returns positive current in A,
shape `(N,1)`. `current(...)` returns `total`, `prompt`, and `delayed` components.
`fields(xi,...)` returns excess concentration in cm^-3. `residual(xi,...)`
returns a dimensionless ADE residual; `residual_terms(...)` also returns each
physical rate in cm^-3 s^-1. Tensors may be float32 or float64. Calling prediction
under `torch.no_grad()` is supported: current calculation temporarily enables
coordinate differentiation and detaches its final result. Do not use
`torch.inference_mode()`, which prevents the coordinate derivatives required
for boundary flux.

Raw dose must represent rad(Si)/s for the conversion below to be literal.
If instrumentation dose has a different material calibration, that uncertainty
is an explicit modeling limitation, not a learned unit conversion.

## Equation

Let `u(x,t) >= 0` be excess electron-hole pair density. Assume local neutrality,
`n = n0 + u`, `p = p0 + u`, and `p0 = ni^2/n0`, with homogeneous n-type equilibrium
doping as a fixed effective prior. Use the conservative equation

```text
u_t = (D_a(u) u_x)_x - (v(u) u)_x - R_SRH(u) - R_Auger(u) + G(t).
```

The ambipolar diffusivity follows the Einstein relation with constant elementary
carrier diffusivities:

```text
mu_n = D_n / V_T,    mu_p = D_p / V_T
D_a(u) = (D_n mu_p p + D_p mu_n n) / (mu_n n + mu_p p)
       = D_n D_p (n+p) / (D_n n + D_p p).
```

`D_a` has units cm^2/s and depends on excess concentration. In the low-injection
n-type limit it tends to the minority-hole value `D_p`. At high injection it
tends to `2 D_n D_p / (D_n + D_p)` and remains between the two elementary
coefficients. The transport operator is differentiated in divergence form;
it contains both `D_a u_xx` and `(dD_a/du) u_x^2`. Substituting only
`D_a(u) * u_xx` would omit a nonlinear term. The constant-mobility Einstein
closure is a simplification: degeneracy, hot carriers, carrier-carrier mobility
reduction, and self-consistent Poisson electrostatics are not included.

The module optionally supports a fixed-through-current drift closure. Define
`E0` as the **dark quasi-neutral field**, not terminal bias divided by slab
length, and fix `J0/q = (mu_n*n0 + mu_p*p0)*E0`. Eliminating the local field
from the sum of the electron/hole drift-diffusion currents, then subtracting
the dark hole flux, gives

```text
v(u) = mu_n mu_p (n0-p0) E0 / (mu_n n + mu_p p).
F_excess = -D_a(u) u_x + v(u) u.
```

This has the expected positive minority-hole drift for positive `E0` in n-type
material. Concentration derivatives act on the **entire** drift flux `v(u)u`.
The default is `E0=0`: the data do not identify internal field or through-current.
Nonzero use requires independent physical justification; `|E0| <= 100 V/cm` is
a conservative code guard for this low-field approximation. The supplied study
must not infer it by using the held-out voltage. Bias remains an input condition
to the learned carrier shape but does not silently set the internal field.

This drift closure is a direct algebraic consequence of the electron/hole
current equations; the sign convention can be checked against the
[TU Wien drift-diffusion derivation](https://www.iue.tuwien.ac.at/phd/gehring/node26.html).

## Recombination rates

For midgap traps (`n1=p1=ni`), use

```text
Delta = n*p - ni^2 = u*(n0+p0+u)
R_SRH = Delta / [tau_p*(n+ni) + tau_n*(p+ni)]
R_Auger = (C_n*n + C_p*p) * Delta.
```

Both rates are in cm^-3 s^-1. The lifetimes are in seconds and the Auger
coefficients are in cm^6/s. A coefficient with inverse-density-squared units
must not be used as a lifetime. At zero excess both rates vanish exactly; at
high injection, `R_SRH -> u/(tau_n+tau_p)` and
`R_Auger -> (C_n+C_p)*u^3`. In low-injection n-type material,
`R_SRH` approaches `u/tau_p`. Stable algebra avoids subtracting nearly equal
`n*p` and `ni^2`; multiplication order avoids large concentration squares.
The forms and nominal silicon Auger coefficients follow
[COMSOL's documented SRH and Auger rates](https://doc.comsol.com/6.3/doc/com.comsol.help.semicond/semicond_ug_semiconductor.6.58.html).

## Generation and prompt current

Assume uniform deposited dose in silicon, pair-creation energy `epsilon=3.6 eV`,
and density `rho=2.33e-3 kg/cm^3` as nominal silicon priors. The definition
`1 rad = 0.01 J/kg` gives

```text
k_rad = 0.01*rho / (epsilon*q) = approximately 4.04e13 pairs/(cm^3 rad)
G(t) = k_rad * dose_rate * P(t),  in cm^-3 s^-1.
I_prompt = q * A * W * G(t),     in A.
```

`P` is a flat pulse with smooth cubic edges and exact support `0<t<exposure`.
Each edge lasts `min(pulse_edge_s, exposure/4)`. The modeled nominal dose rate
is the plateau rate; smoothing reduces integrated dose by one edge duration.
No response-derived pulse delay, width adjustment, or amplitude correction is
allowed. A measured radiation-pulse shape, if available independently, would
be a higher-value future input than learning its timing from the diode signal.
The prompt term is zero before the trigger and after generation ends.

## Hard conditions, delayed current, and normalization

The carrier ansatz is

```text
Uref = k_rad * dose_reference * time_scale
u = Uref * (dose_rate/dose_reference) * 4*xi*(1-xi)
    * [1-exp(-min(max(t,0),exposure)/time_scale)]
    * exp[-max(t-exposure,0)/tail_time] * softplus(network(...))
```

with an exact zero mask for `t<=0`, nonpositive dose, or nonpositive exposure.
For valid coordinates, this gives nonnegative concentration, absorbing boundary
conditions `u(0,t)=u(1,t)=0`, and zero initial/pre-trigger excess. The mask is
an explicit physical support condition, not data-driven clipping. Dose and
exposure must be validated by the data pipeline. The rise stops accumulating when generation ends, so response also tends to
zero continuously as exposure tends to zero. The rise and relaxation factors
are documented architectural priors and restrict which PDE solutions can be
represented. The PINN residual is a soft training penalty; the ansatz alone
does not prove the ADE has been solved.

The two outward collection fluxes yield

```text
F = -D_a(u) * u_xi/L + v(u)*u,   in cm^-2 s^-1
I_delayed = q*A*[F(xi=1) - F(xi=0)], in A.
```

Both slab boundaries are treated as collecting surfaces. The single-area,
single-slab pair-collection approximation does not reproduce a full two-region
junction or its weighting field. With absorbing boundaries and a positive
interior field, the total outward flux is positive. The field term vanishes
at each boundary because `u=0`, while it can change the interior solution.

Delayed collection remains after generation stops and approaches zero on the
fixed relaxation scale. An exact zero immediately at `t=exposure` would remove
physical carrier relaxation. In the scope's phrase 'outside the radiation
event', the event therefore includes its relaxation tail: response is exactly
zero before the trigger and asymptotically zero long afterward. Finite float
precision eventually underflows the tail to zero. No held-out-dependent cutoff
is applied.

All spatial derivatives are physical:

```text
u_x = u_xi/L
(D_a*u_x)_x = d_xi(D_a*u_xi)/L^2
(v*u)_x = d_xi(v*u)/L.
```

Time differentiation is with respect to the physical `t_s`; autograd propagates
the explicit `1/time_scale` in network inputs and the ansatz. The residual is
multiplied by `time_scale/Uref` to obtain a dimensionless training quantity.
There is no hidden logarithmic scaling of the radiation source. Current
polarity and any train-only supervised-target transform remain in the caller.

## Parameters and provenance

| Config parameter | Default | Unit / permitted domain | Status and source |
|---|---:|---|---|
| `hidden`, `depth` | 24, 2 | positive integer | Fixed small CPU architecture |
| `time_scale_s` | 1e-7 | s, >0 | Fixed numerical/ansatz prior |
| `dose_reference_rad_s` | 1e9 | rad(Si)/s, >0 | Fixed numerical reference |
| `length_cm` | 1e-3 | cm, >0 | Effective slab geometry prior |
| `depletion_width_cm` | 1e-4 | cm, >0 | Effective prompt-volume prior |
| `area_initial_cm2` | 1e-2 | cm^2 | Initial effective collecting area |
| `area_min_cm2`, `area_max_cm2` | 1e-6, 1 | cm^2, ordered positive | Fixed broad effective-area bounds |
| `diffusion_n_cm2_s`, `diffusion_p_cm2_s` | 35, 12 | cm^2/s, >0 | Nominal room-temperature silicon priors |
| `thermal_voltage_V` | 0.02585 | V, >0 | Nominal room-temperature Einstein relation |
| `majority_n_cm3` | 1e15 | cm^-3, >0 | Effective homogeneous n-type prior |
| `intrinsic_cm3` | 1e10 | cm^-3, >0 | Nominal silicon prior |
| `srh_tau_n_s`, `srh_tau_p_s` | 2e-7, 2e-7 | s, >0 | Effective lifetime priors, not measured |
| `auger_n_cm6_s`, `auger_p_cm6_s` | 2.8e-31, 9.9e-32 | cm^6/s, >=0 | Nominal silicon values in COMSOL documentation |
| `electric_field_V_cm` | 0 | V/cm, absolute value <=100 | Unsupported internal field disabled by default |
| `pulse_edge_s` | 2e-9 | s, >0 | Fixed smooth generation-edge prior |
| `tail_time_s` | 2e-7 | s, >0 | Fixed ansatz relaxation prior |
| `silicon_density_kg_cm3` | 2.33e-3 | kg/cm^3, >0 | Nominal silicon material prior |
| `pair_creation_eV` | 3.6 | eV/pair, >0 | Nominal silicon material prior |

Only neural weights and effective area are learned. The area uses
`A=Amin*exp(log(Amax/Amin)*sigmoid(raw))`, so it stays within fixed bounds.
Fixed constants are validated for finite values and permitted domains.
The geometry, area, generation efficiency, and concentration shape can trade
off; identifiability is not established. No private reference files were
copied into this module or sent to any external service. Public equations and
dimensional analysis informed this implementation. Local data/reference
metadata audits are recorded separately by the study pipeline.

## Validation and limits

Run from the repository root in WSL:

```bash
venv/bin/python -B -m unittest discover -s tests -p test_physics.py -v
```

The tests check finite forward values and parameter gradients; exact zero-dose,
zero-exposure, pre-trigger, initial and boundary conditions; low/high injection
diffusion and recombination limits; the analytically manufactured nonlinear
`D'(u)u_x^2` term; inverse-length-squared PDE and inverse-length flux scaling;
prompt-current units; drift sign and high-injection reduction; current under
`no_grad`; area bounds; and configuration serialization.

A 40-step float32 Adam optimization with 96 points, residual penalty, and
one CPU thread completed with finite losses/gradients in approximately 0.16 s
in the available environment. This is a numerical smoke check on a synthetic
target, not validation against experimental data. The root report must report
actual LOOCV residual and waveform losses separately. Circuit voltage comparison
is still needed: measured `V/load` is a load-current estimate and is not proven
equal to this parallel radiation-source current.


## Exploratory observation calibration after the initial smoke run

The uncalibrated smoke study is preserved. A training-only audit found different waveform polarities by known bias and a prompt-current lower bound incompatible with the training load-current proxy. The full study uses a fixed, fold-local calibration algorithm: weighted least-squares projection of the initial positive current kernel onto training targets selects one empirical sign per known bias group. An unseen bias uses the training-global sign. The analytic shared effective-area initializer uses the signed training projections. Its lower bound is `max(1e-16 cm², min(configured_minimum, training_area/100))`; the upper bound stays fixed. Checkpoints persist all signs, fitting-shot IDs, fitted area, actual bounds and configuration. No held-out response determines these values.

This parameter is an empirical response amplitude, not a measured die area. The signed export is only a candidate parallel current source. The large load-dependent differences between load current and source current, and bipolar measured responses, remain unresolved. The corrected study is exploratory, not an untouched preregistered experiment.

Data loss is the equal-shot mean of squared errors normalized by each training shot's own full-record current RMS. PDE residuals are divided by known dose/dose-reference so the loss is relative to each shot's plateau generation. A deterministic training-only DC voltage reference is fitted by OLS of pre-trigger medians against known bias, with a constant-reference fallback when rank deficient.
