# Radiation-diode PINN: model and run guide

This guide explains the active implementation: the scientific idea, the fold
protocol, the ADE/PINN equations, leakage prevention, every active Python file,
output artifacts, and the commands for tests, training, prediction, evaluation,
PWL export, and optional Xyce execution.

This is a proof-of-method study for sparse SMAJ400A radiation-diode data. The
current PINN results are poor; the strongest result is a reproducible,
leakage-tested validation pipeline.

## 1. Scientific question

Each experiment is a complete shot: a measured diode-voltage waveform plus
conditions known before observing that waveform. The known inputs are diode
identity, dose rate, exposure or pulse width, bias, load, and a requested time
grid.

The main study is whole-shot leave-one-out cross-validation (LOOCV):

1. Hold out one eligible SMAJ400A shot.
2. Train a fresh model on every other eligible SMAJ400A shot.
3. Fit preprocessing only on those training shots.
4. Freeze the checkpoint and predict the held-out waveform without reading its
   measured response.
5. Save the prediction and Xyce PWL source.
6. Only after the freeze, open the held-out response for metrics and plots.
7. Repeat for every eligible shot.

The split is by complete experimental shot. Randomly splitting time samples from
one waveform would leak information through nearby correlated samples. The
canonical manifest contains 21 eligible SMAJ400A shots and 17 explicit
exclusions.

## 2. Model overview

A PINN represents an unknown physical field with a neural network and trains it
with both data error and a differential-equation residual. Here the unknown
field is excess carrier density in a one-dimensional diode slab.

The network uses normalized position xi = x/L, physical time t in seconds
relative to an independent detector trigger, and four known-condition features:

- log10 dose rate;
- log10 exposure;
- bias voltage;
- log10 load resistance.

Those features are standardized using training shots only.

The active network is a small multilayer perceptron with tanh hidden layers and a
softplus scalar output. The output is nonnegative excess carrier density. Exact
support factors enforce:

- 4*xi*(1-xi): zero carrier at both absorbing boundaries;
- t <= 0: zero pre-trigger field and generation;
- a compact smooth generation pulse over the known exposure;
- an exponential post-exposure tail for delayed collection.

The model is reconstructed from each self-contained checkpoint. There is no
global model used to score every fold.

## 3. ADE physics

The model uses excess density u in cm^-3, physical length in cm, and time in
seconds. Effective parameters are documented priors, not measured SMAJ400A
constants.

Generation is:

G(t) = k_rad * dose_rate * pulse(t)

where k_rad converts deposited energy to electron-hole pairs per cubic
centimeter per rad(Si). The pulse is zero before the trigger and outside the
known exposure.

The nonlinear ambipolar diffusivity is represented schematically by:

D_a(u) = D_n D_p (n+p) / (D_n n + D_p p).

The residual is:

u_t - (D_a(u) u_x)_x + (v_E(u) u)_x
    + R_SRH(u) + R_Auger(u) - G(t) = 0.

Because the network differentiates with respect to xi, physical scaling is
applied:

- first spatial derivatives carry 1/L;
- second derivatives carry 1/L^2;
- boundary fluxes carry 1/L.

SRH and Auger are implemented as dimensionally consistent rates in cm^-3 s^-1.
An effective electric field is available but defaults to zero because the data
do not identify a trustworthy field profile.

The current has prompt and delayed pieces:

I_prompt  = q * A * W * G(t)
I_delayed = q * A * (outward_flux_right - outward_flux_left).

A is an effective collection area. In the exploratory full study, a fixed
polarity per known bias group and an area lower-bound adjustment are calibrated
from training responses only. These are empirical calibration parameters, not
measured geometry or calibrated instrumentation polarity.

The PDE residual is normalized by time, carrier, and known dose scales. This
makes residual magnitudes more comparable across shots; it does not certify
convergence.

## 4. Loss function

For each training shot:

total_loss = data_loss + physics_weight * PDE_loss

data_loss is mean squared error against the training shot's load-current proxy,
normalized by that shot's current RMS. PDE_loss is the mean normalized ADE
residual at collocation points.

There is no separate active before-trigger loss. Pre-trigger zero response is
hard-coded in the model: generation, field, and current are zero for t <= 0.
Pre-trigger samples can still contribute to ordinary supervised data loss.

The legacy trainer had explicit initial, boundary, and zero-dose penalties, but
it is not the active LOOCV path.

This is not one-shot meta-learning, formal zero-shot meta-learning, or Siamese
twin learning:

- response-free held-out inference is closest to a zero-shot protocol;
- one-shot adaptation is not used because it needs a separate support/query
  protocol and can leak responses;
- there is no twin encoder or contrastive/triplet loss.

## 5. Data and time handling

configs/shots.json is the canonical manifest. It stores CSV paths, columns,
conditions, fixed polarity metadata, and an independent detector trigger.

radiation_pinn.data has two important readers:

- load_time_grid(shot) reads only time values and is safe before prediction;
- load_response(shot) reads time and voltage for training or post-freeze scoring.

Both use one finite mask, stable time sorting, joint duplicate-time averaging,
and retain negative timestamps. Physical time is:

physical_time = CSV_time - trigger_s.

Negative timestamps are valid pre-trigger data. If Xyce requires nonnegative
time, the PWL exporter adds a response-independent offset and saves the inverse
mapping.

Large records are reduced only for prediction and training templates using
radiation_pinn.sampling. Sampling uses time and exposure only, preserves
endpoints, emphasizes the pulse and tail, and never reads response values.
Evaluation uses the full finite held-out record and interpolates the frozen
prediction onto it.

## 6. Leakage barrier and checkpoints

A fold checkpoint contains:

- model and optimizer state;
- model and run configuration;
- feature names, centers, and scales fitted on training shots;
- training-shot IDs, conditions, and CSV hashes;
- held-out known conditions and requested time grid;
- training-only voltage-reference regression;
- training-only waveform baseline;
- training-only polarity/area calibration when enabled;
- units, time transform, source hashes, random state, and training history.

frozen.json hashes checkpoint, prediction, PWL, metadata, circuit, and local
library artifacts. Evaluation verifies those hashes and held-out known
conditions before loading held-out voltage.

The real-data leakage audit replaced all 6,252 held-out response cells for
shot27271 with alternating 1e12 and NaN. Model tensors, preprocessing,
calibration, baseline, prediction arrays, and PWL bytes were identical. The
original CSV remained unchanged.

## 7. Baseline and metrics

The baseline uses training waveforms as current-per-dose templates on a
pulse-phase coordinate. It chooses templates by known load and bias, never by
held-out response similarity.

Current metrics are computed on the full frozen held-out grid:

- MAE and RMSE in amperes;
- NRMSE = RMSE / measured peak-to-peak range;
- peak-magnitude error;
- signed trapezoidal area/charge error;
- peak-time error only when detector timing is verified.

Near-zero NRMSE denominators are reported as undefined. A fixed zero-current
comparator is available as a descriptive post-freeze diagnostic.

The exploratory full study produced PINN mean/median NRMSE about 0.272/0.220
and baseline mean/median about 0.739/0.254. The baseline had lower RMSE in 13
of 21 folds. Predictions are often effectively flat, training losses remain
high, and circuit agreement is poor. These are negative modeling results, not
generalization evidence.

## 8. Python file map

### Root entry points and compatibility files

| File | Role |
|---|---|
| train_pinn.py | Compatibility wrapper forwarding to the package run command. |
| diodePINN.py | Compatibility exports for ModelConfig, RadiationPINN, checkpoint loading, and prediction. The old global single-shot model is inactive. |
| currentsource.py | Compatibility wrapper for checkpoint-to-PWL export. |
| mainsystem.py | Compatibility wrapper for the package CLI. |
| xycecompare.py | Compatibility wrapper for frozen-fold evaluation. |
| experiment_config.py | Compatibility view over the canonical shot manifest. |
| config.py | Project-root and Xyce-directory constants. |
| diode_db.py | Legacy diode parameter table used by the old model. |

### Active package

| File | Role |
|---|---|
| radiation_pinn/__main__.py | CLI: check, run, export, evaluate, xyce. |
| radiation_pinn/data.py | Shot metadata, manifest discovery, response-isolated readers, cleaning, negative time. |
| radiation_pinn/sampling.py | Deterministic time-only grid reduction. |
| radiation_pinn/physics.py | ModelConfig and nonlinear ADE PINN: fields, generation, transport, recombination, residual, current. |
| radiation_pinn/pipeline.py | Preprocessing, fold training, deterministic checkpoints, freeze, prediction, evaluation, aggregation. |
| radiation_pinn/baseline.py | Training-only condition-matched waveform baseline. |
| radiation_pinn/metrics.py | Current metrics and aggregate statistics. |
| radiation_pinn/plotting.py | Current comparison and summary PNGs. |
| radiation_pinn/xyce.py | PWL export, time offsets, path confinement, circuit staging, executable discovery, logs, simulation loading. |
| radiation_pinn/circuit_evaluation.py | Post-freeze Xyce voltage metrics and image. |
| radiation_pinn/diagnostics.py | Training-condition PDE and optimizer diagnostics; no model selection. |
| radiation_pinn/__init__.py | Package marker and version. |

### Scripts

| File | Role |
|---|---|
| scripts/report_study.py | Regenerates a Markdown report and diagnostics from frozen artifacts. |
| scripts/score_zero_baseline.py | Scores a fixed zero-current comparator after freeze. |
| scripts/check_real_leakage.py | Mutates a copy of a held-out response and checks exact prediction invariance. |

### Tests

| File | Scope |
|---|---|
| tests/test_data.py | Manifest, negative time, NaNs, sorting, duplicates, and response isolation. |
| tests/test_sampling.py | Time-only grid reduction and endpoint/budget behavior. |
| tests/test_physics.py | Conditions, finite gradients, coordinate scaling, transport, recombination, generation. |
| tests/test_pipeline.py | Folds, resume, held-out mutation invariance, calibration, metrics, protected paths. |
| tests/test_diagnostics.py | Fixed-grid diagnostics and JSON-safe failures. |
| tests/test_xyce.py | PWL, executable discovery, path safety, missing/nonzero/timeout behavior. |
| tests/test_circuit_evaluation.py | Post-freeze response barrier, hashes, time inversion, voltage metrics. |
| tests/test_cli.py | CLI export protection, manifest selection, and Xyce wiring. |

## 9. Commands

Run from Ubuntu/WSL:

    cd /home/eric-s/projects/PINN
    source venv/bin/activate

Check dependencies, Xyce discovery, eligible shots, and grids:

    python -B -m radiation_pinn check

Run all tests:

    python -B -m unittest discover -s tests -v

Fast smoke study, five epochs per fold:

    python -B -m radiation_pinn run \
      --config configs/smoke.json \
      --study smoke_rerun \
      --skip-xyce

Longer exploratory study:

    python -B -m radiation_pinn run \
      --config configs/full.json \
      --study full_rerun \
      --skip-xyce

Resume an interrupted fold:

    python -B -m radiation_pinn run \
      --config configs/full.json \
      --study full_rerun \
      --fold shot27271 \
      --resume \
      --skip-xyce

Regenerate metrics and images:

    python -B -m radiation_pinn evaluate --study runs/full_rerun

Export a checkpoint without overwriting frozen artifacts:

    python -B -m radiation_pinn export \
      --checkpoint runs/full_rerun/shot27271/checkpoint.pt \
      --output artifacts/exports/full_rerun/shot27271/pulse.txt

Run Xyce on one frozen fold:

    python -B -m radiation_pinn xyce \
      --fold runs/full_rerun/shot27271 \
      --xyce-exe "/mnt/c/Program Files/XyceNF_7.10/bin/xyce.exe"

Or configure discovery:

    export XYCE_EXE="/mnt/c/Program Files/XyceNF_7.10/bin/xyce.exe"

Run every frozen fold sequentially:

    for fold in runs/full_rerun/shot*; do
      python -B -m radiation_pinn xyce \
        --fold "$fold" \
        --xyce-exe "/mnt/c/Program Files/XyceNF_7.10/bin/xyce.exe"
    done

## 10. Verifying Xyce

Inspect a fold:

    cat runs/full_rerun/shot27271/xyce_status.json

Success requires status completed and returncode 0. Also check:

    runs/full_rerun/shot27271/xyce.log
    runs/full_rerun/shot27271/simulation.csv
    runs/full_rerun/shot27271/xyce_metrics.json
    images/full_rerun/shot27271_xyce.png

status skipped means prediction/export ran but Xyce did not. failed, timeout,
and unavailable are not successful circuit validation. xyce.log contains the
command, captured stdout/stderr, status, and local provenance hashes.

## 11. Output layout

    runs/<study>/
      study.json
      fold_metrics.csv
      summary.json
      <shot_id>/
        checkpoint.pt
        latest.pt
        prediction.npz
        prediction.csv
        pulse.txt
        pulse.metadata.json
        circuit.cir
        3Diodes.lib
        frozen.json
        metrics.json
        diagnostics.json
        xyce_status.json
        xyce.log
        simulation.csv
        xyce_metrics.json

    images/<study>/
    results/<study>_report.md
    artifacts/
    netlists/

## 12. How to explain the current result

The implementation enforces whole-shot response-free prediction, saves
reproducible fold artifacts, handles negative time, exports local PWL sources,
and runs without requiring Xyce. The real-data leakage audit passes.

The current model result is negative. Predictions are often effectively flat,
training losses remain high, PDE residuals are material, and Xyce voltage
agreement is poor. Likely causes include the mismatch between load-current
proxy and parallel source current, approximate circuit topology, unresolved
source polarity/DC reference, bipolar measured responses, and an ADE prior that
does not identify the observed amplitudes from so few shots.

The next useful experiment is a training-only ablation: first test whether a
simple condition-conditioned temporal surrogate can fit training waveforms,
then add the ADE residual, and separately validate a known synthetic current
through the Xyce circuit. Held-out responses must not choose amplitude
multipliers, time shifts, polarity, clipping, or model settings.

