# Radiation-Diode Component Twin: Project Scope

## Project purpose

This project develops a behavioral SPICE-compatible model of radiation-induced diode behavior from a very small set of experimental shots. The model represents the radiation response as a time-dependent current source used alongside the manufacturer's diode model in Xyce.

The immediate research question is not whether the model can reproduce a shot that it was trained on. It is whether one model trained on other experiments can predict a completely held-out experiment from information that would be known before seeing that experiment's measured response.

The available data are sparse: typically only 2-6 usable trials for a selected diode. Because of that limitation, this project is a proof-of-method and a comparison of modeling approaches, not evidence of broad device generalization.

## Primary goal: whole-trial LOOCV

Use leave-one-out cross-validation (LOOCV) at the experiment level.

For a set of `N` eligible trials of the same diode:

1. Select one complete trial as the held-out test trial.
2. Train a fresh model on the other `N - 1` trials.
3. Freeze the trained model and preprocessing state.
4. Give the model only the held-out trial's known experimental conditions, such as diode identity, dose rate, exposure or pulse width, bias, load, and the requested time grid.
5. Predict the radiation-induced current waveform for the held-out conditions.
6. Export the predicted current as a PWL source suitable for Xyce.
7. When Xyce is available, run the circuit and compare its simulated voltage with the measured held-out voltage.
8. Repeat until every eligible trial has been held out once.

The fundamental unit of separation is the whole experimental shot. Randomly splitting time samples from one waveform into training and test sets is not valid because nearby samples from the same waveform are highly correlated.

## Which trials belong in one LOOCV study

The main study should use trials from one diode type. For our purposes, focus only on the SMAJ400A diode (within the diode study report, you should be able to see which shot corresponds to which diode)
- A diode with at least two trials can form a minimal within-diode LOOCV study, although results from only two trials are extremely weak.
- A diode represented by only one trial cannot be evaluated with within-diode LOOCV.
- Holding out the only trial of a diode type while training on different diodes is an out-of-domain transfer test. It may be reported separately, but it must not be presented as ordinary LOOCV performance.

The code should discover eligible trials from configuration rather than hard-code an assumed count.

## Strict leakage rules

The held-out response waveform must not influence training or prediction. This includes indirect influence.

The following must be fitted or selected from training trials only:

- normalization statistics;
- smoothing settings chosen from data;
- time offsets or alignment parameters;
- amplitude multipliers or polarity corrections that were not fixed from instrumentation metadata;
- clipping thresholds inferred from responses;
- early stopping, loss weights, model selection, and hyperparameter selection;
- any template waveform or baseline scaling parameters.

After the prediction has been generated and saved, the held-out waveform may be opened for scoring and plotting. The held-out time grid and known test conditions may be used to request predictions because they are inputs, not target-response values.

Shot-specific post-processing such as manually selected amplitude scaling, time shifting, or blending the predicted current with current derived from the held-out voltage invalidates the fold and must not be used.

If hyperparameters are tuned, use a nested validation procedure inside the `N - 1` training shots or choose and document fixed values before LOOCV. With so few trials, fixed and physically justified settings are usually more defensible.

## Time handling and pre-trigger samples

Negative time values are valid when the recorded waveform begins before the radiation trigger. They are not an alignment error.

Use one documented time convention throughout the pipeline:

- define `t = 0` from an instrumentation trigger or other metadata that exists independently of the held-out diode response;
- retain negative-time samples as a pre-trigger region when useful;
- enforce zero radiation generation and approximately zero excess-carrier response before the trigger;
- if internal normalized time is used, store the reversible transform in the fold checkpoint;
- preserve the physical time axis in evaluation plots and metadata;
- if Xyce requires nonnegative simulation time, apply one documented response-independent export offset and save the inverse mapping beside the PWL file.

Do not locate the held-out pulse by finding its voltage peak and then shifting the prediction to match it. That uses the answer during prediction. If no response-independent trigger exists, report time-aligned metrics as potentially optimistic or omit them.

All arrays derived from a trial must be filtered with the same finite-value mask, sorted by time together, and deduplicated consistently. A negative starting time must never by itself cause a response-alignment failure.

## Model scope

The PINN should model excess-carrier behavior using a one-dimensional ambipolar diffusion equation (ADE) and convert the internal carrier solution into a radiation-induced current. The intended high-injection formulation includes:

- carrier-dependent ambipolar diffusion;
- drift or electric-field dependence when it can be supported and unit-checked;
- Shockley-Read-Hall and Auger recombination expressed with dimensionally consistent rates or lifetimes;
- prompt current from the depletion region;
- delayed current derived from carrier flux at the quasi-neutral-region boundaries;
- initial and boundary conditions that enforce physically meaningful behavior;
- zero radiation-induced current outside the radiation event.

The implementation must distinguish normalized coordinates from physical coordinates. If `x_normalized = x / L`, spatial derivatives in the ADE and flux equations must include the required powers of the physical length `L`.

Every physical parameter and learned transform should have documented units, valid bounds, and a clear source. If a formula in the notes conflicts with dimensional analysis or a cited source, document the conflict and use the defensible form rather than silently forcing the equation into code.

## End-to-end workflow

```mermaid
flowchart TD
    A["Experiment configurations"] --> B["Choose SMAJ400A diode and one held-out shot"]
    B --> C["Fit preprocessing and PINN on N - 1 shots"]
    C --> D["Freeze fold checkpoint"]
    D --> E["Predict held-out current from known conditions"]
    E --> F["Export PWL current source"]
    F --> G["Run Xyce when available"]
    G --> H["Score against held-out measurement"]
    H --> I["Aggregate all folds"]
```

The Python training and export pipeline must still be testable when Xyce is not installed in WSL. Xyce execution is an optional downstream stage, not a prerequisite for producing a valid checkpoint or PWL file.

## Xyce integration and project boundaries

The Xyce executable is an external dependency and does not belong in the repository. It may remain in its Windows installation directory and, when permissions allow, be launched from WSL. However, the project must not depend on circuit files or generated results stored on the Windows desktop or elsewhere outside the repository.

Use a repository-local layout such as:

```text
PINN/
├── netlists/                  # Circuit files and permitted model libraries
├── runs/                      # Training checkpoints and fold metadata
└── artifacts/xyce/<fold>/     # PWL input, Xyce logs, and simulation output
```

Refactor `mainsystem.py`, `currentsource.py`, `xycecompare.py`, and experiment configuration so that:

- the project root is resolved from the source-file location rather than the current working directory;
- netlist paths are repository-relative and configurable;
- PWL files, plots, logs, and Xyce output are written under a fold-specific repository directory;
- no source file contains a user-specific desktop path;
- the Xyce executable is selected by a command-line option or an environment variable such as `XYCE_EXE`, with optional automatic discovery;
- invoking an external Xyce executable grants no permission to modify its installation directory or write elsewhere outside the project;
- subprocess arguments are passed as a list, failures preserve stdout/stderr in a local log, and missing Xyce produces a clear actionable message;
- training, prediction, export, and evaluation can run with Xyce disabled.

If Xyce cannot access a WSL path directly, run it with the working directory set to the repository-local simulation folder using a Windows-accessible WSL path. Do not work around the problem by restoring hard-coded desktop locations.

## Evaluation

Report each fold separately before presenting any aggregate. At minimum, include:

- MAE, RMSE, and a clearly defined normalized RMSE;
- peak magnitude error;
- peak-time error only when the trigger convention is leakage-free;
- waveform area or charge error;
- plots of predicted versus measured response on the same physical time axis;
- comparison with a simple, leakage-free baseline.

Because trial magnitudes and durations differ, do not rely on raw MSE alone. Define every metric, its units, its evaluation window, and how near-zero denominators are handled. Report median and range across folds in addition to the mean when possible.

A useful baseline may reuse or interpolate training waveforms using only known experimental conditions. It must not tune its scale or shift from the held-out response.

## Success criteria

The minimum successful outcome is a correct and reproducible validation pipeline, even if the PINN does not outperform the baseline.

1. Every eligible fold trains independently and saves a self-contained checkpoint.
2. A checkpoint can generate the held-out PWL current without loading the held-out response values.
3. Automated tests demonstrate that changing held-out voltage/current values cannot change the trained checkpoint or pre-evaluation prediction.
4. Negative-time, pre-trigger data are handled correctly.
5. The nonlinear ADE implementation has finite gradients, correct coordinate scaling, dimensional documentation, and limiting-case tests.
6. Metrics, plots, and fold metadata are saved reproducibly.
7. Xyce absence is handled cleanly; the code explains how to run the circuit stage later.
8. Xyce circuit inputs and outputs remain inside the repository even when the executable itself is external.
9. Failures and negative results are reported honestly. A working pipeline is not evidence that the PINN generalizes well.

## Expected deliverables

- cleaned and documented source code;
- configuration-driven experiment discovery;
- one checkpoint and prediction artifact per fold;
- one PWL current source per fold;
- per-fold metrics and aggregate summary files;
- comparison plots and a leakage-free baseline;
- automated tests for loading, time handling, leakage, physics residuals, checkpointing, and export;
- `OVERNIGHT_REPORT.md` describing changes, results, failures, assumptions, and remaining work;
- complete commands for environment setup, tests, training, prediction, PWL export, and optional Xyce execution.

## Repository and reference boundaries

The following directories are read-only and must never be modified, deleted, renamed, reformatted, or used for generated output:

- `BruteForceResults/`
- `data/`
- `oldPINN/`
- `unused/`
- `venv/`

The project may read measurement data from `data/`, but all derived artifacts must go elsewhere, such as `runs/`, `artifacts/`, or `results/`.

Create a local `references/` directory for papers, manuals, equations, and project notes. Its contents are read-only source material and must remain local. Do not upload, publish, push, paste, or transmit those files or their contents to any external service. Add `references/` to `.gitignore` before placing files there.

All other project files may be reorganized, replaced, created, or deleted when that improves correctness and maintainability. Preserve recoverability with Git, do not push to a remote, and record major design decisions in the overnight report.

## Required scientific caveat

With only 2-6 experiments, LOOCV estimates will have high variance and one unusual shot can dominate the result. Passing LOOCV would show limited interpolation or transfer among the available conditions; it would not prove that the model learned complete diode physics or will generalize across arbitrary dose rates, loads, biases, pulse widths, or diode types.
