# Optional Xyce stage

Training, prediction, export and current-proxy evaluation work without Xyce. The
executable is external and is never copied or modified. Circuit inputs and outputs
stay in repository-local fold directories. No desktop paths are used.

## Commands

From the repository in WSL, use the existing environment without bytecode writes:

```bash
venv/bin/python -B -m unittest discover -s tests -p 'test*xyce*.py' -v
venv/bin/python -B -m unittest discover -s tests -p test_circuit_evaluation.py -v
venv/bin/python -B -m radiation_pinn export --checkpoint runs/STUDY/FOLD/checkpoint.pt --output artifacts/exports/STUDY/FOLD/pulse.txt
venv/bin/python -B -m radiation_pinn xyce --fold runs/STUDY/FOLD
```

`currentsource.py` forwards to package `export`, `xycecompare.py` forwards to
`evaluate`, and `mainsystem.py` forwards to the package CLI. The old hand-chosen
amplitude/shift and measured-current blending paths were removed.

Executable selection is explicit `--xyce-exe`, then `XYCE_EXE`, then PATH
(`Xyce`, `xyce`, `xyce.exe`), then standard Program Files/Xyce*/bin installations,
including Windows Program Files mounted under WSL. A missing explicit/environment
choice produces an actionable unavailable status instead of falling back to a
different installation. Arguments are passed as a list; no shell is used.

## PWL and time convention

`export_pwl` accepts finite one-dimensional time/current arrays of equal length,
with at least two strictly increasing physical timestamps. Duplicate, unsorted or
nonfinite inputs are rejected. Negative pre-trigger samples are valid.

Simulation time is physical trigger time plus `max(0, -physical_time_s[0])`.
`pulse.metadata.json` records the inverse mapping, endpoints, units, source sign,
sample count and PWL SHA-256. If all requested timestamps are positive, a zero-current
origin is prepended at simulation time zero and recorded. No held-out-derived
alignment, smoothing, clipping or amplitude fit is applied. Only fixed signs +1/-1
are allowed, chosen from instrumentation conventions before prediction.

The default source `IDR 0 TRIG` injects positive current into TRIG. Positive current
raises the load voltage in the zero-bias circuit. `load_simulation` applies only the
saved inverse time offset and a common finite time/voltage mask, sort and deduplication.

## Circuit and uncertainty

`prepare_circuit` creates `circuit.cir` and copies `netlists/3Diodes.lib` into the
fold. The diode is `XD1 TRIG 0 SMAJ400A`, with a resistor to the known bias source
and the frozen current source from ground into TRIG. Output `simulation.csv`
contains `TIME`, `V(TRIG)`, and `I(IDR)`. Known reverse bias is -5.25 V in the
anode-to-cathode convention. Raw `V(TRIG)` includes its DC operating point.

SMAJ400A is a subcircuit in the pre-existing library, not a primitive model.
The legacy shot27271 circuit incorrectly instantiated MMSZ5226BT1G; the new circuit
consistently instantiates SMAJ400A. The library was copied byte-for-byte from the
existing project-owned `xyce/3Diodes.lib`. Manufacturer provenance, redistribution
terms and correspondence to the experimental diode are unverified. No private
reference material was copied or transmitted.

The measured channel is DC coupled, but its exact voltage reference and current
sign remain uncertain. The training pipeline documents its training-only DC
reference separately. Circuit scoring intentionally compares absolute simulated
voltage with raw measurement under only the fixed instrumentation polarity. It
never fits a held-out DC/sign correction. A successful numerical run is not
validation of the detailed measurement circuit or diode model.

## Post-freeze circuit evaluation

`circuit_evaluation.evaluate_circuit(fold, shot, images_dir)` verifies the frozen
artifact manifest, fixed shot conditions, successful fresh simulation, all saved
simulation input/output hashes, PWL hash and inverse time metadata before opening
the held-out response. It interpolates simulated voltage onto finite measured times
within the intersection of frozen prediction and simulation support. No extrapolation,
peak alignment, rescaling, baseline fitting or smoothing is performed.

`xyce_metrics.json` reports MAE/RMSE in V, range-normalized RMSE, absolute peak-magnitude
error in V and signed/absolute voltage-time area error in V s. Voltage-time area is
not charge. The NRMSE denominator is measured peak-to-peak voltage; values below
max(1e-12 V, 1e-12 times measured peak magnitude) produce null NRMSE. Peak-time error
is omitted unless the independent trigger convention is verified. Metrics use the
full finite overlapping window, retain DC voltage, and record the circuit/reference
uncertainty. Comparison images are written as `images/STUDY/SHOT_xyce.png`.

## Confinement, failure handling and provenance

`run_xyce` runs synchronously with a timeout and returns skipped, unavailable, failed,
timeout or completed. It always writes fold-local `xyce.log` and `xyce_status.json`
after valid fold-path resolution, preserving both streams, arguments and failure
reason. Skip does not resolve or launch an executable. Timeout terminates the child.

Completed means process exit zero; consumers must validate the expected CSV.
`simulation_csv` is null unless this successful invocation created/updated it;
stale CSV files are never claimed after failed, skipped or output-free runs.
Input and fresh-output hashes are saved for post-freeze circuit evaluation.

Custom netlists must be repository-local. Recursive include/library and PWL FILE
inputs are checked and staged into the fold. Dependencies are relative to the main
netlist directory, matching the run working directory. A template may refer to the
frozen fold pulse.txt. A conservative declarative SPICE subset is accepted; unsupported
directives/file keywords fail clearly. Absolute/escaping paths, symlink escapes,
protected paths and outputs overwriting inputs or runner metadata are rejected.
Staging does not overwrite a different existing fold input. Only the executable
may reside outside the repository.

## Verified infrastructure check

The existing Windows XyceNF 7.10.0 executable was invoked directly from WSL with a
repository-local working directory. `artifacts/xyce_smoke/` records a synthetic
zero-current, -5.25 V, 81.3 ohm check: exit 0, fresh simulation.csv, both streams
logged. This is an infrastructure test, not a held-out prediction or scientific
result. Focused tests use mocked subprocess results, test confinement and failure
cases, and verify the circuit evaluation barrier before response access.
