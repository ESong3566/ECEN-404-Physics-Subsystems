# Final PINN and DPM results record

Six completed experiment tables and the final presentation's summary images.
This publication contains **derived scores only**: no raw measurements, waveform
arrays, checkpoints, private documents or environments. No training, prediction
or rescoring was performed to create it.

![Six-experiment summary](images/PINN_DPM_six_experiments_table.png)

| Experiment | Updates/model | Models | Training records/model | Evaluated targets | Mean NRMSE |
|---|---:|---:|---|---|---:|
| PINN against measurements | 1,000 | 21 | 20 measured | 21 excluded measurements | 26.82% |
| Fixed DPM against measurements | No training | N/A | None | 21 experimental conditions | 50.19% |
| PINN against matched DPM responses | 1,000 | 21 | 20 DPM | 21 excluded DPM responses | 10.40% |
| PINN against the 200-record DPM bank | 25 | 100 | 198 DPM | 200 excluded DPM responses | 36.61% |
| Mixed PINN against measurements | 25 | 21 | 20 measured + 200 DPM | 21 excluded measurements | 65.01% |
| Mixed PINN against the DPM bank | 25 | 100 | 21 measured + 198 DPM | 200 excluded DPM responses | 36.73% |

The **10.40%** result uses 21 DPM responses generated at experimental conditions
with independent PCD radiation inputs, **not** the separate 200-record bank.
The image's "DPM-reformed measurements" means simulated responses, not edited
or cleaned measured voltages.

The bank has **100 Gaussian-input families with two load variants each**. Both
siblings stay excluded together: 100 family folds, not 200 independent physical
experiments. This design replaces the bank's original train/validation/test
partition. Waveform samples are never randomly split.

**221** in the mixed-row image is the available pool (200 synthetic + 21 measured),
not the training or evaluated count. The two mixed rows use different fitted
models and holdout schemes; neither is a pure cross-source transfer experiment.
Records receive equal loss weight, not the two sources equal total weight.
All 421 bank-study predictions froze before held-out scoring.

![Mixed-training comparison](images/mixed_training_NRMSE_bars.png)

Different budgets, inputs and training counts prevent attributing changes solely
to more data. The measured reference used refined area initialization; the three
bank groups did not. New measured studies use corrected 50-ohm loads for
shots27306/27307; historical references retain 81.3-ohm metadata. Synthetic
accuracy is agreement with an assumed generator, not new real-device evidence.
These finite-budget results do not establish convergence.

## Metrics and provenance

The six unchanged CSVs in [tables/](tables/) include per-record scores, equal-record
`MEAN` and `AVAILABLE` rows. Empty cells are unavailable, not zero. The
[manifest](manifest.json) records exact means, counts, budgets, source identities
and SHA-256 hashes; PNG/SVG images preserve the same displayed values.

- NRMSE, R-squared, peak-magnitude error and RMS-voltage error use the first
  response. NRMSE is 100 times RMSE divided by the reference voltage range within
  that interval; the aggregate gives each evaluated record equal weight.
- A numerical detector selects the completed first pulse after prediction
  freeze. Only incomplete recovery permits **200 ns from reference onset**,
  requiring full reference/prediction support. Other unavailable cases remain
  unavailable. [Metric policy](../../docs/VALIDATION_METRICS.md).
- Measured-target rows have 20 pulses + 1 step; the matched 21-DPM row has
  18 + 3; both 200-DPM target rows have 150 + 50. All four accuracy metrics cover
  every target.
- Signed onset lag uses a separate detector; positive means prediction later,
  and trigger calibration is unverified. Available counts are **57/200** for
  DPM-bank-only training and **54/200** for mixed-to-DPM; other rows have 21/21.
- MFLOP/prediction is **covered inference arithmetic** for 4,096 requested times
  from -0.2 to 1 microsecond. Supported PyTorch `FlopCounterMode` operations and
  internal-circuit arithmetic/solver estimates are combined. This is not an
  exhaustive operation count, runtime or training cost.
  [Cost accounting](../../docs/COMPUTATIONAL_COST.md).

## Code and new-run commands

The [PINN](../../PINN/physics.py) produces carrier-derived current through the
[internal circuit](../../radiation_pinn/voltage_circuit.py), trained by the
[fold pipeline](../../radiation_pinn/pipeline.py). The
[DPM](../../validation/physics/deterministic_physics.py) solves the assumed carrier
equations numerically; its [generator](../../validation/physics/synthetic_data.py)
exports synthetic targets. Active workflows do not invoke Xyce.

From the repository root with dependencies installed (fresh study names required):

```bash
# New measured PINN; requires the original unchanged CSVs under data/.
venv/bin/python -B commands.py train NEW_PINN full \
  --setup report-pcd --refine-current-init --epochs 1000 \
  --hidden 8 --depth 8 --workers 4 --data-dir data

# New paired Gaussian-input DPM bank; uses metadata, not measured responses.
venv/bin/python -B commands.py synthesize NEW_DPM_BANK \
  --count 200 --seed 1729 --points 6001 --cells 80 \
  --area-cm2 0.00031622776601683794 --end-us 12 --step-ns 0.5 --workers 4

# All three bank comparisons; requires the bank and measured cohort.
venv/bin/python -B -u -m validation.fitting.bank_mixed NEW_BANK_COMPARISON \
  --pool NEW_DPM_BANK --epochs 25 --workers 4

# Verify freezes, then profile cost into a separate study.
venv/bin/python -B -m validation.fitting.bank_cost \
  --study NEW_BANK_COMPARISON --verify-only
venv/bin/python -B -u -m validation.fitting.bank_cost NEW_BANK_COST \
  --study NEW_BANK_COMPARISON --workers 4

venv/bin/python -B commands.py webgui
```

These commands create **new studies**. Their syntax was checked against actual
CLI help; they were not run during publication. Review the current experiment
database before training. See [bank protocol](../../validation/fitting/BANK_MIXED.md),
[synthetic generation](../../validation/physics/SYNTHETIC_DATA.md) and
[native workflow](../../docs/NATIVE_DEMO.md). Ordinary PINN training saves
accuracy metrics but does not automatically profile cost.

This compact record cannot alone reproduce historical numbers or rebuild the
full slideshow: original inputs, matching executed sources/settings and saved
artifacts are not bundled. The GUI may therefore show only newly generated
studies on a fresh clone. This record's CSVs and images remain directly readable.
The manifest binds copied artifacts to their local source publication and study
hashes without copying those source contents. Current code hashes describe the
publication's source state, not every historical executed implementation. Cite
this folder using the published Git commit permalink for a stable report link.
