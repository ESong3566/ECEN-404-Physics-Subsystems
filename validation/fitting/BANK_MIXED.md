# PINN comparisons using the 200-record DPM bank

This separate, fixed-budget study uses the existing
`synthetic_smaj400a_200_20261101` bank and the 21 enabled SMAJ400A experiments.
It does not replace the earlier 21-condition, 1,000-update synthetic result.
The bank uses hypothetical Gaussian radiation profiles. Experimental records
use their independently recorded PCD radiation profiles. The input adapter
preserves each profile exactly; no target-origin feature is added.

## Declared comparisons

| Comparison | Models | Training records per model | Excluded records |
|---|---:|---|---|
| Synthetic-trained PINN vs DPM bank | 100 | 198 synthetic | Both load siblings of one family |
| Mixed-trained PINN vs measurements | 21 | 20 measured + 200 synthetic | One measured shot |
| Mixed-trained PINN vs DPM bank | 100 | 21 measured + 198 synthetic | Both load siblings of one family |

There are **221 models and 421 held-out predictions**. Synthetic LOOCV means
leave-one-family-out: the two load versions share radiation conditions, so
their family stays together. This explicitly replaces the bank's supplied
80/10/10 partition for this experiment. Waveform samples are never randomly
split. The mixed groups use different fitted models for their different
holdout tasks, unlike the earlier paired 21-condition study.

Each model receives **25 Adam updates**, eight hidden layers of eight neurons,
voltage weight 100, ADE weight 0.1, 128 voltage samples and 32 ADE locations per
training record, and seed 1729. Every update visits every admitted record.
The report-PCD full preset is otherwise retained, including the fixed positive
carrier/current construction and native circuit. Training-only normalization
and area initialization are fitted separately in every fold.
`refine_current_initialization=false` is explicitly shared by all three groups.
It matches the earlier synthetic/mixed initialization, while the saved
measured-only 1,000-update reference used refinement. Historical comparisons
therefore differ in both budget and initialization where applicable.

The existing loss averages records equally. The mixed measurement group thus
has 200/220 synthetic weight and 20/220 measured weight; mixed synthetic folds
have 198/219 synthetic and 21/219 measured weight. This is not a 50/50 source
balance. Equal update counts do not imply equal training computation.

## Run and resume

```bash
venv/bin/python -B -u -m validation.fitting.bank_mixed NEW_STUDY \
  --epochs 25 --workers 6

# Same fixed protocol and immutable worker source; completed fits are verified.
venv/bin/python -B -u -m validation.fitting.bank_mixed NEW_STUDY \
  --epochs 25 --workers 6 --resume

# Three complete-cohort plumbing checks, one fold per comparison:
venv/bin/python -B -u -m validation.fitting.bank_mixed NEW_CHECK \
  --check --epochs 1 --limit-folds 1 --workers 2
```

Choose a fresh name. `--prepare-only` freezes protocol/source without launching
workers. `--groups` can declare a subset of comparisons; normal use includes
all three. `--limit-folds` is permitted only with `--check`, and its results are
execution checks rather than the complete research study. Adjust workers to
available RAM: a 198-record fold uses substantially more memory than a
20-record fold. Cancellation terminates and joins owned worker processes.
No external simulator is discovered or launched.

## Freeze and scoring

Workers execute the captured source in `executed_source/`. They verify input
identities, prohibit excluded voltage-column reads, fit only admitted records,
and freeze a native parent checkpoint. Both excluded synthetic siblings use
identical fitted weights and preprocessing via separate input capsules.
Known times and radiation profiles can change between those capsules;
learned-state hashes must remain identical.

All declared predictions and training memberships verify before the parent
creates `prediction_barrier.json` and opens targets for evaluation. Original
voltage values and physical timestamps are preserved, without target-based
alignment, scaling or model selection. Full prediction support is required.

The canonical metric bundle retains full-record, completed-first-pulse and
first-response scores. First response keeps the completed pulse when available,
or uses exactly 200 ns from reference onset for incomplete recovery. Counts
and unavailable reasons remain explicit. Presentation metrics are NRMSE, R²,
peak-magnitude error, RMS-voltage error, signed onset lag and separately profiled
covered inference arithmetic. The runner leaves cost unavailable until the
cost adapter measures each frozen prediction; it never invents zero cost.

After the study completes, verify all parent/capsule links and profile inference:

```bash
venv/bin/python -B -m validation.fitting.bank_cost \
  --study COMPLETED_STUDY --verify-only
venv/bin/python -B -u -m validation.fitting.bank_cost COST_STUDY \
  --study COMPLETED_STUDY --workers 4
```

The separate cost study leaves the original accuracy export intact. Its enriched
`metrics.json` adds each prediction's verified receipt. Supported operations use
`torch.utils.flop_counter.FlopCounterMode`; existing native-solver arithmetic
estimates supplement that count. Saved-grid and common-grid voltage replays must
match bitwise. The presentation uses the common request of 4,096 times from
−0.2 to 1 µs. These covered inference-operation estimates are not elapsed time,
training cost, or an exhaustive count of every operation in the program.

Outputs:

- `bank_mixed.json`: frozen protocol, jobs, source hashes and completion status.
- `inputs.json`: saved record metadata, exact radiation profiles and identities.
- `groups/GROUP/folds/FOLD/model/`: trained checkpoint and native freeze.
- `groups/GROUP/folds/FOLD/predictions/CASE/`: per-case native inference capsule,
  frozen voltage/current arrays and post-freeze metrics.
- `prediction_barrier.json`, `metrics.json`, `metrics.csv`, `REPORT.md` and
  `result_manifest.json`: complete comparison results and integrity evidence.
- `jobs/GROUP/`: invocation specifications and retained worker logs.

The metrics JSON follows the canonical dataset/row/metric-bundle format.
`provenance.checkpoint_path` points to the per-case checkpoint for cost profiling.
`verify_study()` requires completed status and checks source, input, native
freeze, barrier, metric and target identities before consumers use the result.

These are low-budget experiments within an assumed simulator and a small
experimental cohort. Good synthetic scores do not establish real-device
accuracy or convergence. The 25-update bank study is not directly comparable
to teammates using different synthetic splits, scoring windows or budgets.

```bash
venv/bin/python -B -m unittest tests.test_bank_mixed -v
```
