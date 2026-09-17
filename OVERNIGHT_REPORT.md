# Overnight LOOCV work — in progress

The original source was preserved in local Git commit `2f3e18a`; no remote was added or pushed. The original folder was not a Git repository. Protected files were SHA-256 inventoried under `artifacts/audit/protected_before.json`.

Implemented: nonlinear ADE, whole-shot checkpoint/freeze path, training-only preprocessing and baseline, metrics/plots, PWL/Xyce confinement. The report audit found 21 SMAJ400A shots; private documents remained local and read-only.

Verified so far: `venv/bin/python -B -m unittest discover -s tests -v` passed 42 tests before final integration fixes. Real Windows Xyce 7.10.0 ran a synthetic zero-source infrastructure test under `artifacts/xyce_smoke/`; it is not scientific validation. Original loader shifted synthetic negative physical times to zero without a trigger; replaced.

Pending: rerun complete tests, smoke/full 21-fold experiments, final metrics/images, one frozen real-fold circuit comparison, final diff/protected-path audit and complete report. No scientific performance is claimed yet.

Integrated verification: all 60 tests passed (2.644 s test runtime), logged in `artifacts/audit/tests_pre_experiment.log`. All 21 known-input grids validated; largest contains 2,500,000 points. Prediction and baseline grids are bounded using time-only selection; full held-out records remain the evaluation unit.

The five-epoch smoke completed all 21 folds in 92.581 s, generating 22 PNGs under `images/smoke/`. Training-only diagnostics showed an incompatible area floor and polarity varying by bias. The original smoke artifacts are preserved. The exploratory full study now fits polarity groups and the effective-area lower bound from training responses separately in every fold; held-out scores do not choose settings. All 60 tests pass after this change, including calibrated sign/bounds leakage invariance.

The first calibrated 100-epoch training fold completed: final recorded data loss 12.7387, fixed-grid relative PDE RMS 0.60713, so neither training fit nor PDE convergence is established. The remaining full-study folds are running with the same fixed algorithm. A preliminary first-fold Xyce voltage comparison ran but will be rerun after final freeze.

Final privacy audit: all 107 inventoried protected files unchanged, no private reference tracked, all 38 CSVs accounted for (21 eligible SMAJ400A and 17 exclusions); see `artifacts/audit/final_data_privacy_audit.json`.
