# Validation metrics

Whole-shot LOOCV excludes one entire experimental response. All learned
normalization and parameters use training responses only. Frozen predictions
are scored without fitting alignment, gain, sign or offset to the held-out data.

The first-response interval comes from the reference alone after prediction
freeze. A numerical detector finds a noise-qualified leading excursion and
sustained recovery. Detection-only smoothing does not change scored voltages.
Only incomplete recovery permits [reference onset, reference onset + 200 ns];
both reference and prediction must cover that whole interval. Missing onset,
insufficient support, unresolved sampling and zero denominators remain missing.

| Metric | Definition |
|---|---|
| NRMSE (%) | 100 × RMSE(prediction − reference) / reference voltage range |
| R² | 1 − sum squared residual / sum squared deviation of reference from its mean |
| Peak error (%) | 100 × absolute difference between maximum absolute voltages / reference maximum absolute voltage |
| RMS error (%) | 100 × absolute difference between RMS voltages / reference RMS voltage |
| Onset lag (ns) | Predicted onset minus reference onset, converted to ns |
| MFLOP/prediction | Covered inference arithmetic; see [cost policy](COMPUTATIONAL_COST.md) |

The first four metrics use the declared first-response interval and original
absolute voltages. Means give each evaluated record equal weight. Onset lag has
a separate noise-qualified 10% excursion detector; positive means later.
Trigger calibration is unverified. Invalid values are unavailable, never zero.

Code: [first-pulse detector](../radiation_pinn/first_pulse.py),
[first-response scoring](../radiation_pinn/pulse_scoring.py), and
[shared score bundles](../GUI/comparison_metrics.py).
