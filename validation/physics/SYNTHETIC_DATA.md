# Synthetic waveform package

Generate a labeled dataset for learning the **assumed deterministic simulator**.
These waveforms are not additional experiments or verified SMAJ400A ground truth.
No measured diode or PCD samples are read or copied.

```bash
source ./commands.sh
synthesize NEW_SYNTHETIC --count 200 --workers 8
# Equivalent standalone command:
venv/bin/python -B -m validation.physics.synthetic_data NEW_SYNTHETIC --count 200 --workers 8
```

Use a fresh name. The output is `results/NEW_SYNTHETIC/`; share its
`synthetic_waveforms.zip`, which contains CSVs, an index, settings, numerical
checks and a short dataset card. No files are sent automatically. Original data
and saved experimental studies are unchanged.

## Design and calculation

| Item | Default |
|---|---|
| Count | 200 total; 100 at 81.3 Ω and 100 at 1 MΩ |
| Bias | Equal numbers at 0 and −5.25 V within each load |
| Incident radiation | Synthetic Gaussian, specified peak dose and FWHM; negligible tails truncated at ±3 FWHM |
| Conditions | Log-stratified dose and linearly stratified FWHM inside the shared per-load ranges at each bias |
| Carrier calculation | Existing nonlinear finite-volume ADE; 80 cells; fixed material constants |
| Collection area | Fixed 3.1623×10⁻⁴ cm²; unmeasured effective assumption, not fitted |
| Voltage | Existing native SMAJ400A circuit with corrected report-node wiring; no Xyce, added capacitor or cable model |
| Sampling | 6,001 common points from −0.2 to 12 µs; finer internal steps for the calculation |
| Time zero | Incident radiation peak, not an experimental response-derived alignment |
| Random seed | 1729, recorded with the full design |

Bias affects the circuit operating point and observed electrode; it does not
modify carrier collection. Existing diode capacitance/transit time/series
elements remain. The carrier current is still prescribed independently of its
generated voltage, and no coupled Poisson or thermal simulation is performed.

The earlier deterministic comparison used an **independently measured PCD input**.
This package uses a hypothetical Gaussian instead. Its shape and accuracy must
not inherit the recorded-PCD study's experimental NRMSE. Range selection uses
known metadata only, and bounds describe marginal ranges, not an established
joint experimental distribution.

## Files and use

- `index.csv`: case/family IDs, split, dose, FWHM, bias, load, area and CSV path.
- `waveforms/*.csv`: `time_s`, `voltage_v`, `source_current_a`, `radiation_dose_rate_rad_s`.
- `manifest.json`: complete constants, design, units and source/input-metadata hashes.
- `numerical_checks.json`: carrier conservation, circuit current balance and refinement results.
- `checksums.json`, `README.md`, `images/`: integrity record, dataset card and example/coverage plots.

Each family has the same dose/FWHM/bias simulated at **both loads**. The supplied
80/10/10 split for 200 waveforms keeps both siblings together. Keep `family_id`
together when resplitting; never split waveform samples randomly. All families
share one simulator, so even a good synthetic test score establishes simulator
approximation, not performance on independent radiation experiments.

Use the common −0.2 to 1 µs prompt window separately from the full 12 µs record;
otherwise long quiet tails can hide pulse errors. Synthetic pretraining and real
whole-shot LOOCV should be reported separately. If future synthetic assumptions
are learned from real voltage, perform that fitting within each training fold.

## Verification

The generator rejects nonfinite outputs, carrier-balance error above 10⁻⁴ and
circuit KCL residual above 10⁻⁸ A. Before releasing a ZIP it doubles ADE cells
and halves internal time steps at the selected dose extremes for both biases
and loads. Maximum voltage/current differences must remain within the declared
3% numerical tolerance. This is a discretization check, not experimental validation.

```bash
venv/bin/python -B -m unittest tests.test_synthetic_data -v
```
