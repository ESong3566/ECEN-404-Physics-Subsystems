# Data audit and fixed experimental metadata

The manifest identifies **21 SMAJ400A shots**, exceeding the earlier expectation of 2-6. All 21 are included by default, using their known conditions; none was selected by diode-response quality. There are 38 CSV files in `data/`. The other 17 are explicitly listed in the manifest exclusions. The main cohort is one diode type with four bias/load strata, not a cross-diode transfer study.

## Provenance and privacy

`references/LM_Sept2021_DiodeStudyReportUpdated072522.pdf` supplies diode identity, dose rate, radiation FWHM, bias and corrected load. Figure shot identifiers were verified with offline local OCR; numeric caption facts were parsed locally. No source passage, private image or PDF was transmitted or added to Git. The table below contains experimental facts and implementation paraphrases. Local extraction scratch files remain under ignored `artifacts/private/`. A bundled English OCR model was downloaded; all report OCR ran locally.

The diode response column was never opened during cohort selection, trigger construction or this audit. CSV headers, `time1`, the independent detector columns `time2` and `PCD3_B`, and HDF textual acquisition metadata were read. `load_shots` reads headers only. `load_time_grid` explicitly requests only the configured time column.

## Eligibility and conditions

Dose rate is rad(Si)/s. The reported FWHM is used as an assumed rectangular radiation-source duration; this simplification does not reproduce the actual radiation pulse shape. Signed bias uses anode minus cathode voltage: a reported 5.25 V reverse bias becomes -5.25 V. Nominal 50 ohm load values use the report correction to 81.3 ohm. A 1 Mohm reported load remains 1,000,000 ohm. The manifest stores all units explicitly through field names.

| Shot | Dose rate | FWHM (ns) | Bias (V) | Load (ohm) | Independent trigger (us) | Report page/figure |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 27271 | 1.280e+10 | 39.9 | 0 | 1e+06 | -0.640119147 | 4/3 |
| 27272 | 1.280e+10 | 41.2 | 0 | 81.3 | -0.639938244 | 9/11 |
| 27273 | 1.250e+10 | 38.9 | -5.25 | 81.3 | -0.639037893 | 15/22 |
| 27274 | 1.190e+10 | 41.9 | -5.25 | 1e+06 | -0.642864614 | 14/19 |
| 27275 | 1.090e+10 | 43.7 | -5.25 | 81.3 | -0.636530292 | 16/23 |
| 27276 | 1.400e+10 | 39.7 | 0 | 81.3 | -0.636515688 | 9/12 |
| 27277 | 1.060e+10 | 41.1 | 0 | 81.3 | -0.641527107 | 10/13 |
| 27278 | 1.160e+10 | 45.3 | 0 | 81.3 | -0.640457732 | 10/14 |
| 27279 | 6.220e+10 | 41.6 | 0 | 81.3 | -0.634863375 | 11/16 |
| 27280 | 5.630e+10 | 44.4 | 0 | 1e+06 | -0.675107444 | 5/4 |
| 27281 | 6.250e+10 | 44.5 | 0 | 1e+06 | -0.674058530 | 6/6 |
| 27282 | 6.410e+10 | 42.9 | 0 | 1e+06 | -0.645111128 | 6/7 |
| 27283 | 8.110e+10 | 38.5 | 0 | 1e+06 | -0.628638545 | 7/8 |
| 27284 | 5.110e+10 | 43.9 | -5.25 | 81.3 | -0.674149335 | 16/24 |
| 27285 | 4.860e+10 | 41.3 | -5.25 | 1e+06 | -0.672652465 | 14/20 |
| 27286 | 4.740e+11 | 41.2 | 0 | 81.3 | -0.676290893 | 12/17 |
| 27287 | 6.250e+11 | 44.3 | 0 | 1e+06 | -0.676285079 | 7/9 |
| 27288 | 6.020e+11 | 41.1 | -5.25 | 81.3 | -0.639046364 | 17/25 |
| 27289 | 5.590e+11 | 41.2 | -5.25 | 1e+06 | -0.676605917 | 15/21 |
| 27306 | 1.150e+10 | 43.6 | 0 | 81.3 | -40.673260570 | 11/15 |
| 27307 | 5.090e+11 | 38.4 | 0 | 81.3 | -0.676937443 | 13/18 |

The cohort contains 6 zero-bias/1 Mohm shots, 8 zero-bias/81.3 ohm shots, 3 reverse-bias/1 Mohm shots and 4 reverse-bias/81.3 ohm shots. Holding out a whole shot remains the test unit. Repeated device identity and similar settings mean this is not evidence of independence across manufactured devices or of arbitrary-condition generalization.

Excluded CSVs: `data_27270.csv` has an identically zero `time1` column and no usable time axis. `data_27290.csv` through `data_27305.csv` are not identified as SMAJ400A in the report SMAJ400A sections; they are excluded from the selected within-diode study. Their waveforms were not screened to improve scores. Auxiliary HDF files are metadata sources; `.txt`, `.asc`, and conversion scripts are not independently counted as new shots.

## Response-independent time convention

For each eligible shot, fixed `trigger_s` is derived from the independent positive `PCD3_B` radiation detector, whose `time2` axis belongs to the same E3 WS4104 oscilloscope as the diode (Diode CH1, PCD3_B CH2). The HDF header records an external scope trigger. CSV zero is therefore not assumed to equal radiation onset.

The detector algorithm was fixed before any experimental diode response was read:

1. Jointly remove nonfinite detector time/value pairs, sort by detector time, and average duplicate detector times.
2. Set detector baseline to the median of the earliest `max(10, floor(0.1*N))` unique-time samples.
3. Find the positive detector maximum above this baseline. Set the threshold to 10% of its amplitude.
4. Find the last below-threshold detector sample before the maximum and linearly interpolate its next leading crossing.
5. Freeze that crossing in the manifest. The model time is `time1 - trigger_s`; its inverse is `model_time + trigger_s`.

The threshold is based on the independent radiation detector, never on the held-out diode voltage. It does not fit model amplitude, polarity, clipping, smoothing or circuit response. `shot27306` has a detector crossing approximately 40 us earlier than ordinary shots; this is retained and documented rather than corrected using its diode response.

Detector-to-diode propagation and cable delays have not been independently calibrated. Accordingly every shot has `trigger_verified=false` and peak-time error must be omitted or explicitly marked unavailable. Time-preserving overlays and amplitude/area metrics are still useful, subject to this timing limitation. No assertion that the detector crossing is the physical diode generation onset is made.

## Array handling and raw voltage

Negative times remain valid pre-trigger samples. The time-only loader filters nonfinite time values and returns sorted unique times independently of any response missingness. When training or evaluating responses, a single joint finite-value mask is applied to time and voltage, followed by one stable sort and consistent duplicate-time averaging. Degenerate axes fail with shot/path/column, input-length, finite-mask and distinct-time diagnostics. Negative start time alone cannot cause a failure.

`load_response` returns raw measured voltage. It does not invert polarity, subtract bias, normalize, smooth, clip or shift using the response. The manifest fixed polarity is +1, preserving the scope orientation used by the legacy SMAJ400A entry. This is an observation convention, not a verified radiation-current sign calibration. Any conversion of voltage to a current proxy must state its circuit assumptions; `V/load` alone is not an identified physical radiation source in a loaded nonlinear diode circuit. Circuit DC offsets and capacitance cannot be silently inferred from held-out data.

## Metadata uncertainties

- Shot 27271: the report caption lists 39.9 ns; legacy configuration listed 40.8 ns. The manifest uses the report value and records the conflict.
- Shots 27275 and 27284: the source notation omits the `E` before `+10`. The manifest interprets those numerical forms as 1.09e10 and 5.11e10 rad(Si)/s. This interpretation remains a metadata caveat.
- Radiation FWHM is an approximate rectangular-source duration, not a reconstructed radiation waveform.
- Raw measurement polarity/reference and the detector-to-diode delay still need independent circuit/instrument verification. No held-out voltage was used to settle either uncertainty.
- Extremely long acquisition windows coexist with nanosecond radiation pulses. Training/evaluation sampling must be fixed from known time inputs and conditions, and reported clearly; metrics over a mostly quiet window can conceal pulse error.

## Time-grid inventory

The table below is calculated using only `time1`. Times are raw instrument seconds before subtracting the frozen detector trigger.

| Shot | CSV rows | Distinct finite times | Raw start (s) | Raw end (s) |
| --- | ---: | ---: | ---: | ---: |
| 27271 | 6252 | 6252 | -4.00128e-06 | 9.9952e-07 |
| 27272 | 6252 | 6252 | -1.00032e-06 | 4.00048e-06 |
| 27273 | 2500 | 2500 | -8e-07 | 1.996e-07 |
| 27274 | 2500 | 2500 | -8e-07 | 1.996e-07 |
| 27275 | 100000 | 100000 | -0.0001 | 0.00089999 |
| 27276 | 2502 | 2502 | -1.5012e-06 | 3.5008e-06 |
| 27277 | 2500000 | 2500000 | -0.0001 | 0.0008999996 |
| 27278 | 50002 | 50002 | -1.00004e-05 | 9.000159e-05 |
| 27279 | 250000 | 250000 | -1e-05 | 8.99996e-05 |
| 27280 | 250000 | 250000 | -1e-05 | 8.99996e-05 |
| 27281 | 250002 | 250002 | -5.00004e-05 | 0.0004500016 |
| 27282 | 500000 | 500000 | -0.0002 | 0.001799996 |
| 27283 | 500000 | 500000 | -0.0005 | 0.00449999 |
| 27284 | 25000 | 25000 | -1e-06 | 8.9996e-06 |
| 27285 | 500002 | 500002 | -0.0001000004 | 0.0009000016 |
| 27286 | 250000 | 250000 | -1e-05 | 8.99996e-05 |
| 27287 | 625002 | 625002 | -0.0005000016 | 0.004500006 |
| 27288 | 25000 | 25000 | -1e-06 | 8.9996e-06 |
| 27289 | 62502 | 62502 | -5.00016e-06 | 4.500064e-05 |
| 27306 | 250000 | 250000 | -5e-05 | 4.99996e-05 |
| 27307 | 250000 | 250000 | -1e-05 | 8.99996e-05 |

## Verification

Run the data tests with `venv/bin/python -B -m unittest discover -s tests -p test_data.py -v`. They use synthetic CSVs only and verify response-value and response-NaN isolation, explicit time-only column reads, negative-time preservation, reversible trigger offsets, joint finite masks/sorting/deduplication, raw voltage preservation, contextual failures and configuration-driven shot discovery. The full pipeline separately enforces that held-out responses open only after predictions/checkpoints are frozen.

## Deterministic grid reduction for resource bounds

Some records contain 2.5 million timestamps. `select_time_indices` reduces stored training templates to at most 2,048 points per shot and prediction grids to at most 4,096 points, using only known physical times and radiation exposure. Half the budget spans the full record uniformly in original sample index; one quarter spans physical time from -exposure to 5*exposure; the remainder spans a logarithmic positive tail from exposure to the end. Original support endpoints are always retained. Nearest recorded timestamps are chosen and duplicate selections removed, so the actual count can be smaller. No response-dependent sampling or pulse detection is involved.

Frozen reduced-grid predictions are linearly interpolated onto all original jointly finite held-out samples for full-shot evaluation. This bounds checkpoint and prediction costs while keeping the entire acquisition support. It is an approximation: time structure finer than the selected knots cannot be recovered by interpolation. Full-shot metrics can also dilute pulse errors in long quiet records; the separate fixed event-window metrics address that limitation without selecting a window from the held-out response. Changing any response values cannot change the selected prediction indices.
