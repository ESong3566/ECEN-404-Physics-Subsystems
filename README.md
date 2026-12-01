# ECEN 404 Physics Subsystems

The final physics-informed neural network (PINN), deterministic physics model
(DPM), and local training GUI for the radiation-diode capstone project.
Both models use the internal Python circuit; no external circuit simulator is
required by this branch.

## Branches

- **PINN/DPM** (default): final PINN, DPM and training GUI.
- **403-Subsystem**: unchanged original `main` snapshot, commit
  `72aeb92aa9b1a2b2788364ab8dce3748bef7fa92`.
- **Failed-404-PINN**: unchanged former `LOOCV_PINN`, commit
  `7b7bb853a216c217f193ddd46a787161565fd7c2`.

The historical branches retain their original code and documentation. Their
dependencies and simulator requirements differ from this final branch.

## Start the GUI (WSL/Linux)

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
# Place your separately supplied experimental CSVs in data/.
venv/bin/python -B commands.py webgui
```

Open **http://127.0.0.1:8765/**. Choose neurons, layers and updates, then run all
21 folds. Each model trains on 20 complete shots and predicts the excluded one.
Progress, six result columns, saved runs, CSV export and run removal are available.
The quick 4-neuron / 1-layer / 1-update settings demonstrate execution.
Leave the terminal open; Ctrl+C stops the server and its owned jobs.

MFLOP profiling starts after training finishes and reads the frozen models in a
separate worker; it may continue after all 21 folds have completed. Missing cost
values stay unavailable until verified receipts are available. Removing a completed
run hides it from the picker without deleting its saved study. To restore it,
stop the server and remove its name from
`results/_checks/gui_preferences/hidden_runs.json`, then restart the server.

If a browser does not open automatically, run
`venv/bin/python -B commands.py webgui --no-open` and open the
address manually. No data, private reference documents, environment, or trained
checkpoints are included in this repository. Measured-data runs require the
separately supplied CSVs and the metadata in `experimental_setup/experiments.csv`.

## Run the models

```bash
# Measured PINN: train, freeze predictions, then score the excluded responses.
venv/bin/python -B commands.py train NEW_PINN full --setup report-pcd \
  --refine-current-init --epochs 1000 --hidden 8 --depth 8 --workers 4 --data-dir data

# Fixed DPM: no neural training; calculate responses at the measured conditions.
venv/bin/python -B commands.py dpm NEW_DPM --data-dir data --workers 4

# Generate 200 synthetic DPM records (100 paired conditions at two loads).
venv/bin/python -B commands.py synthesize NEW_DPM_BANK --count 200 --workers 4

# PINN on 21 condition-matched DPM responses.
venv/bin/python -B commands.py learnability NEW_MATCHED --scope loocv --epochs 1000 --workers 4

# Synthetic-only and mixed measured/synthetic validation with the generated bank.
venv/bin/python -B -m validation.fitting.bank_mixed NEW_BANK_COMPARISON \
  --pool NEW_DPM_BANK --epochs 25 --workers 4
```

Use fresh study names. Outputs stay under `results/<study>/`. The fixed-DPM
command preserves its original calculation and report convention; the final
six-metric tables below use the separately declared first-response window.
See [the model/evaluation guide](docs/MODELS.md),
[synthetic-data protocol](validation/physics/SYNTHETIC_DATA.md), and
[mixed-training protocol](validation/fitting/BANK_MIXED.md).

## Saved final results

[Six experiment tables and figures](results/final_project_record_20261201/README.md)
retain their original values and provenance. Mean first-response NRMSE is
26.82% for PINN versus measurements, 50.19% for DPM versus measurements, and
10.40% for PINN versus the 21 matched DPM targets. The separate 200-record
experiments used 25 updates, not 1,000. Synthetic accuracy is not experimental
accuracy. The snapshot is evidence from prior completed runs, not automatically
recreated by the short GUI demonstration.

## Code map

| Path | Purpose |
|---|---|
| `PINN/` | Neural carrier field, governing ADE and radiation input |
| `radiation_pinn/` | Training, internal circuit, freeze verification, metrics and cost accounting |
| `validation/physics/` | Deterministic solver, fixed DPM workflow and synthetic generation |
| `validation/fitting/` | PINN training on DPM data and combined datasets |
| `GUI/` | Local training controls and post-freeze score presentation |
| `experimental_setup/` | Experiment metadata and permitted diode circuit library |
| `tests/` | Focused implementation, leakage, metric and numerical checks |

```bash
venv/bin/python -B -m unittest discover -s tests -v
```
