# SMAJ400A radiation-diode whole-shot LOOCV

Read `PROJECT_SCOPE.md`, `docs/DATA_AUDIT.md`, `docs/PHYSICS.md`, and `OVERNIGHT_REPORT.md` for the scientific scope and verified results. This is a sparse-data proof of method, not a validated general diode model.

The active implementation is `radiation_pinn/`. It trains a fresh nonlinear ADE PINN per held-out shot, saves all training-only preprocessing and requested time inputs, freezes predictions and PWL/circuit inputs, and only then opens that fold's measured response for evaluation. All 21 report-identified SMAJ400A shots are listed in `configs/shots.json`.

Use the existing environment read-only, from the repository root in WSL:

```bash
venv/bin/python -B -m radiation_pinn check
venv/bin/python -B -m unittest discover -s tests -v
venv/bin/python -B -m radiation_pinn run --config configs/smoke.json --study smoke --skip-xyce
venv/bin/python -B -m radiation_pinn run --config configs/full.json --study full --skip-xyce
venv/bin/python -B -m radiation_pinn run --config configs/full.json --study full --fold shot27271 --resume --skip-xyce
venv/bin/python -B -m radiation_pinn export --checkpoint runs/full/shot27271/checkpoint.pt --output artifacts/exports/full/shot27271/pulse.txt
venv/bin/python -B -m radiation_pinn xyce --fold runs/full/shot27271
venv/bin/python -B -m radiation_pinn evaluate --study full
```

Use a new study name for a new experiment. `--resume` requires identical run settings, training inputs, preprocessing, and training source. No held-out score chooses epochs or a model. `full` is a bounded 100-epoch study, not a convergence claim.

Outputs are in `runs/<study>/<shot>/`, with aggregate `summary.json` and `fold_metrics.csv` in the study directory. Comparison PNGs are in `images/<study>/`. The current target is `(voltage - training-fitted DC reference) / load`, a **load-current proxy**; it is not direct measurement of the parallel source. Xyce voltage comparison is separate and optional.

To create a separate environment without modifying protected `venv/`:

```bash
python3 -m venv .venv-loocv
.venv-loocv/bin/python -m pip install -r requirements.txt
.venv-loocv/bin/python -B -m radiation_pinn check
```

The fresh install instructions are provided for reproducibility; installation was not needed or executed in the audited existing environment. Xyce may be absent: all training, tests, export and Python evaluation work without it. See `docs/XYCE.md`.
