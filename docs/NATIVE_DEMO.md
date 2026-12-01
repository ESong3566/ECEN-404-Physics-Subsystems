# Internal-circuit workflow

This branch trains, predicts, freezes and scores using the differentiable
internal Python circuit. No external simulator installation is required.

```bash
venv/bin/python -B commands.py train NEW_PINN full --setup report-pcd \
  --refine-current-init --epochs 1000 --hidden 8 --depth 8 --workers 4 --data-dir data
venv/bin/python -B commands.py view NEW_PINN
venv/bin/python -B commands.py webgui
```

Training holds out entire shots, freezes the checkpoint, predicted current and
voltage and circuit identity before opening the excluded voltage, then scores
and writes results under `results/NEW_PINN/`. `view` opens an existing report;
`compare` explicitly writes a new native report for the saved study. Use fresh
study names when settings or source change. Original raw inputs are read-only.

The GUI exposes neurons, hidden layers, update count, progress and all 21 rows.
Its quick settings are an execution demonstration, not the 1,000-update research
result. MFLOP profiling follows training. See [models](MODELS.md),
[metric definitions](VALIDATION_METRICS.md) and [cost scope](COMPUTATIONAL_COST.md).
