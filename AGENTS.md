# Repository Instructions for Codex

Read `PROJECT_SCOPE.md` completely before making changes. It defines the scientific goal, whole-trial LOOCV protocol, leakage rules, nonlinear ADE expectations, time convention, evaluation requirements, and required deliverables.

## Authority

You may reorganize, rewrite, create, or delete any project code or documentation when doing so improves correctness, reproducibility, or maintainability, subject to the protected paths and privacy rules below. Preserve user work with Git and do not push changes to a remote.

## Protected read-only paths

Never modify, delete, rename, move, reformat, or write generated output into:

- `BruteForceResults/`
- `data/`
- `oldPINN/`
- `unused/`
- `venv/`
- `references/`

Reading `data/` and `references/` is allowed. Generated artifacts belong in locations such as `runs/`, `artifacts/`, or `results/`.

## Private references

Files under `references/` are private, local, read-only academic source material. Never upload, publish, push, paste, or transmit those files or their contents to an external service. Do not add them to Git. Local documentation may name a reference file and briefly paraphrase the implementation decision it informed, but must not reproduce large passages.

## Validation rules

- The test unit is one complete experimental shot, not randomly selected waveform samples.
- Fit every learned preprocessing transform on the training folds only.
- Do not use the held-out response for time alignment, scaling, polarity selection, smoothing choices, clipping, early stopping, hyperparameter selection, model selection, prediction, or PWL export.
- Known held-out conditions and its requested time grid are valid model inputs.
- Open the held-out response only after the fold prediction is frozen, for scoring and plotting.
- Negative timestamps are valid pre-trigger samples and must not cause alignment failure.
- Keep the main LOOCV study within one diode type. Label cross-diode tests separately.
- Report negative results honestly; a correct pipeline is valuable even if a simple baseline wins.

## Environment

Xyce may be unavailable inside WSL. Training, tests, prediction, evaluation, and PWL export must work without it. Keep Xyce execution optional and never fabricate simulation results.

The Xyce executable may remain outside the repository in its existing Windows installation. It may be executed when accessible, but must never be copied, edited, or treated as project-owned. Store circuit files and permitted model libraries under `netlists/`, and store generated PWL files, logs, and simulation outputs under a repository-local fold directory. Remove user-specific desktop paths from code. Resolve the executable through a CLI option, `XYCE_EXE`, or safe discovery, and fail clearly when it is unavailable.

## Completion

Before ending a substantial autonomous run, create or update `OVERNIGHT_REPORT.md` with verified run commands, tests and results, files changed, assumptions, failures, Xyce status, output paths, and next steps. Leave no background jobs running.

## References

Within the references, you may spot traces of the next steps being to "generalize the model". This is no longer the approach since data is too weak for a full generalization. Ignore these and replace them with the end goal of doing LOOCV.

## Images

I want to be able to see the images of the newly created PINN's output compared to the measured data so I can get a visual on how well the model did. put this in an `\images` folder.