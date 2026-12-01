"""Run training -> frozen native-circuit prediction -> comparison.

Edit the defaults below. Use --stage to restart a stage while debugging.
The eight root Python files describe the sequence; radiation_pinn holds the math.
"""
from __future__ import annotations
import json

# ----------------------- EDIT YOUR RUN HERE -----------------------
# These are defaults for a NEW run. Command-line options override them.
# Existing export/compare stages reload the saved study's training settings.
STUDY_NAME = "debug"       # Save under results/debug; use a new name for a new study
PROFILE = "smoke"          # 5 epochs; full uses 100; new studies fit circuit voltage
N_EXPERIMENTS = None       # None = all eligible shots (currently 21); N-1 train per fold
MAX_FOLDS = None           # None = every fold; 1 = one test fold, same training pool
# -----------------------------------------------------------------


def main(argv=None):
    from radiation_pinn.workflow import arguments, prepare_study, check_study
    args = arguments(argv, defaults={
        "study": STUDY_NAME, "profile": PROFILE, "n_experiments": N_EXPERIMENTS,
        "max_folds": MAX_FOLDS,
    })
    try:
        study = prepare_study(args)
        if args.stage == "check":
            print(json.dumps(check_study(study), indent=2))
            return 0

        # 1. Fit each new model on N-1 complete shots. Save the prediction before
        # opening the remaining shot's measured voltage.
        if args.stage in ("run", "train"):
            from train import train_study
            folds = train_study(study.directory, study.shots, study.config,
                                fold_ids=study.fold_ids, resume=args.resume, workers=args.workers)
        else:
            folds = [study.directory / "folds" / sid for sid in study.fold_ids]
        if args.stage == "train":
            print(f"Training saved: {study.directory}; next use --stage export")
            return 0

        # 2. Verify checkpoint inference and freeze native current/voltage arrays.
        if args.stage in ("run", "export"):
            from radiation_pinn.pipeline import freeze_native_prediction
            for fold in folds:
                freeze_native_prediction(fold)
        if args.stage == "export":
            print(f"Predictions frozen: {study.directory}; next use --stage compare")
            return 0
        # 3. Verify every requested freeze before opening excluded responses.
        from radiation_pinn.native_reporting import compare_study
        summary = compare_study(
            study.directory, study.shots, images_dir=study.images)
        print(json.dumps({
            "results": str(study.directory), "images": str(study.images),
            "validation_error": summary["validation_error"],
            "coverage": summary["coverage"],
        }, indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"Workflow stopped: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
