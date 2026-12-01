"""Native-circuit demo commands. Load shortcuts with source ./commands.sh.

Historical simulator workflows remain in Git and saved study artifacts. The
active demo has no external simulator command, option or discovery step.
"""
from __future__ import annotations
import argparse
import math
import os
from pathlib import Path
import re
from experiments import load_ohms

PROJECT_ROOT = Path(__file__).resolve().parent



def positive_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def study_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("use a study name, not a path")
    return value


def finite_gain(value):
    try:
        gain = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("gain must be a finite number") from error
    if not math.isfinite(gain):
        raise argparse.ArgumentTypeError("gain must be a finite number")
    return gain


def positive_weight(value):
    weight = finite_gain(value)
    if weight <= 0:
        raise argparse.ArgumentTypeError("data weight must be positive and finite")
    return weight


def run_workflow(argv):
    # Help remains fast: import PyTorch and the workflow only when needed.
    from main import main as workflow_main
    return workflow_main(argv)


def _study_argument(parser):
    parser.add_argument("study", type=study_name, help="saved name under results/")


def _train_arguments(parser):
    _study_argument(parser)
    parser.add_argument("mode", choices=("full", "set", "smoke"),
                        help="full: all shots; set N: first N shots; smoke: quick all-shot check")
    parser.add_argument("count", nargs="?", type=positive_int,
                        help="required for set; N shots means N fresh LOOCV models")
    parser.add_argument("--load", type=load_ohms,
                        help="train within one known load group, e.g. 81.3 or 1M ohms")
    parser.add_argument("--data-dir", type=Path,
                        help="repository-local CSV folder, e.g. data (default: data/)")
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--max-folds", type=positive_int,
                        help="limit folds while retaining the selected training cohort")
    parser.add_argument("--hidden", type=positive_int, help="neurons per layer for this run")
    parser.add_argument("--depth", type=positive_int, help="hidden layers for this run")
    parser.add_argument("--target", choices=("voltage",),
                        help="current demo training target: measured circuit voltage")
    parser.add_argument("--data-weight", type=positive_weight,
                        help="positive multiplier on training data loss (default: saved setting or 1)")
    parser.add_argument("--circuit-mode", choices=("diode-node", "load-node", "report-node"),
                        help="measurement-node circuit assumption (default diode-node is provisional)")
    parser.add_argument("--setup", choices=("report-pcd",),
                        help="use reported circuit connections and independent PCD radiation input")
    parser.add_argument("--refine-current-init", action="store_true",
                        help="refine source scale using training voltages only")
    parser.add_argument("--learn-prompt-ratio", action="store_true",
                        help="fit a bounded prompt/delayed current ratio in this new run")
    parser.add_argument("--workers", type=positive_int, default=1,
                        help="train independent LOOCV folds in parallel")
    parser.add_argument("--resume", action="store_true", help="resume an identical saved run")


def _run_train(args):
    if args.mode == "set":
        if args.count is None or args.count < 2:
            raise ValueError("Use train STUDY set N with N >= 2 for whole-shot LOOCV")
        count = args.count
    else:
        if args.count is not None:
            raise ValueError("A shot count is only valid with set: train STUDY set N")
        # Explicitly select all eligible shots even if main.py has an edited
        # N_EXPERIMENTS default. This discovery reads known metadata only.
        from experiments import get_experiments
        # A resume without a new load keeps its saved cohort, including subsets.
        count = None if args.resume and args.load is None else len(
            get_experiments(load_ohm=args.load))
    argv = ["--study", args.study, "--stage", "run", "--profile",
            "smoke" if args.mode == "smoke" else "full"]
    if count is not None:
        argv.extend(["--n-experiments", str(count)])
    if args.load is not None:
        argv.extend(["--load", str(args.load)])
    for name in ("hidden", "depth"):
        value = getattr(args, name)
        if value is None and os.environ.get(f"PINN_{name.upper()}"):
            value = positive_int(os.environ[f"PINN_{name.upper()}"])
        if value is not None:
            argv.extend([f"--{name}", str(value)])
    for name in ("epochs", "max_folds", "target", "data_weight", "data_dir", "circuit_mode", "setup", "workers"):
        value = getattr(args, name)
        if value is not None and (name != "workers" or value != 1):
            argv.extend([f"--{name.replace('_', '-')}", str(value)])
    for name in ("resume", "refine_current_init", "learn_prompt_ratio"):
        if getattr(args, name):
            argv.append(f"--{name.replace('_', '-')}")
    return run_workflow(argv)


def _run_compare(args):
    return run_workflow(["--study", args.study, "--stage", "compare"])


def _neurons_arguments(parser):
    parser.add_argument("values", nargs="*", help="WIDTH [DEPTH], or reset")


def _run_neurons(args):
    # A Python child cannot change the environment of its parent terminal.
    # The neurons Bash function performs the actual session setting.
    values = args.values
    if values != ["reset"]:
        if len(values) > 2:
            raise ValueError("Use neurons WIDTH [DEPTH], neurons, or neurons reset")
        for value in values:
            positive_int(value)
    if not values:
        print("Current terminal: neurons per layer = " + os.environ.get("PINN_HIDDEN", "training_setup.py default")
              + "; hidden layers = " + os.environ.get("PINN_DEPTH", "training_setup.py default"))
    else:
        print("Run this in your WSL terminal after source ./commands.sh:")
        print("  neurons " + " ".join(values))
        print("A Python child process cannot change settings in its parent terminal.")
    return 0


def _synthesize_arguments(parser):
    _study_argument(parser)
    parser.add_argument("--count", type=positive_int, default=200, help="total simulated waveforms, balanced by load")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--points", type=positive_int, default=6001)
    parser.add_argument("--area-cm2", type=float, default=0.00031622776601683794)
    parser.add_argument("--workers", type=positive_int, default=8)
    parser.add_argument("--end-us", type=float, default=12.)
    parser.add_argument("--step-ns", type=float, default=.5)
    parser.add_argument("--cells", type=positive_int, default=80)


def _run_synthesize(args):
    from validation.physics.synthetic_data import run
    for value, label in ((args.area_cm2, "area"), (args.end_us, "end time"), (args.step_ns, "step")):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be positive and finite")
    output = run(args.study, count=args.count, seed=args.seed, points=args.points,
        area_cm2=args.area_cm2, workers=args.workers, end_us=args.end_us,
        step_ns=args.step_ns, cells=args.cells)
    print(f"Simulated data package: {output}")
    return 0


def _learnability_arguments(parser):
    _study_argument(parser)
    parser.add_argument("--scope", choices=("all", "single", "loocv", "curve"), default="all",
                        help="single-waveform check, synthetic LOOCV, learning curve, or all")
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--workers", type=positive_int, default=8)
    parser.add_argument("--shot", default="shot27276", help="predeclared single-waveform example")
    parser.add_argument("--pool", type=study_name, default="synthetic_smaj400a_200_20261101",
                        help="existing synthetic pool for the separate learning curve")
    parser.add_argument("--baseline-study", type=study_name, help="saved synthetic study for matched targets and budget comparison")


def _run_learnability(args):
    from validation.fitting.learnability import main as learnability_main
    argv = [args.study]
    for name in ("scope", "epochs", "workers", "shot", "pool"):
        argv.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
    if args.baseline_study:
        argv.extend(["--baseline-study", args.baseline_study])
    return learnability_main(argv)


def _webgui_arguments(parser):
    parser.add_argument("--port", type=positive_int, default=8765,
                        help="local browser workspace port (default 8765)")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser automatically")


def _run_webgui(args):
    from GUI.web_server import main as web_main
    argv = ["--port", str(args.port)]
    if args.no_open:
        argv.append("--no-open")
    return web_main(argv)


def _view_arguments(parser):
    _study_argument(parser)
    parser.add_argument("--no-open", action="store_true")


def _run_view(args):
    from radiation_pinn.pipeline import safe_output
    path = safe_output(PROJECT_ROOT / "results" / args.study / "viewer.html", PROJECT_ROOT)
    if not path.is_file():
        raise ValueError("No saved viewer; finish the native study/export first")
    print(f"Saved results GUI: {path}")
    if not args.no_open:
        from GUI.results_viewer import open_viewer
        open_viewer(path)
    return 0



def _dpm_arguments(parser):
    _study_argument(parser)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=positive_int, default=4)


def _run_dpm(args):
    from validation.physics.photocurrent_readout import run
    print(run(args.study, data_dir=args.data_dir, workers=args.workers, calibrate=False))
    return 0


COMMANDS = {
    "dpm": (_dpm_arguments, _run_dpm, "calculate fixed deterministic-physics responses"),
    "webgui": (_webgui_arguments, _run_webgui, "open the native-circuit training and comparison workspace"),
    "learnability": (_learnability_arguments, _run_learnability, "test PINN fitting on deterministic synthetic targets"),
    "synthesize": (_synthesize_arguments, _run_synthesize, "generate deterministic simulation data"),
    "train": (_train_arguments, _run_train, "train, freeze native-circuit predictions and compare voltage"),
    "compare": (_study_argument, _run_compare, "score an explicitly native study from frozen predictions"),
    "view": (_view_arguments, _run_view, "open an existing saved results page without changing it"),
    "neurons": (_neurons_arguments, _run_neurons, "inspect next-run architecture settings"),
}



def main(argv=None):
    parser = argparse.ArgumentParser(
        description="PINN shortcuts. In WSL, first run: source ./commands.sh",
        epilog="Examples: train demo full | train small set 3 | compare demo | "
               "view demo | neurons 64 3", allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (configure, handler, help_text) in COMMANDS.items():
        subparser = subparsers.add_parser(name, help=help_text, description=help_text,
                                         allow_abbrev=False)
        configure(subparser)
        subparser.set_defaults(handler=handler)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
