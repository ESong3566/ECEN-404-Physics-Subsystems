import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, MaxNLocator
from pathlib import Path

from experiment_config import EXPERIMENTS

bruteforce = "BruteForceResults/export_modeled_segment_waveform.csv"
subsystemmodel = "/mnt/c/Users/esong/Desktop/Xyce"

BRUTE_FORCE_CSV = Path(bruteforce)


def _load_simulation(cfg, shot: str):
    sim_path = Path(subsystemmodel) / f"{Path(cfg.xyce_circuit).name}.cir.prn"
    if not sim_path.exists():
        sim_path = Path(subsystemmodel) / f"{shot}.cir.prn"

    sim = pd.read_csv(sim_path, sep=r"\s+", engine="python")
    sim["TIME"] = pd.to_numeric(sim["TIME"], errors="coerce")
    sim["V(TRIG)"] = pd.to_numeric(sim["V(TRIG)"], errors="coerce")
    sim = sim.dropna(subset=["TIME", "V(TRIG)"])

    t_sim = sim["TIME"].to_numpy(dtype=float)
    v_sim = sim["V(TRIG)"].to_numpy(dtype=float)
    return t_sim, v_sim


def _load_experiment(cfg):
    exp = pd.read_csv(cfg.csv_path)
    t_exp = exp[cfg.time_col].to_numpy(dtype=float)
    v_exp = exp[cfg.voltage_col].to_numpy(dtype=float)

    if cfg.invert_voltage:
        v_exp = -v_exp

    t_exp = t_exp - np.min(t_exp)
    return t_exp, v_exp


def _load_bruteforce_csv(path: Path):
    if not path.exists():
        print(f"Brute-force CSV not found: {path}")
        return None, None

    bf = pd.read_csv(path)

    # Prefer time already aligned after t0 if available
    if "time_ns_after_NEWt0" in bf.columns:
        t_bf = pd.to_numeric(bf["time_ns_after_NEWt0"], errors="coerce").to_numpy(dtype=float) * 1e-9
    elif "time_s_abs" in bf.columns:
        t_bf = pd.to_numeric(bf["time_s_abs"], errors="coerce").to_numpy(dtype=float)
        t_bf = t_bf - np.nanmin(t_bf)
    else:
        raise ValueError(
            f"Could not find a valid time column in {path}. "
            "Expected 'time_ns_after_NEWt0' or 'time_s_abs'."
        )

    if "V_model" not in bf.columns:
        raise ValueError(
            f"Could not find 'V_model' column in {path}."
        )

    v_bf = pd.to_numeric(bf["V_model"], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(t_bf) & np.isfinite(v_bf)
    t_bf = t_bf[valid]
    v_bf = v_bf[valid]
    v_bf = -v_bf

    return t_bf, v_bf


def _compute_error_against_experiment(t_ref, v_ref, t_model, v_model, name):
    v_ref_interp = np.interp(t_model, t_ref, v_ref)
    mse = np.mean((v_model - v_ref_interp) ** 2)
    rmse = np.sqrt(mse)
    print(f"{name} MSE  = {mse:.6e}")
    print(f"{name} RMSE = {rmse:.6e}")
    return mse, rmse


def main(shot="shot27294"):
    cfg = EXPERIMENTS[shot]

    t_sim, v_sim = _load_simulation(cfg, shot)
    t_exp, v_exp = _load_experiment(cfg)
    t_bf, v_bf = _load_bruteforce_csv(BRUTE_FORCE_CSV)

    # Metrics
    _compute_error_against_experiment(t_exp, v_exp, t_sim, v_sim, f"{shot} Xyce")

    if t_bf is not None and v_bf is not None and len(t_bf) > 1:
        _compute_error_against_experiment(t_exp, v_exp, t_bf, v_bf, f"{shot} BruteForce")

    # Plot
    fig, ax = plt.subplots()

    ax.plot(t_exp, v_exp, label="Experiment", alpha=0.65, linewidth=2)
    ax.plot(t_sim, v_sim, label="Xyce Simulation", linewidth=2)

    if t_bf is not None and v_bf is not None and len(t_bf) > 1:
        ax.plot(t_bf, v_bf, label="BruteForce Validation", linewidth=2, linestyle="--")

    ax.set_title(f"{shot}: Experiment vs Xyce vs BruteForce")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Voltage (V)")
    ax.legend()
    ax.grid(True)

    ax.xaxis.set_major_formatter(EngFormatter(unit="s"))
    ax.yaxis.set_major_formatter(EngFormatter(unit="V"))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))

    plt.tight_layout()
    plt.savefig(f"{shot}_overlay.png", dpi=300)
    plt.close()

    print(f"Saved plot: {shot}_overlay.png")


if __name__ == "__main__":
    main()