import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, MaxNLocator
from pathlib import Path

from experiment_config import EXPERIMENTS

subsystemmodel = Path("/mnt/c/Users/esong/Desktop/Xyce")


def _load_simulation(shot: str):
    sim_path = subsystemmodel / f"{shot}.cir.prn"
    if not sim_path.exists():
        sim_path = subsystemmodel / f"{shot}.prn"

    if not sim_path.exists():
        raise FileNotFoundError(f"Simulation PRN not found: {sim_path}")

    sim = pd.read_csv(sim_path, sep=r"\s+", engine="python")
    sim["TIME"] = pd.to_numeric(sim["TIME"], errors="coerce")
    sim["V(TRIG)"] = pd.to_numeric(sim["V(TRIG)"], errors="coerce")
    sim = sim.dropna(subset=["TIME", "V(TRIG)"])

    t_sim = sim["TIME"].to_numpy(dtype=float)
    v_sim = sim["V(TRIG)"].to_numpy(dtype=float)
    return t_sim, v_sim


def _load_bruteforce_prn(shot: str):
    bf_path = subsystemmodel / f"{shot}bf.cir.prn"
    if not bf_path.exists():
        bf_path = subsystemmodel / f"{shot}bf.prn"

    if not bf_path.exists():
        print(f"Brute-force PRN not found: {bf_path}")
        return None, None

    bf = pd.read_csv(bf_path, sep=r"\s+", engine="python")
    bf["TIME"] = pd.to_numeric(bf["TIME"], errors="coerce")
    bf["V(TRIG)"] = pd.to_numeric(bf["V(TRIG)"], errors="coerce")
    bf = bf.dropna(subset=["TIME", "V(TRIG)"])

    t_bf = bf["TIME"].to_numpy(dtype=float)
    v_bf = bf["V(TRIG)"].to_numpy(dtype=float)
    return t_bf, v_bf


def _load_experiment(cfg):
    exp = pd.read_csv(cfg.csv_path)
    t_exp = exp[cfg.time_col].to_numpy(dtype=float)
    v_exp = exp[cfg.voltage_col].to_numpy(dtype=float)

    if cfg.invert_voltage:
        v_exp = -v_exp

    t_exp = t_exp - np.min(t_exp)
    return t_exp, v_exp


def _compute_error_against_experiment(t_ref, v_ref, t_model, v_model, name):
    v_ref_interp = np.interp(t_model, t_ref, v_ref)
    mse = np.mean((v_model - v_ref_interp) ** 2)
    rmse = np.sqrt(mse)
    print(f"{name} MSE  = {mse:.6e}")
    print(f"{name} RMSE = {rmse:.6e}")
    return mse, rmse


def main(shot="shot27294"):
    cfg = EXPERIMENTS[shot]

    t_sim, v_sim = _load_simulation(shot)
    t_exp, v_exp = _load_experiment(cfg)
    # t_bf, v_bf = _load_bruteforce_prn(shot)

    _compute_error_against_experiment(t_exp, v_exp, t_sim, v_sim, f"{shot} Xyce")

    #if t_bf is not None and v_bf is not None and len(t_bf) > 1:
    #    _compute_error_against_experiment(t_exp, v_exp, t_bf, v_bf, f"{shot} BruteForce")

    fig, ax = plt.subplots()

    ax.plot(t_exp, v_exp, label="Experiment", alpha=0.65, linewidth=2)
    ax.plot(t_sim, v_sim, label="PINN/Xyce Simulation", linewidth=2)

    #if t_bf is not None and v_bf is not None and len(t_bf) > 1:
    #    ax.plot(t_bf, v_bf, label="BruteForce", linewidth=2, linestyle="--")

    ax.set_title(f"{shot}")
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