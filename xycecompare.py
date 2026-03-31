import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, MaxNLocator
from pathlib import Path

from experiment_config import EXPERIMENTS

def main(shot="shot27294"):
    cfg = EXPERIMENTS[shot]

    sim_path = Path("/mnt/c/Users/esong/Desktop/Xyce") / f"{Path(cfg.xyce_circuit).name}.cir.prn"
    if not sim_path.exists():
        sim_path = Path("/mnt/c/Users/esong/Desktop/Xyce") / f"{shot}.cir.prn"

    sim = pd.read_csv(sim_path, sep=r"\s+", engine="python")
    sim["TIME"] = pd.to_numeric(sim["TIME"], errors="coerce")
    sim["V(TRIG)"] = pd.to_numeric(sim["V(TRIG)"], errors="coerce")
    sim = sim.dropna(subset=["TIME", "V(TRIG)"])

    t_sim = sim["TIME"].to_numpy()
    v_sim = sim["V(TRIG)"].to_numpy()

    exp = pd.read_csv(cfg.csv_path)
    t_exp = exp[cfg.time_col].to_numpy(dtype=float)
    v_exp = exp[cfg.voltage_col].to_numpy(dtype=float) * -1.0
    t_exp = t_exp - np.min(t_exp)

    v_exp_interp = np.interp(t_sim, t_exp, v_exp)

    mse = np.mean((v_sim - v_exp_interp) ** 2)
    rmse = np.sqrt(mse)

    print(f"{shot} MSE  = {mse:.6e}")
    print(f"{shot} RMSE = {rmse:.6e}")

    fig, ax = plt.subplots()
    ax.plot(t_exp, v_exp, label="Experiment", alpha=0.6)
    ax.plot(t_sim, v_sim, label="Simulation", linewidth=2)
    ax.set_title(f"{shot}: Experiment vs Simulation")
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