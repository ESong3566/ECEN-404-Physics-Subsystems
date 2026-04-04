from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import EngFormatter, MaxNLocator

from diodePINN_2 import i_hat, load_model, model
from experiment_config import EXPERIMENTS

USE_EXPORT_BLEND = False
ALPHA_BLEND = 0.1
SMOOTH_WINDOW = 21
ARBITRARY_SCALE = -0.005
# 27294 scale is -0.03
# 27290 scale is -0.0025

# 27271 scale is -1.5 and time offset is 3.2 microsecond
# 27291 scale is -0.005
TIME_OFFSET = 200e-9

def moving_average(x, window=11):
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(x, kernel, mode="same")


def main(shot="shot27294"):
    cfg = EXPERIMENTS[shot]

    df = pd.read_csv(cfg.csv_path)
    t = df[cfg.time_col].to_numpy(dtype=float)
    v = df[cfg.voltage_col].to_numpy(dtype=float)
    if cfg.invert_voltage:
        v = -v
    t_shift = t - np.min(t)
    t_export = t_shift + TIME_OFFSET

    t_t = torch.tensor(t_shift.reshape(-1, 1), dtype=torch.float32)
    bias_t = torch.full_like(t_t, float(cfg.bias))
    load_t = torch.full_like(t_t, float(cfg.load))
    dose_t = torch.full_like(t_t, float(cfg.dose_rate))
    expo_t = torch.full_like(t_t, float(cfg.exposure))

    diode_map = {
        "SMAJ400A": 0,
        "MMSZ5226BT1G": 1,
        "CSD01060": 2,
    }
    diode_oh = torch.zeros((t_t.shape[0], 3), dtype=torch.float32)
    diode_oh[:, diode_map[cfg.diode_key]] = 1.0

    load_model(f"diode_pinn_true_{shot}.pt", map_location="cpu")
    model.eval()

    with torch.enable_grad():
        i_model = i_hat(
            t_t,
            bias_t,
            load_t,
            dose_t,
            expo_t,
            diode_oh
        ).detach().cpu().numpy().reshape(-1)
    #with torch.no_grad():
    #    i_model = model.prompt_only_current(
    #        t_t,
    #        dose_t,
    #        expo_t,
    #        diode_oh
    #    ).cpu().numpy().reshape(-1)

    i_model = np.clip(i_model, -cfg.current_clip, cfg.current_clip)

    i_data = (v / cfg.load) * cfg.pulse_scale
    i_data_smooth = moving_average(i_data, window=SMOOTH_WINDOW)
    i_data_smooth = np.clip(i_data_smooth, -cfg.current_clip, cfg.current_clip)

    if USE_EXPORT_BLEND:
        i_final = (1.0 - ALPHA_BLEND) * i_model + ALPHA_BLEND * i_data_smooth
    else:
        i_final = ARBITRARY_SCALE * i_model

    out_path = Path("/mnt/c/Users/esong/Desktop/Xyce/pulse.txt")
    pd.DataFrame({"time_s": t_export, "current_A": i_final}).to_csv(
        out_path,
        sep=" ",
        index=False,
        header=False,
        float_format="%.9e",
    )

    fig, ax = plt.subplots()
    ax.plot(t_shift, i_model, label="True PINN Current", linewidth=2)
    ax.plot(t_shift, i_data_smooth, label="Data-Derived Current", alpha=0.7)
    ax.set_title(f"{shot}: True PINN Radiation Current Export")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Current (A)")
    ax.grid(True)
    ax.legend()
    ax.xaxis.set_major_formatter(EngFormatter(unit="s"))
    ax.yaxis.set_major_formatter(EngFormatter(unit="A"))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    plt.tight_layout()
    plt.savefig(f"/mnt/c/Users/esong/Desktop/Xyce/{shot}_derived_current_true_pinn.png", dpi=300)

    return out_path


if __name__ == "__main__":
    main()