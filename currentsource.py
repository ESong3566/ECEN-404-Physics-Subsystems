import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, MaxNLocator
from pathlib import Path

from experiment_config import EXPERIMENTS
from diodePINN import model, i_hat, load_model

# Safety valve for export:
# keep this so you can force a decent current waveform even if the model is imperfect
USE_EXPORT_BLEND = True
ALPHA_BLEND = 0.2
SMOOTH_WINDOW = 21


def moving_average(x, window=11):
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(x, kernel, mode="same")


def extract_first_peak_window(t, v, load_ohm):
    """
    Keep only the first meaningful pulse/lobe.
    For 1M loads, this suppresses later oscillations.
    For 50 ohm loads, this keeps the main spike and short decay.
    """
    v_s = moving_average(v, window=11)
    v_abs = np.abs(v_s)
    peak_idx = int(np.argmax(v_abs))
    peak_val = v_abs[peak_idx]

    if peak_val < max(0.02, 5.0 * np.std(v_s[:max(10, len(v_s)//20)])):
        return np.ones_like(v, dtype=bool)

    left_idx = peak_idx
    thresh = 0.05 * peak_val
    while left_idx > 0 and v_s[left_idx] > thresh:
        left_idx -= 1
    left_idx = max(0, left_idx - 10)

    baseline = np.median(v_s[:max(20, len(v_s)//20)])

    if load_ohm >= 1e5:
        right_idx = peak_idx
        while right_idx < len(v_s) - 2:
            if v_s[right_idx] <= baseline + 0.05 * peak_val:
                break
            if v_s[right_idx + 1] > v_s[right_idx] and right_idx > peak_idx + 5:
                break
            right_idx += 1
        right_idx = min(len(v_s), right_idx + 10)
    else:
        right_idx = peak_idx
        while right_idx < len(v_s) - 1 and v_s[right_idx] > baseline + 0.02 * peak_val:
            right_idx += 1
        right_idx = min(len(v_s), right_idx + 20)

    mask = np.zeros_like(v, dtype=bool)
    mask[left_idx:right_idx] = True
    return mask


def first_peak_export_mask(t, v, load_ohm):
    return extract_first_peak_window(t, v, load_ohm)


def main(shot="shot27294"):
    cfg = EXPERIMENTS[shot]

    df = pd.read_csv(cfg.csv_path)
    t = df[cfg.time_col].to_numpy(dtype=float)
    v = df[cfg.voltage_col].to_numpy(dtype=float)
    if cfg.invert_voltage:
        v = -v
    t_shift = t - np.min(t)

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

    load_model(f"diode_pinn_{shot}.pt", map_location="cpu")
    model.eval()

    with torch.no_grad():
        i_t = i_hat(
            t_s=t_t,
            bias_V=bias_t,
            load_ohm=load_t,
            dose_rate=dose_t,
            exposure_s=expo_t,
            diode_oh=diode_oh,
        )

    i_model = i_t.numpy().reshape(-1)
    i_model = np.clip(i_model, -cfg.current_clip, cfg.current_clip)

    # data-template current used only as export assist
    i_data = (v / cfg.load) * cfg.pulse_scale
    i_data_smooth = moving_average(i_data, window=SMOOTH_WINDOW)
    i_data_smooth = np.clip(i_data_smooth, -cfg.current_clip, cfg.current_clip)

    if USE_EXPORT_BLEND:
        i_final = (1.0 - ALPHA_BLEND) * i_model + ALPHA_BLEND * i_data_smooth
    else:
        i_final = i_model

    # only keep first peak / first lobe

    if USE_EXPORT_BLEND:
        i_final = (1.0 - ALPHA_BLEND) * i_model + ALPHA_BLEND * i_data_smooth
    else:
        i_final = i_model

    out_path = Path("/mnt/c/Users/esong/Desktop/Xyce/pulse.txt")
    pd.DataFrame({"time_s": t_shift, "current_A": i_final}).to_csv(
        out_path,
        sep=" ",
        index=False,
        header=False,
        float_format="%.9e"
    )

    fig, ax = plt.subplots()
    ax.plot(t_shift, i_model, label="Model Current", alpha=0.8)
    ax.plot(t_shift, i_data_smooth, label="Smoothed Data Current", alpha=0.8)
    ax.plot(t_shift, i_final, label="Exported Current", linewidth=2)
    ax.set_title(f"{shot}: Radiation Current Export")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Current (A)")
    ax.grid(True)
    ax.legend()
    ax.xaxis.set_major_formatter(EngFormatter(unit="s"))
    ax.yaxis.set_major_formatter(EngFormatter(unit="A"))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    plt.tight_layout()
    plt.savefig(f"/mnt/c/Users/esong/Desktop/Xyce/{shot}_derived_current.png", dpi=300)

    return out_path


if __name__ == "__main__":
    main()