import sys
import pandas as pd
import numpy as np
import torch

from experiment_config import EXPERIMENTS
from diodePINN import model, i_hat, predict_parts, save_model

DEVICE = torch.device("cpu")

EPOCHS = 800
LR = 1e-3
PRINT_EVERY = 25

# Total loss = data + alpha * physics
ALPHA_PHYSICS = 0.5
BETA_ZERO = 1.0
BETA_PRE = 1.0
BETA_CORR = 1.0

DIODE_MAP = {
    "SMAJ400A": 0,
    "MMSZ5226BT1G": 1,
    "CSD01060": 2,
}


def moving_average(x, window=11):
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(x, kernel, mode="same")


def extract_first_peak_window(t, v, load_ohm):
    """
    Keep only the first meaningful pulse/lobe.
    For 1M loads, suppress later oscillations.
    For 50 ohm loads, keep the main spike and short decay.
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


def build_dataset(cfg):
    df = pd.read_csv(cfg.csv_path)

    t = df[cfg.time_col].to_numpy(dtype=float)
    v = df[cfg.voltage_col].to_numpy(dtype=float)
    if cfg.invert_voltage:
        v = -v

    t_shift = t - np.min(t)

    # first-peak-only training window
    peak_mask = extract_first_peak_window(t_shift, v, cfg.load)
    t_shift = t_shift[peak_mask]
    v = v[peak_mask]

    # re-shift so kept window starts at 0
    t_shift = t_shift - np.min(t_shift)

    # approximate source target for pretraining
    i_target = (v / cfg.load) * cfg.pulse_scale

    t_t = torch.tensor(t_shift.reshape(-1, 1), dtype=torch.float32, device=DEVICE)
    i_target_t = torch.tensor(i_target.reshape(-1, 1), dtype=torch.float32, device=DEVICE)

    bias_t = torch.full_like(t_t, float(cfg.bias))
    load_t = torch.full_like(t_t, float(cfg.load))
    dose_t = torch.full_like(t_t, float(cfg.dose_rate))
    expo_t = torch.full_like(t_t, float(cfg.exposure))

    diode_oh = torch.zeros((t_t.shape[0], 3), dtype=torch.float32, device=DEVICE)
    diode_oh[:, DIODE_MAP[cfg.diode_key]] = 1.0

    return {
        "t_t": t_t,
        "i_target_t": i_target_t,
        "bias_t": bias_t,
        "load_t": load_t,
        "dose_t": dose_t,
        "expo_t": expo_t,
        "diode_oh": diode_oh,
    }


def weighted_peak_mse(i_pred, i_target):
    i_pred_mA = i_pred * 1e3
    i_target_mA = i_target * 1e3

    # aggressively weight the peak region
    weights = 1.0 + 200.0 * torch.abs(i_target_mA)
    return torch.mean(weights * (i_pred_mA - i_target_mA) ** 2)


def train(shot="shot27294"):
    cfg = EXPERIMENTS[shot]
    data = build_dataset(cfg)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        parts = predict_parts(
            t_s=data["t_t"],
            bias_V=data["bias_t"],
            load_ohm=data["load_t"],
            dose_rate=data["dose_t"],
            exposure_s=data["expo_t"],
            diode_oh=data["diode_oh"],
        )
        i_pred = parts["total"]

        loss_data = weighted_peak_mse(i_pred, data["i_target_t"])

        # physics penalty 1: no radiation -> near-zero radiation current
        zero_dose = torch.zeros_like(data["dose_t"])
        zero_expo = torch.zeros_like(data["expo_t"])

        i_zero = i_hat(
            t_s=data["t_t"],
            bias_V=data["bias_t"],
            load_ohm=data["load_t"],
            dose_rate=zero_dose,
            exposure_s=zero_expo,
            diode_oh=data["diode_oh"],
        )
        loss_zero = torch.mean((i_zero * 1e3) ** 2)

        # physics penalty 2: before prompt pulse -> near-zero current
        with torch.no_grad():
            delay_est = torch.median(model.pulse_delay).item()

        pre_mask = data["t_t"][:, 0] < max(delay_est - 2e-9, 0.0)
        if torch.any(pre_mask):
            loss_prepulse = torch.mean((i_pred[pre_mask] * 1e3) ** 2)
        else:
            loss_prepulse = torch.tensor(0.0, dtype=torch.float32, device=DEVICE)

        # physics penalty 3: keep correction branch small
        loss_corr_small = torch.mean((parts["corr"] * 1e3) ** 2)

        loss_physics = (
            BETA_ZERO * loss_zero
            + BETA_PRE * loss_prepulse
            + BETA_CORR * loss_corr_small
        )

        loss = loss_data + ALPHA_PHYSICS * loss_physics
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        if epoch % PRINT_EVERY == 0 or epoch == EPOCHS - 1:
            print(
                f"{shot} epoch {epoch:4d} | "
                f"loss={loss.item():.6e} | "
                f"data={loss_data.item():.6e} | "
                f"phys={loss_physics.item():.6e} | "
                f"zero={loss_zero.item():.6e} | "
                f"pre={loss_prepulse.item():.6e} | "
                f"corr={loss_corr_small.item():.6e}"
            )

    save_model(f"diode_pinn_{shot}.pt")
    print(f"Saved diode_pinn_{shot}.pt")


if __name__ == "__main__":
    shot = sys.argv[1] if len(sys.argv) > 1 else "shot27294"
    train(shot)