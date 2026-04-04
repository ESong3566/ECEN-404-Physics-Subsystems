from __future__ import annotations

import sys
from typing import Dict

import numpy as np
import pandas as pd
import torch

from experiment_config import EXPERIMENTS
from diodePINN_2 import model, i_hat, predict_parts, save_model

DEVICE = torch.device("cpu")
EPOCHS = 300
LR = 5e-4
PRINT_EVERY = 10

DIODE_MAP = {
    "SMAJ400A": 0,
    "MMSZ5226BT1G": 1,
    "CSD01060": 2,
}

LAMBDA_PDE = 0.2
LAMBDA_BC = 0.5
LAMBDA_IC = 0.25
LAMBDA_ZERO = 0.7

N_COLLOC = 512
N_BC = 128
N_IC = 128


def moving_average(x, window=11):
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(x, kernel, mode="same")


def extract_first_peak_window(t, v, load_ohm):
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


def build_dataset(cfg) -> Dict[str, torch.Tensor]:
    df = pd.read_csv(cfg.csv_path)

    t = df[cfg.time_col].to_numpy(dtype=float)
    v = df[cfg.voltage_col].to_numpy(dtype=float)
    if cfg.invert_voltage:
        v = -v

    t_shift = t - np.min(t)

    peak_mask = extract_first_peak_window(t_shift, v, cfg.load)
    t_shift = t_shift[peak_mask]
    v = v[peak_mask]
    t_shift = t_shift - np.min(t_shift)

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


def sample_condition_like(ref: torch.Tensor, n: int) -> torch.Tensor:
    return ref[:1].repeat(n, 1)


def weighted_peak_mse(i_pred: torch.Tensor, i_target: torch.Tensor) -> torch.Tensor:
    i_pred_mA = i_pred * 1e3
    i_target_mA = i_target * 1e3
    weights = 1.0 + 200.0 * torch.abs(i_target_mA)
    return torch.mean(weights * (i_pred_mA - i_target_mA) ** 2)


def train(shot: str = "shot27294") -> None:
    cfg = EXPERIMENTS[shot]
    data = build_dataset(cfg)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()

    t_max = torch.max(data["t_t"]).item()

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        # supervised current fit
        parts = predict_parts(
            data["t_t"],
            data["bias_t"],
            data["load_t"],
            data["dose_t"],
            data["expo_t"],
            data["diode_oh"],
        )

        i_pred = parts["total"]

        prompt_mean = parts["prompt"].abs().mean().item()
        delay_p_mean = parts["delay_p"].abs().mean().item()
        delay_n_mean = parts["delay_n"].abs().mean().item()
        total_mean = parts["total"].abs().mean().item()

        print(
            f"Prompt Mean {prompt_mean:4e} | "
            f"Delay P Mean {delay_p_mean:4e} | "
            f"Delay N Mean {delay_n_mean:4e} | "
            f"Total Mean {total_mean:4e}"
        )

        loss_data = weighted_peak_mse(i_pred, data["i_target_t"])

        # PDE collocation
        x_c = torch.rand((N_COLLOC, 1), device=DEVICE, dtype=torch.float32, requires_grad=True)
        t_c = torch.rand((N_COLLOC, 1), device=DEVICE, dtype=torch.float32) * max(t_max, 1e-9)
        t_c.requires_grad_(True)

        bias_c = sample_condition_like(data["bias_t"], N_COLLOC)
        load_c = sample_condition_like(data["load_t"], N_COLLOC)
        dose_c = sample_condition_like(data["dose_t"], N_COLLOC)
        expo_c = sample_condition_like(data["expo_t"], N_COLLOC)
        diode_c = sample_condition_like(data["diode_oh"], N_COLLOC)

        res = model.pde_residuals(x_c, t_c, bias_c, load_c, dose_c, expo_c, diode_c)
        loss_pde = torch.mean(res["r_n"] ** 2 + res["r_p"] ** 2)

        # boundary conditions
        t_bc = torch.rand((N_BC, 1), device=DEVICE, dtype=torch.float32) * max(t_max, 1e-9)
        x0 = torch.zeros((N_BC, 1), device=DEVICE, dtype=torch.float32)
        x1 = torch.ones((N_BC, 1), device=DEVICE, dtype=torch.float32)

        bias_bc = sample_condition_like(data["bias_t"], N_BC)
        load_bc = sample_condition_like(data["load_t"], N_BC)
        dose_bc = sample_condition_like(data["dose_t"], N_BC)
        expo_bc = sample_condition_like(data["expo_t"], N_BC)
        diode_bc = sample_condition_like(data["diode_oh"], N_BC)

        f0 = model.fields(x0, t_bc, bias_bc, load_bc, dose_bc, expo_bc, diode_bc)
        f1 = model.fields(x1, t_bc, bias_bc, load_bc, dose_bc, expo_bc, diode_bc)

        loss_bc = torch.mean(
            f0["phi_n"] ** 2 + f0["phi_p"] ** 2 + f1["phi_n"] ** 2 + f1["phi_p"] ** 2
        )

        # initial condition
        x_ic = torch.rand((N_IC, 1), device=DEVICE, dtype=torch.float32)
        t_ic = torch.zeros((N_IC, 1), device=DEVICE, dtype=torch.float32)

        bias_ic = sample_condition_like(data["bias_t"], N_IC)
        load_ic = sample_condition_like(data["load_t"], N_IC)
        dose_ic = sample_condition_like(data["dose_t"], N_IC)
        expo_ic = sample_condition_like(data["expo_t"], N_IC)
        diode_ic = sample_condition_like(data["diode_oh"], N_IC)

        fic = model.fields(x_ic, t_ic, bias_ic, load_ic, dose_ic, expo_ic, diode_ic)
        loss_ic = torch.mean(fic["phi_n"] ** 2 + fic["phi_p"] ** 2)

        zero_dose = torch.zeros_like(data["dose_t"])
        zero_expo = torch.zeros_like(data["expo_t"])

        i_zero = i_hat(
            data["t_t"],
            data["bias_t"],
            data["load_t"],
            zero_dose,
            zero_expo,
            data["diode_oh"],
        )

        loss_zero = torch.mean((i_zero * 1e3) ** 2)

        # loss = (1 - LAMBDA_ZERO) * loss_data + LAMBDA_ZERO * loss_zero
        loss = (
            (1 - LAMBDA_ZERO) * loss_data
            + LAMBDA_PDE * loss_pde
            + LAMBDA_BC * loss_bc
            + LAMBDA_IC * loss_ic
            + LAMBDA_ZERO * loss_zero
        )

        loss.backward()
        grad_prompt = model.log_prompt_scale.grad
        grad_delay = model.pulse_delay_raw.grad
        grad_steep = model.log_steepness.grad

        print(
            "Grad norms | "
            f"prompt={0.0 if grad_prompt is None else grad_prompt.norm().item():.4e} | "
            f"delay={0.0 if grad_delay is None else grad_delay.norm().item():.4e} | "
            f"steep={0.0 if grad_steep is None else grad_steep.norm().item():.4e}"
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        diode_idx = DIODE_MAP[cfg.diode_key]

        prompt_scale_val = torch.exp(model.log_prompt_scale[diode_idx]).item()
        pulse_delay_val = model.pulse_delay_raw[diode_idx].item()
        steep_val = torch.exp(model.log_steepness[diode_idx]).item()

        print(
            "Params | "
            f"prompt_scale={prompt_scale_val:.4e} A | "
            f"pulse_delay={pulse_delay_val:.4e} s | "
            f"steep={steep_val:.4e} s"
        )

        if epoch % PRINT_EVERY == 0 or epoch == EPOCHS - 1:
            print(
                f"{shot} epoch {epoch:4d} | total={loss.item():.6e} | "
                f"data={loss_data.item():.6e} | pde={loss_pde.item():.6e} | "
                f"bc={loss_bc.item():.6e} | ic={loss_ic.item():.6e} | zero={loss_zero.item():.6e}"
            )

    save_model(f"diode_pinn_true_{shot}.pt")
    print(f"Saved diode_pinn_true_{shot}.pt")


if __name__ == "__main__":
    shot = sys.argv[1] if len(sys.argv) > 1 else "shot27294"
    train(shot)