
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ._neural_ica_utils import (
    best_mean_metric,
    clamp_exp_torch,
    sample_batch,
    set_torch_seed,
    snr_db,
    si_sdr_db,
    split_train_val_tensors,
)
from ._utils import package_result, resolve_device

METHOD_NAME = "DV-ICA"
EPS = 1e-8


class TestFunction(nn.Module):
    def __init__(self, input_dim: int = 2, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def dv_objective(T_net: TestFunction, Y: torch.Tensor, max_exp_val: float = 10.0) -> torch.Tensor:
    batch_size = int(Y.shape[0])
    Y_indep = Y.clone()
    for col in range(int(Y.shape[1])):
        perm = torch.randperm(batch_size, device=Y.device)
        Y_indep[:, col] = Y[perm, col]

    t_joint = T_net(Y).mean()
    t_indep = T_net(Y_indep)
    term_indep = clamp_exp_torch(t_indep, max_val=float(max_exp_val)).mean() + EPS
    return t_joint - torch.log(term_indep)


def run_dv_ica(
    X_np: np.ndarray,
    S_np: np.ndarray | None = None,
    device=None,
    num_epochs: int = 8000,
    batch_size: int = 1024,
    lr: float = 1e-4,
    hidden_dim: int = 512,
    max_exp_val: float = 10.0,
    grad_clip: float = 5.0,
    milestones: list[int] | tuple[int, ...] | None = None,
    lr_gamma: float = 0.1,
    log_every: int = 500,
    val_fraction: float = 0.2,
    max_val_samples: int = 50000,
    return_best: bool = True,
    torch_seed: int = 42,
    verbose: bool = False,
) -> dict[str, object]:
    device_t = resolve_device(device)
    set_torch_seed(int(torch_seed))

    X_arr = np.asarray(X_np, dtype=np.float64)
    S_arr = None if S_np is None else np.asarray(S_np, dtype=np.float64)
    n_src = int(X_arr.shape[1])
    X_tensor = torch.tensor(X_arr.astype(np.float32), dtype=torch.float32, device=device_t)
    X_train, X_val, S_val_np = split_train_val_tensors(
        X_tensor,
        S_arr,
        seed=int(torch_seed),
        val_fraction=float(val_fraction),
        max_val_samples=int(max_val_samples),
    )

    T_net = TestFunction(input_dim=n_src, hidden_dim=int(hidden_dim)).to(device_t)
    B_mat = nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device_t))

    opt_T = optim.Adam(T_net.parameters(), lr=float(lr))
    opt_B = optim.Adam([B_mat], lr=float(lr))
    milestones_use = [
        int(step)
        for step in (milestones if milestones is not None else [5000, 7000])
        if 0 < int(step) < int(num_epochs)
    ]
    sch_T = optim.lr_scheduler.MultiStepLR(opt_T, milestones=milestones_use, gamma=float(lr_gamma))
    sch_B = optim.lr_scheduler.MultiStepLR(opt_B, milestones=milestones_use, gamma=float(lr_gamma))

    steps_hist: list[int] = []
    dv_hist: list[float] = []
    snr_hist: list[float] = []
    sisdr_hist: list[float] = []

    best_sisdr = -float("inf")
    best_perm = None
    best_B = None

    t0 = time.perf_counter()
    for step in range(1, int(num_epochs) + 1):
        x_batch = sample_batch(X_train, int(batch_size))
        Yb = x_batch @ B_mat.T
        dv = dv_objective(T_net, Yb, max_exp_val=float(max_exp_val))
        loss_T = -dv

        opt_T.zero_grad(set_to_none=True)
        loss_T.backward()
        torch.nn.utils.clip_grad_norm_(T_net.parameters(), max_norm=float(grad_clip))
        opt_T.step()

        x_batch = sample_batch(X_train, int(batch_size))
        Yb = x_batch @ B_mat.T
        dv = dv_objective(T_net, Yb, max_exp_val=float(max_exp_val))
        loss_B = dv

        opt_B.zero_grad(set_to_none=True)
        loss_B.backward()
        torch.nn.utils.clip_grad_norm_([B_mat], max_norm=float(grad_clip))
        opt_B.step()

        dv_hist.append(float(loss_B.item()))
        sch_T.step()
        sch_B.step()

        if step == 1 or step % int(log_every) == 0 or step == int(num_epochs):
            steps_hist.append(step)

            if S_val_np is not None:
                with torch.no_grad():
                    Y_val = (X_val @ B_mat.T).detach().cpu().numpy()
                mean_snr, _, _ = best_mean_metric(S_val_np, Y_val, snr_db)
                mean_sisdr, perm, _ = best_mean_metric(S_val_np, Y_val, si_sdr_db)
                snr_hist.append(float(mean_snr))
                sisdr_hist.append(float(mean_sisdr))

                if return_best and mean_sisdr > best_sisdr:
                    best_sisdr = mean_sisdr
                    best_perm = perm
                    best_B = B_mat.detach().clone()

                if verbose:
                    print(
                        f"[{METHOD_NAME}] step {step:6d} | DV={dv_hist[-1]:.6f} | "
                        f"SNR={snr_hist[-1]:.2f} dB | SI-SDR={sisdr_hist[-1]:.2f} dB | best={best_sisdr:.2f}"
                    )
            elif verbose:
                print(f"[{METHOD_NAME}] step {step:6d} | DV={dv_hist[-1]:.6f}")

    if return_best and best_B is not None:
        with torch.no_grad():
            B_mat.copy_(best_B)

    with torch.no_grad():
        Y = (X_tensor @ B_mat.T).detach().cpu().numpy().astype(np.float64)
        W = B_mat.detach().cpu().numpy().astype(np.float64)
    elapsed = time.perf_counter() - t0

    return package_result(
        METHOD_NAME,
        Y,
        W,
        elapsed,
        history={
            "step": steps_hist,
            "dv": dv_hist,
            "snr_db": snr_hist,
            "si_sdr_db": sisdr_hist,
        },
        perm=best_perm,
        best_val_si_sdr=None if not np.isfinite(best_sisdr) else float(best_sisdr),
        meta={
            "device": str(device_t),
            "num_epochs": int(num_epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "hidden_dim": int(hidden_dim),
            "max_exp_val": float(max_exp_val),
            "grad_clip": float(grad_clip),
            "milestones": milestones_use,
            "lr_gamma": float(lr_gamma),
            "return_best": bool(return_best),
        },
    )


__all__ = ["METHOD_NAME", "TestFunction", "dv_objective", "run_dv_ica"]
