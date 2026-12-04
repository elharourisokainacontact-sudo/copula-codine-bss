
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
    approximate_unmixing_matrix,
    best_mean_metric,
    clamp_exp_torch,
    sample_batch,
    set_torch_seed,
    snr_db,
    si_sdr_db,
    split_train_val_tensors,
)
from ._utils import package_result, resolve_device

METHOD_NAME = "GB-ICA"
EPS = 1e-8


class DifferentiableWhitening(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, reg: float = 1e-4):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.reg = float(reg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = int(x.size(0))
        x_centered = x - x.mean(dim=0, keepdim=True)
        cov = (x_centered.T @ x_centered) / max(1, batch_size - 1)
        cov_reg = cov + self.reg * torch.eye(self.dim, device=x.device, dtype=x.dtype)
        eigvals, eigvecs = torch.linalg.eigh(cov_reg)
        eigvals = torch.clamp(eigvals, min=self.eps)
        inv_sqrt = eigvecs @ torch.diag(1.0 / torch.sqrt(eigvals)) @ eigvecs.T
        return x_centered @ inv_sqrt


class EncoderGBICA(nn.Module):
    def __init__(self, input_dim: int = 2, output_dim: int = 2, reg_whiten: float = 1e-4):
        super().__init__()
        self.linear = nn.Linear(int(input_dim), int(output_dim), bias=False)
        self.whitening = DifferentiableWhitening(int(output_dim), reg=float(reg_whiten))
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(int(output_dim), int(input_dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_lin = self.linear(x)
        return self.whitening(z_lin)


class MINE_Net(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 7):
        super().__init__()
        layers = []
        in_dim = int(input_dim)
        for _ in range(max(1, int(num_layers)) - 1):
            layers.extend([nn.Linear(in_dim, int(hidden_dim)), nn.ReLU()])
            in_dim = int(hidden_dim)
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def dv_mi(mine: MINE_Net, zi: torch.Tensor, z_minus_i: torch.Tensor, max_exp_val: float = 10.0) -> torch.Tensor:
    batch_size = int(zi.size(0))
    joint = torch.cat([zi, z_minus_i], dim=1)
    perm = torch.randperm(batch_size, device=zi.device)
    marginal = torch.cat([zi, z_minus_i[perm]], dim=1)

    t_joint = mine(joint).mean()
    t_marg = mine(marginal)
    term = clamp_exp_torch(t_marg, max_val=float(max_exp_val)).mean() + EPS
    return t_joint - torch.log(term)


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(flag)


def run_gb_ica(
    X_np: np.ndarray,
    S_np: np.ndarray | None = None,
    device=None,
    num_epochs: int = 8000,
    batch_size: int = 1024,
    mine_steps_per_E: int = 7,
    lr_encoder: float = 5e-4,
    lr_mine: float = 5e-4,
    hidden_dim: int = 64,
    mine_layers: int = 7,
    max_exp_val: float = 10.0,
    reg_whiten: float = 1e-4,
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

    encoder = EncoderGBICA(input_dim=n_src, output_dim=n_src, reg_whiten=float(reg_whiten)).to(device_t)
    mine = MINE_Net(input_dim=n_src, hidden_dim=int(hidden_dim), num_layers=int(mine_layers)).to(device_t)

    opt_E = optim.NAdam(encoder.parameters(), lr=float(lr_encoder))
    opt_M = optim.NAdam(mine.parameters(), lr=float(lr_mine))

    steps_hist: list[int] = []
    dv_hist: list[float] = []
    snr_hist: list[float] = []
    sisdr_hist: list[float] = []

    best_sisdr = -float("inf")
    best_perm = None
    best_encoder_state = None

    t0 = time.perf_counter()
    for step in range(1, int(num_epochs) + 1):
        encoder.train()
        mine.eval()
        set_requires_grad(mine, False)

        Xb = sample_batch(X_train, int(batch_size))
        Zb = encoder(Xb)
        loss_encoder = dv_mi(mine, Zb[:, 0:1], Zb[:, 1:2], max_exp_val=float(max_exp_val)) + dv_mi(
            mine,
            Zb[:, 1:2],
            Zb[:, 0:1],
            max_exp_val=float(max_exp_val),
        )

        opt_E.zero_grad(set_to_none=True)
        loss_encoder.backward()
        opt_E.step()

        set_requires_grad(mine, True)
        encoder.eval()
        mine.train()

        for _ in range(max(1, int(mine_steps_per_E))):
            Xb = sample_batch(X_train, int(batch_size))
            with torch.no_grad():
                Zb = encoder(Xb)
            loss_mine = dv_mi(mine, Zb[:, 0:1], Zb[:, 1:2], max_exp_val=float(max_exp_val)) + dv_mi(
                mine,
                Zb[:, 1:2],
                Zb[:, 0:1],
                max_exp_val=float(max_exp_val),
            )
            opt_M.zero_grad(set_to_none=True)
            (-loss_mine).backward()
            opt_M.step()

        if step == 1 or step % int(log_every) == 0 or step == int(num_epochs):
            steps_hist.append(step)
            dv_hist.append(float(loss_encoder.item()))

            if S_val_np is not None:
                encoder.eval()
                with torch.no_grad():
                    Z_val = encoder(X_val).detach().cpu().numpy()
                mean_snr, _, _ = best_mean_metric(S_val_np, Z_val, snr_db)
                mean_sisdr, perm, _ = best_mean_metric(S_val_np, Z_val, si_sdr_db)
                snr_hist.append(float(mean_snr))
                sisdr_hist.append(float(mean_sisdr))

                if return_best and mean_sisdr > best_sisdr:
                    best_sisdr = mean_sisdr
                    best_perm = perm
                    best_encoder_state = {key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()}

                if verbose:
                    print(
                        f"[{METHOD_NAME}] step {step:6d} | DV_sum={dv_hist[-1]:.6f} | "
                        f"SNR={snr_hist[-1]:.2f} dB | SI-SDR={sisdr_hist[-1]:.2f} dB | best={best_sisdr:.2f}"
                    )
            elif verbose:
                print(f"[{METHOD_NAME}] step {step:6d} | DV_sum={dv_hist[-1]:.6f}")

    if return_best and best_encoder_state is not None:
        encoder.load_state_dict({key: value.to(device_t) for key, value in best_encoder_state.items()})

    encoder.eval()
    with torch.no_grad():
        Y = encoder(X_tensor).detach().cpu().numpy().astype(np.float64)
    W = approximate_unmixing_matrix(X_arr, Y)
    elapsed = time.perf_counter() - t0

    return package_result(
        METHOD_NAME,
        Y,
        W,
        elapsed,
        history={
            "step": steps_hist,
            "dv_sum": dv_hist,
            "snr_db": snr_hist,
            "si_sdr_db": sisdr_hist,
        },
        perm=best_perm,
        best_val_si_sdr=None if not np.isfinite(best_sisdr) else float(best_sisdr),
        meta={
            "device": str(device_t),
            "num_epochs": int(num_epochs),
            "batch_size": int(batch_size),
            "mine_steps_per_E": int(mine_steps_per_E),
            "lr_encoder": float(lr_encoder),
            "lr_mine": float(lr_mine),
            "hidden_dim": int(hidden_dim),
            "mine_layers": int(mine_layers),
            "reg_whiten": float(reg_whiten),
            "return_best": bool(return_best),
        },
    )


__all__ = ["DifferentiableWhitening", "EncoderGBICA", "METHOD_NAME", "MINE_Net", "dv_mi", "run_gb_ica"]
