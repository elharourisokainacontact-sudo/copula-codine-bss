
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

from ._neural_ica_utils import approximate_unmixing_matrix, best_mean_metric, sample_batch, set_torch_seed, snr_db
from ._utils import package_result, resolve_device

METHOD_NAME = "DDICA"
EPS = 1e-8


def whitener_from_tensor(z: torch.Tensor, reg: float = 1e-4, eps: float = EPS) -> tuple[torch.Tensor, torch.Tensor]:
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / (z.shape[0] - 1 + eps)
    cov = cov + float(reg) * torch.eye(cov.shape[0], device=z.device, dtype=z.dtype)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = torch.clamp(eigvals, min=float(eps))
    inv_sqrt = torch.diag(1.0 / torch.sqrt(eigvals))
    return z.mean(dim=0, keepdim=True), eigvecs @ inv_sqrt @ eigvecs.T


def whiten_tensor(z: torch.Tensor, reg: float = 1e-4, eps: float = EPS) -> torch.Tensor:
    mean, whitener = whitener_from_tensor(z, reg=reg, eps=eps)
    return (z - mean) @ whitener


def gaussian_matrix(x: torch.Tensor, sigma: float, eps: float = EPS) -> torch.Tensor:
    if x.ndim == 1:
        x = x.unsqueeze(-1)
    sq_norm = torch.sum(x * x, dim=1, keepdim=True)
    dist2 = torch.clamp(sq_norm - 2.0 * (x @ x.T) + sq_norm.T, min=0.0)
    kernel = torch.exp(-dist2 / (2.0 * float(sigma) * float(sigma) + eps))
    return kernel / torch.trace(kernel).clamp_min(eps)


def matrix_entropy(kernel: torch.Tensor, alpha: float, eps: float = EPS) -> torch.Tensor:
    kernel = 0.5 * (kernel + kernel.T)
    eigvals = torch.linalg.eigvalsh(kernel)
    eigvals = torch.clamp(torch.abs(eigvals), min=eps)
    eigvals = eigvals / eigvals.sum().clamp_min(eps)
    return (1.0 / (1.0 - float(alpha))) * torch.log2(torch.sum(eigvals.pow(float(alpha))))


def pairwise_matrix_mi(z1: torch.Tensor, z2: torch.Tensor, sigma: float = 0.7, alpha: float = 1.01) -> torch.Tensor:
    k1 = gaussian_matrix(z1, sigma)
    k2 = gaussian_matrix(z2, sigma)
    k12 = k1 * k2
    k12 = k12 / torch.trace(k12).clamp_min(EPS)
    return matrix_entropy(k1, alpha) + matrix_entropy(k2, alpha) - matrix_entropy(k12, alpha)


def ddica_objective(z: torch.Tensor, sigma: float = 0.7, alpha: float = 1.01) -> torch.Tensor:
    n_src = int(z.shape[1])
    if n_src < 2:
        return z.new_tensor(0.0)
    terms = []
    for i in range(n_src):
        for j in range(i + 1, n_src):
            terms.append(pairwise_matrix_mi(z[:, i : i + 1], z[:, j : j + 1], sigma=sigma, alpha=alpha))
    return torch.stack(terms).mean()


class DDICALinearEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, whiten_reg: float = 1e-4):
        super().__init__()
        self.whiten_reg = float(whiten_reg)
        self.linear = nn.Linear(int(input_dim), int(output_dim), bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(int(output_dim), int(input_dim)))

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return whiten_tensor(self.encode_raw(x), reg=self.whiten_reg)


@torch.no_grad()
def encode_full(model: DDICALinearEncoder, x_data: torch.Tensor) -> np.ndarray:
    z = model.encode_raw(x_data)
    mean, whitener = whitener_from_tensor(z, reg=model.whiten_reg)
    return ((z - mean) @ whitener).detach().cpu().numpy().astype(np.float64)


def run_ddica(
    X_np: np.ndarray,
    S_np: np.ndarray | None = None,
    device=None,
    num_epochs: int = 1200,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    sigma: float = 0.7,
    alpha: float = 1.01,
    log_every: int = 100,
    whiten_reg: float = 1e-4,
    grad_clip: float = 5.0,
    lr_gamma: float = 0.1,
    torch_seed: int = 42,
    verbose: bool = False,
) -> dict[str, object]:
    device_t = resolve_device(device)
    set_torch_seed(int(torch_seed))

    X_arr = np.asarray(X_np, dtype=np.float64)
    S_arr = None if S_np is None else np.asarray(S_np, dtype=np.float64)
    n_src = int(X_arr.shape[1])
    X_tensor = torch.tensor(X_arr.astype(np.float32), dtype=torch.float32, device=device_t)

    model = DDICALinearEncoder(n_src, n_src, whiten_reg=float(whiten_reg)).to(device_t)
    opt = optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    milestones = [int(num_epochs * 0.6), int(num_epochs * 0.8)]
    scheduler = optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=float(lr_gamma))

    steps_hist: list[int] = []
    objective_hist: list[float] = []
    snr_hist: list[float] = []
    perm = None

    t0 = time.perf_counter()
    for step in range(1, int(num_epochs) + 1):
        model.train()
        xb = sample_batch(X_tensor, int(batch_size))
        yb = model(xb)
        objective = ddica_objective(yb, sigma=float(sigma), alpha=float(alpha))

        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        opt.step()
        scheduler.step()

        if step == 1 or step % int(log_every) == 0 or step == int(num_epochs):
            steps_hist.append(step)
            objective_hist.append(float(objective.item()))

            if S_arr is not None:
                model.eval()
                Y_now = encode_full(model, X_tensor)
                mean_snr, perm, _ = best_mean_metric(S_arr, Y_now, snr_db)
                snr_hist.append(float(mean_snr))
                if verbose:
                    print(
                        f"[{METHOD_NAME}] step {step:4d}/{num_epochs} | "
                        f"mmi={objective_hist[-1]:.5f} | SNR={mean_snr:.2f} dB | perm={perm}"
                    )
            elif verbose:
                print(f"[{METHOD_NAME}] step {step:4d}/{num_epochs} | mmi={objective_hist[-1]:.5f}")

    model.eval()
    Y = encode_full(model, X_tensor)
    W = approximate_unmixing_matrix(X_arr, Y)
    elapsed = time.perf_counter() - t0

    return package_result(
        METHOD_NAME,
        Y,
        W,
        elapsed,
        history={
            "step": steps_hist,
            "objective": objective_hist,
            "snr_db": snr_hist,
        },
        perm=perm,
        meta={
            "device": str(device_t),
            "num_epochs": int(num_epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "sigma": float(sigma),
            "alpha": float(alpha),
            "whiten_reg": float(whiten_reg),
        },
    )


__all__ = [
    "DDICALinearEncoder",
    "METHOD_NAME",
    "ddica_objective",
    "encode_full",
    "gaussian_matrix",
    "matrix_entropy",
    "pairwise_matrix_mi",
    "run_ddica",
]
