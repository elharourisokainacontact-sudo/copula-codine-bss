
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
from scipy.optimize import linear_sum_assignment

from ._copula_utils import (
    conservative_theta_limit,
    fgm_pairwise_density_np,
    normalize_copula_family,
    pairwise_sum_centered_np,
    resolve_copula_parameter,
    sample_copula_np,
    sample_fgm_copula_np,
)
from ._utils import package_result, resolve_device

EPS = 1e-14

METHOD_NAME = "Copula DV"


def snr_db(y: np.ndarray, s: np.ndarray) -> float:
    alpha = float((y @ s) / (s @ s + EPS))
    s_scaled = alpha * s
    signal_power = float(np.mean(s_scaled**2))
    error_power = float(np.mean((y - s_scaled) ** 2))
    return 10.0 * np.log10((signal_power + EPS) / (error_power + EPS))


def pairwise_snr_matrix(S_true: np.ndarray, Y_est: np.ndarray) -> np.ndarray:
    n_src = S_true.shape[1]
    scores = np.zeros((n_src, n_src), dtype=np.float64)
    for i in range(n_src):
        for j in range(n_src):
            scores[i, j] = snr_db(Y_est[:, i], S_true[:, j])
    return scores


def best_assignment_by_snr(S_true: np.ndarray, Y_est: np.ndarray):
    score = pairwise_snr_matrix(S_true, Y_est)
    rows, cols = linear_sum_assignment(-score)
    perm = np.empty(S_true.shape[1], dtype=int)
    best_snrs = np.empty(S_true.shape[1], dtype=np.float64)
    perm[cols] = rows
    best_snrs[cols] = score[rows, cols]
    return Y_est[:, perm], tuple(int(v) for v in perm), [float(v) for v in best_snrs]


def sample_batch_torch(X_data: torch.Tensor, batch_size: int) -> torch.Tensor:
    batch_size = min(batch_size, X_data.shape[0])
    idx = torch.randint(0, X_data.shape[0], (batch_size,), device=X_data.device)
    return X_data.index_select(0, idx)


def clamp_exp_torch(tensor: torch.Tensor, max_val: float = 10.0) -> torch.Tensor:
    return torch.exp(torch.clamp(tensor, max=max_val))


def build_training_milestones(num_epochs: int, custom_milestones=None):
    if custom_milestones is not None:
        cleaned = sorted({int(m) for m in custom_milestones if 0 < int(m) < num_epochs})
        return tuple(cleaned)

    base_schedule = (300, 1200, 1800, 2200, 3000, 4200, 5200)

    milestones = tuple(m for m in base_schedule if m < num_epochs)
    if milestones:
        return milestones

    fallback = sorted({max(1, num_epochs // 2), max(1, int(num_epochs * 5 / 6))})
    return tuple(m for m in fallback if m < num_epochs)


def standardize_batch_torch(Y: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    mean = Y.mean(dim=0, keepdim=True)
    std = Y.std(dim=0, keepdim=True).clamp_min(eps)
    return (Y - mean) / std


def symmetric_decorrelation_torch(B: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    bb_t = B @ B.T
    evals, evecs = torch.linalg.eigh(bb_t)
    inv_sqrt = evecs @ torch.diag((evals.clamp_min(eps)) ** -0.5) @ evecs.T
    return inv_sqrt @ B


def build_negative_sample_copula(
    Yb: torch.Tensor,
    n_src: int,
    copula_family: str,
    copula_param: float,
    copula_rng: np.random.Generator,
) -> torch.Tensor:
    batch_size = Yb.shape[0]
    U_np, _ = sample_copula_np(
        int(batch_size),
        n_src=n_src,
        family=copula_family,
        param=float(copula_param),
        rng=copula_rng,
    )
    U_torch = torch.tensor(U_np, dtype=torch.float32, device=Yb.device)
    Yneg = torch.empty_like(Yb)
    for col in range(n_src):
        ranks = torch.argsort(torch.argsort(U_torch[:, col]))
        Y_sorted, _ = torch.sort(Yb[:, col])
        Yneg[:, col] = Y_sorted[ranks]
    return Yneg


def resolve_training_copula(
    n_src: int,
    theta_pair: float | None,
    copula_theta_pair: float | None,
    copula_family: str | None,
    copula_param: float | None,
    copula_kendall_tau: float | None,
) -> dict[str, object]:
    family_key = normalize_copula_family(copula_family)
    requested_param = copula_param
    if requested_param is None:
        requested_param = copula_theta_pair if copula_theta_pair is not None else theta_pair

    param_use, tau_use = resolve_copula_parameter(
        family_key,
        int(n_src),
        param=None if requested_param is None else float(requested_param),
        kendall_tau=None if copula_kendall_tau is None else float(copula_kendall_tau),
    )

    return {
        "family": family_key,
        "param": float(param_use),
        "kendall_tau": float(tau_use),
        "theta_limit": float(conservative_theta_limit(int(n_src))) if family_key == "fgm" else None,
    }


class DVTestFunction(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def resolve_learning_rates(
    lr: float | None,
    learning_rate: float | None,
    lr_T: float | None,
    lr_B: float | None,
) -> tuple[float, float]:
    shared_lr = learning_rate if learning_rate is not None else lr
    lr_t_use = lr_T if lr_T is not None else shared_lr
    lr_b_use = lr_B if lr_B is not None else shared_lr
    if lr_t_use is None:
        lr_t_use = 5e-4
    if lr_b_use is None:
        lr_b_use = 5e-4
    return float(lr_t_use), float(lr_b_use)


def run_copula_dv(
    X_np: np.ndarray,
    S_np: np.ndarray | None = None,
    theta_pair: float | None = None,
    copula_theta_pair: float | None = None,
    copula_family: str = "fgm",
    copula_param: float | None = None,
    copula_kendall_tau: float | None = None,
    device=None,
    num_epochs: int = 6000,
    batch_size: int = 4096,
    lr: float | None = None,
    learning_rate: float | None = None,
    lr_T: float | None = None,
    lr_B: float | None = None,
    milestones=None,
    lr_gamma: float = 0.1,
    log_every: int = 500,
    output_clip: float = 8.0,
    critic_steps: int = 1,
    stop_grad_neg: bool = False,
    standardize_batch: bool = False,
    orthogonalize_B: bool = False,
    det_reg: float = 0.0,
    return_best: bool = False,
    torch_seed: int = 42,
    copula_seed: int = 1234,
    hidden_dim: int = 512,
    verbose: bool = False,
) -> dict[str, object]:
    n_src = X_np.shape[1]
    copula_setup = resolve_training_copula(
        n_src=n_src,
        theta_pair=theta_pair,
        copula_theta_pair=copula_theta_pair,
        copula_family=copula_family,
        copula_param=copula_param,
        copula_kendall_tau=copula_kendall_tau,
    )

    device_t = resolve_device(device)
    lr_t_use, lr_b_use = resolve_learning_rates(lr, learning_rate, lr_T, lr_B)

    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)

    X_dataset = torch.tensor(X_np.astype(np.float32), dtype=torch.float32, device=device_t)
    S64 = None if S_np is None else S_np.astype(np.float64)
    copula_rng = np.random.default_rng(copula_seed)

    t_network = DVTestFunction(input_dim=n_src, hidden_dim=hidden_dim).to(device_t)
    B = nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device_t))

    opt_T = optim.Adam(t_network.parameters(), lr=lr_t_use)
    opt_B = optim.Adam([B], lr=lr_b_use)
    milestones_use = build_training_milestones(num_epochs, milestones)
    sch_T = optim.lr_scheduler.MultiStepLR(opt_T, milestones=list(milestones_use), gamma=lr_gamma)
    sch_B = optim.lr_scheduler.MultiStepLR(opt_B, milestones=list(milestones_use), gamma=lr_gamma)

    loss_hist: list[float] = []
    mean_snr_hist: list[float] = []
    snr_hists = [[] for _ in range(n_src)]
    best_mean_snr = -float("inf")
    best_dv_obj = -float("inf")
    best_B = None

    t0 = time.perf_counter()
    for epoch in range(num_epochs):
        critic_steps_use = max(1, int(critic_steps))
        for _ in range(critic_steps_use):
            Xb = sample_batch_torch(X_dataset, batch_size)
            Yb = (Xb @ B.T).detach()
            if standardize_batch:
                Yb = standardize_batch_torch(Yb)
            Yneg = build_negative_sample_copula(
                Yb,
                n_src,
                str(copula_setup["family"]),
                float(copula_setup["param"]),
                copula_rng,
            )
            Tj = torch.clamp(t_network(Yb), min=-output_clip, max=output_clip).mean()
            Ti = torch.clamp(t_network(Yneg), min=-output_clip, max=output_clip)
            term = clamp_exp_torch(Ti).mean() + EPS
            dv_obj = Tj - torch.log(term)

            opt_T.zero_grad(set_to_none=True)
            (-dv_obj).backward()
            torch.nn.utils.clip_grad_norm_(t_network.parameters(), 5.0)
            opt_T.step()

        for param in t_network.parameters():
            param.requires_grad_(False)

        Xb = sample_batch_torch(X_dataset, batch_size)
        Yb = Xb @ B.T
        if standardize_batch:
            Yb = standardize_batch_torch(Yb)
        Yneg_input = Yb.detach() if stop_grad_neg else Yb
        Yneg = build_negative_sample_copula(
            Yneg_input,
            n_src,
            str(copula_setup["family"]),
            float(copula_setup["param"]),
            copula_rng,
        )
        Tj = torch.clamp(t_network(Yb), min=-output_clip, max=output_clip).mean()
        Ti = torch.clamp(t_network(Yneg), min=-output_clip, max=output_clip)
        term = clamp_exp_torch(Ti).mean() + EPS
        dv_obj = Tj - torch.log(term)

        loss_B = dv_obj
        if det_reg > 0.0:
            eye = torch.eye(n_src, device=B.device, dtype=B.dtype)
            _, logabsdet = torch.linalg.slogdet(B @ B.T + 1e-6 * eye)
            loss_B = loss_B + float(det_reg) * (-logabsdet)

        opt_B.zero_grad(set_to_none=True)
        loss_B.backward()
        torch.nn.utils.clip_grad_norm_([B], 5.0)
        opt_B.step()

        with torch.no_grad():
            if orthogonalize_B:
                B.copy_(symmetric_decorrelation_torch(B))
            else:
                row_norms = torch.linalg.norm(B, dim=1, keepdim=True).clamp_min(1e-6)
                B.div_(row_norms)

        for param in t_network.parameters():
            param.requires_grad_(True)

        sch_T.step()
        sch_B.step()

        loss_hist.append(float(dv_obj.item()))
        if S64 is not None:
            with torch.no_grad():
                Y_now = (X_dataset @ B.T).detach().cpu().numpy().astype(np.float64)
            _, _, snrs = best_assignment_by_snr(S64, Y_now)
            mean_snr = float(np.mean(snrs))
            mean_snr_hist.append(mean_snr)
            for i in range(n_src):
                snr_hists[i].append(float(snrs[i]))

            if return_best and mean_snr > best_mean_snr:
                best_mean_snr = mean_snr
                best_B = B.detach().clone()

            if verbose and (epoch + 1) % log_every == 0:
                lr_now = opt_B.param_groups[0]["lr"]
                snr_str = ", ".join(f"{v:.2f}" for v in snrs)
                print(
                    f"[{METHOD_NAME}] epoch {epoch + 1:04d}/{num_epochs} | DV Obj = {dv_obj.item():.5f} | "
                    f"Mean SNR = {mean_snr:05.2f} dB | SNRs = ({snr_str}) | LR = {lr_now:.2e}"
                )
        elif verbose and (epoch + 1) % log_every == 0:
            lr_now = opt_B.param_groups[0]["lr"]
            print(
                f"[{METHOD_NAME}] epoch {epoch + 1:04d}/{num_epochs} | DV Obj = {dv_obj.item():.5f} | "
                f"LR = {lr_now:.2e}"
            )

        if return_best and S64 is None and float(dv_obj.item()) > best_dv_obj:
            best_dv_obj = float(dv_obj.item())
            best_B = B.detach().clone()

    elapsed = time.perf_counter() - t0
    with torch.no_grad():
        B_use = best_B if return_best and best_B is not None else B.detach()
        Y = (X_dataset @ B_use.T).detach().cpu().numpy().astype(np.float64)
        W = B_use.detach().cpu().numpy().astype(np.float64)

    return package_result(
        METHOD_NAME,
        Y,
        W,
        elapsed,
        loss_hist=loss_hist,
        mean_snr_hist=mean_snr_hist,
        snr_hists=snr_hists,
        meta={
            "device": str(device_t),
            "has_reference_sources": S64 is not None,
            "theta_pair": None if theta_pair is None else float(theta_pair),
            "copula_theta_pair": (
                float(copula_setup["param"]) if str(copula_setup["family"]) == "fgm" else None
            ),
            "theta_limit": None if copula_setup["theta_limit"] is None else float(copula_setup["theta_limit"]),
            "copula_family": str(copula_setup["family"]),
            "copula_param": float(copula_setup["param"]),
            "copula_kendall_tau": float(copula_setup["kendall_tau"]),
            "num_epochs": int(num_epochs),
            "batch_size": int(batch_size),
            "lr": None if lr is None else float(lr),
            "learning_rate": None if learning_rate is None else float(learning_rate),
            "lr_T": float(lr_t_use),
            "lr_B": float(lr_b_use),
            "torch_seed": int(torch_seed),
            "copula_seed": int(copula_seed),
            "hidden_dim": int(hidden_dim),
            "milestones": list(milestones_use),
        },
    )
