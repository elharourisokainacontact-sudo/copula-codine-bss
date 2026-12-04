# SPDX-License-Identifier: MIT
# CODINE upstream copyright (c) 2025 Nicola Novello.
# See THIRD_PARTY_LICENSES.md for the complete upstream notice.


from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from repo_bootstrap import REPO_ROOT


from bss_metrics import (
    corr_abs, mse_scaled, snr_db, align_perm,
    evaluate_sources, metric_fields, retain_evaluation,
)


import math
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.linalg import eig, sqrtm
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA


EPS = 1e-12
MAX_EXP = 20.0


@dataclass
class TrainConfig:
    n_samples: int = 20000
    batch_size: int = 1024
    num_epochs: int = 8000
    lr_t: float = 1.5e-4
    lr_b: float = 1.6e-4
    milestones: tuple[int, ...] = (5000, 6000, 7000)
    lr_gamma: float = 0.1
    hidden_dim: int = 128
    eval_every: int = 100
    seed: int = 0
    use_whitening: bool = True
    orthogonalize_b: bool = True
    use_rotation_parameterization: bool = True
    t_steps_per_epoch: int = 3
    b_grad_ema_decay: float = 0.9
    b_eval_ema_decay: float = 0.98
    plot_smoothing_alpha: float = 0.15
    checkpoint_selection: str = "final"
    checkpoint_min_epoch: int = 0
    checkpoint_mmd_max_samples: int = 512
    checkpoint_mmd_rel_tolerance: float = 0.25
    initial_demixing: str = "identity"
    fastica_algorithm: str = "parallel"
    fastica_fun: str = "logcosh"
    fastica_max_iter: int = 5000
    fastica_tol: float = 1.0e-4


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + EPS)


def standardize_with_params(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    mu = float(np.mean(x))
    sd = float(np.std(x) + EPS)
    return (x - mu) / sd, mu, sd


def normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def normal_pdf(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def silverman_bandwidth(y: torch.Tensor) -> torch.Tensor:
    n = max(int(y.numel()), 2)
    std = torch.std(y, unbiased=False)
    iqr = torch.quantile(y, 0.75) - torch.quantile(y, 0.25)
    scale = torch.minimum(std, iqr / 1.34 + EPS)
    h = 0.9 * scale * (n ** (-1.0 / 5.0))
    return torch.clamp(h, min=0.05)


def smooth_cdf_pdf(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = silverman_bandwidth(y.detach())
    z = (y[:, None] - y[None, :]) / h
    u = normal_cdf(z).mean(dim=1)
    pdf = normal_pdf(z).mean(dim=1) / h
    u = torch.clamp(u, min=1e-4, max=1.0 - 1e-4)
    pdf = torch.clamp(pdf, min=1e-4)
    return u, pdf, h


def pca_whiten(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_centered = x_np - x_np.mean(axis=0, keepdims=True)
    cov = (x_centered.T @ x_centered) / x_centered.shape[0]
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    w_white = (evecs @ np.diag(1.0 / np.sqrt(evals + EPS)) @ evecs.T).astype(np.float64)
    x_white = (x_centered @ w_white.T).astype(np.float64)
    return x_white, w_white


def rotation_matrix(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    row1 = torch.stack([c, -s])
    row2 = torch.stack([s, c])
    return torch.stack([row1, row2], dim=0)


def rotation_matrix_derivative(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    row1 = torch.stack([-s, -c])
    row2 = torch.stack([c, -s])
    return torch.stack([row1, row2], dim=0)


class CodineNet(nn.Module):
    def __init__(self, input_dim: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        return self.net(uv)


def generate_two_source_problem(
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64)

    s1 = rng.laplace(0.0, 1.0, n_samples).astype(np.float64)
    s2 = (0.7 * rng.standard_normal(n_samples) + 0.3 * np.sin(2.0 * np.pi * 0.01 * t)).astype(
        np.float64
    )
    s2 = np.tanh(s2)

    s1 = standardize(s1)
    s2 = standardize(s2)
    s_np = np.column_stack([s1, s2]).astype(np.float64)

    a_true_np = np.array(
        [
            [1.0, 0.65],
            [0.35, 1.0],
        ],
        dtype=np.float64,
    )

    x_raw = (s_np @ a_true_np.T).astype(np.float64)

    x_cols = []
    sds = []
    for j in range(2):
        xj, _, sdj = standardize_with_params(x_raw[:, j])
        x_cols.append(xj)
        sds.append(sdj)
    x_np = np.column_stack(x_cols).astype(np.float64)

    d = np.diag([1.0 / sd for sd in sds]).astype(np.float64)
    a_eff_np = (d @ a_true_np).astype(np.float64)
    return s_np, x_np, a_eff_np


def sample_batch(x: torch.Tensor, batch_size: int) -> torch.Tensor:
    bs = min(batch_size, x.shape[0])
    idx = torch.randint(0, x.shape[0], (bs,), device=x.device)
    return x.index_select(0, idx)


def codine_kl_objective(net: CodineNet, uv_joint: torch.Tensor, uv_reference: torch.Tensor) -> torch.Tensor:
    t_joint = net(uv_joint).mean()
    t_reference = net(uv_reference)
    exp_term = torch.exp(torch.clamp(t_reference - 1.0, max=MAX_EXP)).mean()
    return t_joint - exp_term


def explicit_b_gradient(
    net: CodineNet,
    x_batch: torch.Tensor,
    b_matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        y_batch = x_batch @ b_matrix.T
        u_cols = []
        pdf_cols = []
        kernel_mean_x_cols = []
        for col in range(y_batch.shape[1]):
            y_col = y_batch[:, col]
            u_col, pdf_col, bandwidth = smooth_cdf_pdf(y_col)
            z = (y_col[:, None] - y_col[None, :]) / bandwidth
            kernel_weights = normal_pdf(z) / (bandwidth * y_batch.shape[0])
            u_cols.append(u_col)
            pdf_cols.append(pdf_col)
            kernel_mean_x_cols.append(kernel_weights @ x_batch.detach())

    u_matrix = torch.stack(u_cols, dim=1).detach().requires_grad_(True)
    pdf_matrix = torch.stack(pdf_cols, dim=1).detach()
    t_vals = net(u_matrix).squeeze(1)
    grad_u = torch.autograd.grad(t_vals.sum(), u_matrix, create_graph=False)[0]

    gradient_rows = []
    x_detached = x_batch.detach()
    for col in range(y_batch.shape[1]):
        grad_col = grad_u[:, col]
        local_term = (grad_col * pdf_matrix[:, col])[:, None] * x_detached
        centre_term = grad_col[:, None] * kernel_mean_x_cols[col]
        gradient_rows.append((local_term - centre_term).mean(dim=0))
    grad_b = torch.stack(gradient_rows, dim=0)
    mean_log_c = (t_vals - 1.0).mean().detach()
    return mean_log_c, grad_b


def _legacy_checkpoint_snr(y: np.ndarray, s: np.ndarray) -> float:

    alpha = float((y @ s) / (s @ s + EPS))
    signal_power = float(np.mean((alpha * s) ** 2))
    error_power = float(np.mean((y - alpha * s) ** 2))
    return 10.0 * np.log10((signal_power + EPS) / (error_power + EPS))


def amari_error(w_est: np.ndarray, a_true: np.ndarray) -> float:
    p = np.abs(w_est @ a_true)
    r, c = p.shape
    if r != c:
        raise ValueError("Amari error requires square matrices.")
    if r < 2:
        return 0.0
    row_terms = [(np.sum(row / (np.max(row) + EPS)) - 1.0) for row in p]
    col_terms = [(np.sum(col / (np.max(col) + EPS)) - 1.0) for col in p.T]
    return float((np.sum(row_terms) + np.sum(col_terms)) / (2.0 * r * (r - 1) + EPS))


def evaluate_demixing(y_est: np.ndarray, s_ref: np.ndarray, w_est: np.ndarray, a_eff: np.ndarray) -> dict:
    metrics = evaluate_sources(y_est, s_ref)
    metrics["amari"] = amari_error(w_est[np.array(metrics["perm"]), :], a_eff)
    return metrics


def empirical_pseudo_observations(y_np: np.ndarray) -> np.ndarray:
    y_np = np.asarray(y_np, dtype=np.float64)
    n_samples, n_src = y_np.shape
    u_np = np.empty_like(y_np, dtype=np.float64)
    for col in range(n_src):
        order = np.argsort(y_np[:, col], kind="mergesort")
        ranks = np.empty(n_samples, dtype=np.int64)
        ranks[order] = np.arange(n_samples, dtype=np.int64)
        u_np[:, col] = (ranks + 0.5) / float(n_samples)
    return u_np


def copula_mmd2_score(
    y_np: np.ndarray,
    reference_uv_np: np.ndarray,
    seed: int,
    max_samples: int = 512,
) -> float:
    output_uv = empirical_pseudo_observations(y_np)
    reference_uv = np.asarray(reference_uv_np, dtype=np.float64)
    rng = np.random.default_rng(7919 + int(seed))

    def subsample(values: np.ndarray) -> np.ndarray:
        if len(values) <= int(max_samples):
            return values
        indices = rng.choice(len(values), size=int(max_samples), replace=False)
        return values[indices]

    output_uv = subsample(output_uv)
    reference_uv = subsample(reference_uv)
    combined = np.vstack([output_uv, reference_uv])
    sq_norm = np.sum(combined * combined, axis=1, keepdims=True)
    dist2 = np.maximum(sq_norm + sq_norm.T - 2.0 * combined @ combined.T, 0.0)
    upper = dist2[np.triu_indices_from(dist2, k=1)]
    positive = upper[upper > EPS]
    bandwidth2 = float(np.median(positive)) if positive.size else 1.0
    kernel = np.exp(-dist2 / (2.0 * max(bandwidth2, EPS)))
    n_output = len(output_uv)
    k_oo = kernel[:n_output, :n_output]
    k_rr = kernel[n_output:, n_output:]
    k_or = kernel[:n_output, n_output:]
    return float(max(k_oo.mean() + k_rr.mean() - 2.0 * k_or.mean(), 0.0))


def evaluate_named_method(
    name: str,
    y_est: np.ndarray,
    w_est: np.ndarray,
    s_ref: np.ndarray,
    a_eff: np.ndarray,
    elapsed_sec: float,
) -> dict:
    metrics = evaluate_demixing(y_est, s_ref, w_est, a_eff)
    return {
        "Method": name,
        "SNR(dB)": metrics["mean_snr_db"],
        "|r|": metrics["mean_abs_corr"],
        "MSE": metrics["mean_mse"],
        "Amari": metrics["amari"],
        "time(s)": float(elapsed_sec),
        "perm": metrics["perm"],
        "snrs": metrics["snrs"],
        **metric_fields(metrics),
        "meta.evaluation_artifact": retain_evaluation(name, y_est, s_ref, w_est, a_eff),
    }


def w_from_centered_xy(x_np: np.ndarray, y_np: np.ndarray) -> np.ndarray:
    x_centered = x_np - x_np.mean(axis=0, keepdims=True)
    wt = np.linalg.pinv(x_centered) @ y_np
    return wt.T.astype(np.float64)


def jade(x: np.ndarray, m: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    raise ImportError("JADE is not redistributed; see comparators/jade/README.md")


def run_fastica_reference(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fastica = FastICA(
        n_components=2,
        whiten="unit-variance",
        random_state=0,
        max_iter=5000,
        tol=1e-4,
    )
    y_fi = fastica.fit_transform(x_np).astype(np.float64)
    w_fi = w_from_centered_xy(x_np, y_fi)
    return y_fi, w_fi


def run_jade_reference(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_sensors = x_np.T
    x_centered = x_sensors - x_sensors.mean(axis=1, keepdims=True)
    a_jd, se = jade(x_centered, m=None)
    w_jd = np.linalg.pinv(a_jd).astype(np.float64)
    y_jd = se.T.astype(np.float64)
    return y_jd, w_jd


def run_nwj_reference(
    x_np: np.ndarray,
    s_np: np.ndarray,
    a_eff_np: np.ndarray,
    num_epochs: int = 1200,
    batch_size: int = 1024,
    hidden_dim: int = 128,
    lr_t: float = 5.0e-4,
    lr_theta: float = 1.0e-3,
    eval_every: int = 50,
    t_steps_per_epoch: int = 3,
    theta_ema_decay: float = 0.98,
) -> tuple[np.ndarray, np.ndarray, dict]:
    device = get_device()
    x_data = torch.tensor(x_np.astype(np.float32), dtype=torch.float32, device=device)

    net = CodineNet(input_dim=x_data.shape[1], hidden_dim=hidden_dim).to(device)
    theta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=device))
    theta_eval = theta.detach().clone()

    optimizer_t = optim.Adam(net.parameters(), lr=lr_t, betas=(0.9, 0.99))
    optimizer_theta = optim.Adam([theta], lr=lr_theta, betas=(0.9, 0.99))

    history = {
        "objective": [],
        "snr_epochs": [],
        "mean_snr_db": [],
        "snr_source_1": [],
        "snr_source_2": [],
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }

    best_eval = None
    best_y = None
    best_b = None
    start = time.perf_counter()

    for epoch in range(num_epochs):
        obj_values = []
        for _ in range(t_steps_per_epoch):
            x_batch = sample_batch(x_data, batch_size)
            b_for_t = rotation_matrix(theta).detach()
            y_batch = x_batch @ b_for_t.T

            y_ind = y_batch.clone()
            bs = y_batch.shape[0]
            for col in range(2):
                perm = torch.randperm(bs, device=y_batch.device)
                y_ind[:, col] = y_batch[perm, col]

            nwj_obj = net(y_batch).mean() - torch.exp(
                torch.clamp(net(y_ind) - 1.0, max=MAX_EXP)
            ).mean()
            optimizer_t.zero_grad()
            (-nwj_obj).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer_t.step()
            obj_values.append(float(nwj_obj.item()))

        x_batch = sample_batch(x_data, batch_size)
        b_current = rotation_matrix(theta)
        y_batch = x_batch @ b_current.T
        y_ind = y_batch.clone()
        bs = y_batch.shape[0]
        for col in range(2):
            perm = torch.randperm(bs, device=y_batch.device)
            y_ind[:, col] = y_batch[perm, col]

        nwj_obj = net(y_batch).mean() - torch.exp(torch.clamp(net(y_ind) - 1.0, max=MAX_EXP)).mean()
        optimizer_theta.zero_grad()
        nwj_obj.backward()
        torch.nn.utils.clip_grad_norm_([theta], max_norm=1.0)
        optimizer_theta.step()

        with torch.no_grad():
            theta_eval.mul_(theta_ema_decay).add_(theta.detach(), alpha=1.0 - theta_ema_decay)

        history["objective"].append(float(np.mean(obj_values)))

        if (epoch + 1) % eval_every == 0:
            with torch.no_grad():
                b_eval = rotation_matrix(theta_eval).detach().cpu().numpy().astype(np.float64)
                y_full = (x_data @ rotation_matrix(theta_eval).T).detach().cpu().numpy().astype(np.float64)

            current_eval = evaluate_demixing(y_full, s_np, b_eval, a_eff_np)
            history["snr_epochs"].append(epoch + 1)
            history["mean_snr_db"].append(current_eval["mean_snr_db"])
            history["snr_source_1"].append(current_eval["snrs"][0])
            history["snr_source_2"].append(current_eval["snrs"][1])

            legacy_y, _ = align_perm(y_full, s_np)
            selection_score = float(np.mean([
                _legacy_checkpoint_snr(legacy_y[:, i], s_np[:, i])
                for i in range(s_np.shape[1])
            ]))
            if best_eval is None or selection_score > best_selection_score:
                best_selection_score = selection_score
                best_eval = current_eval
                best_y = y_full.copy()
                best_b = b_eval.copy()

    elapsed = time.perf_counter() - start
    assert best_eval is not None and best_y is not None and best_b is not None
    history["elapsed_sec"] = elapsed
    history["best_eval"] = best_eval
    return best_y, best_b, history


def run_reference_methods(
    x_np: np.ndarray,
    s_np: np.ndarray,
    a_eff_np: np.ndarray,
    nwj_num_epochs: int = 1200,
    nwj_batch_size: int = 1024,
    nwj_hidden_dim: int = 128,
    nwj_lr_t: float = 5.0e-4,
    nwj_lr_theta: float = 1.0e-3,
    nwj_eval_every: int = 50,
    nwj_t_steps_per_epoch: int = 3,
) -> tuple[list[dict], dict]:
    results: list[dict] = []
    histories: dict = {}

    t0 = time.perf_counter()
    y_identity = x_np.copy()
    w_identity = np.eye(2, dtype=np.float64)
    results.append(
        evaluate_named_method(
            "Whitened identity",
            y_identity,
            w_identity,
            s_np,
            a_eff_np,
            time.perf_counter() - t0,
        )
    )

    t0 = time.perf_counter()
    y_fi, w_fi = run_fastica_reference(x_np)
    results.append(
        evaluate_named_method("FastICA", y_fi, w_fi, s_np, a_eff_np, time.perf_counter() - t0)
    )

    t0 = time.perf_counter()
    y_jd, w_jd = run_jade_reference(x_np)
    results.append(
        evaluate_named_method("JADE", y_jd, w_jd, s_np, a_eff_np, time.perf_counter() - t0)
    )

    y_nwj, w_nwj, nwj_history = run_nwj_reference(
        x_np,
        s_np,
        a_eff_np,
        num_epochs=nwj_num_epochs,
        batch_size=nwj_batch_size,
        hidden_dim=nwj_hidden_dim,
        lr_t=nwj_lr_t,
        lr_theta=nwj_lr_theta,
        eval_every=nwj_eval_every,
        t_steps_per_epoch=nwj_t_steps_per_epoch,
    )
    results.append(
        evaluate_named_method(
            "NWJ",
            y_nwj,
            w_nwj,
            s_np,
            a_eff_np,
            nwj_history["elapsed_sec"],
        )
    )
    histories["NWJ"] = nwj_history

    return results, histories


def print_comparison_table(results: list[dict]) -> None:
    print("\n==================== METHOD COMPARISON ====================")
    print("Method           | SNR (dB) |  |r|   |   MSE    |  Amari | time(s)")
    print("-----------------+----------+--------+----------+--------+--------")
    for row in results:
        print(
            f"{row['Method']:<16s} | "
            f"{row['SNR(dB)']:>8.2f} | "
            f"{row['|r|']:>6.4f} | "
            f"{row['MSE']:>8.3e} | "
            f"{row['Amari']:>6.4f} | "
            f"{row['time(s)']:>6.2f}"
        )


def row_normalize_(b_matrix: torch.Tensor) -> None:
    norms = torch.norm(b_matrix, dim=1, keepdim=True).clamp_min(EPS)
    b_matrix.div_(norms)


def symmetric_decorrelation_(b_matrix: torch.Tensor) -> None:
    gram = b_matrix @ b_matrix.T
    evals, evecs = torch.linalg.eigh(gram)
    inv_sqrt = evecs @ torch.diag(torch.rsqrt(torch.clamp(evals, min=EPS))) @ evecs.T
    b_matrix.copy_(inv_sqrt @ b_matrix)


def ema_smooth(values: list[float], alpha: float) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=np.float64)
    alpha = float(np.clip(alpha, 1e-4, 1.0))
    smoothed = []
    state = float(values[0])
    for val in values:
        state = alpha * float(val) + (1.0 - alpha) * state
        smoothed.append(state)
    return np.asarray(smoothed, dtype=np.float64)


def train_codine_bss(
    x_np: np.ndarray,
    s_np: np.ndarray,
    a_eff_np: np.ndarray,
    config: TrainConfig,
    reference_uv_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    device = get_device()
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    np.random.seed(config.seed)

    x_data = torch.tensor(x_np.astype(np.float32), dtype=torch.float32, device=device)
    n_src = int(x_data.shape[1])
    net = CodineNet(input_dim=n_src, hidden_dim=config.hidden_dim).to(device)
    use_rotation = config.use_rotation_parameterization and config.orthogonalize_b and n_src == 2
    valid_initializations = {"identity", "fastica"}
    if config.initial_demixing not in valid_initializations:
        raise ValueError(
            f"Unknown initial_demixing={config.initial_demixing!r}; "
            f"expected one of {sorted(valid_initializations)}."
        )
    if use_rotation and config.initial_demixing != "identity":
        raise ValueError("FastICA initialization is not supported by the 2-D rotation parameterization.")

    reference_data = None
    if reference_uv_np is not None:
        reference_uv_np = np.asarray(reference_uv_np, dtype=np.float32)
        if reference_uv_np.ndim != 2 or reference_uv_np.shape[1] != n_src:
            raise ValueError(
                f"reference_uv_np must have shape (N, {n_src}); got {reference_uv_np.shape}."
            )
        reference_data = torch.tensor(reference_uv_np, dtype=torch.float32, device=device)

    if use_rotation:
        theta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=device))
        theta_eval = theta.detach().clone()
        theta_grad_ema = torch.zeros_like(theta)
        b_matrix = rotation_matrix(theta)
        b_eval_matrix = rotation_matrix(theta_eval)
    else:
        if config.initial_demixing == "fastica":
            initializer = FastICA(
                algorithm=str(config.fastica_algorithm),
                fun=str(config.fastica_fun),
                whiten=False,
                random_state=config.seed,
                max_iter=int(config.fastica_max_iter),
                tol=float(config.fastica_tol),
            )
            initializer.fit(x_np)
            initial_b_np = np.asarray(initializer.components_, dtype=np.float32)
            b_matrix = nn.Parameter(torch.tensor(initial_b_np, dtype=torch.float32, device=device))
            with torch.no_grad():
                if config.orthogonalize_b:
                    symmetric_decorrelation_(b_matrix)
                else:
                    row_normalize_(b_matrix)
        else:
            b_matrix = nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device))
        b_eval_matrix = b_matrix.detach().clone()
        b_grad_ema = torch.zeros_like(b_matrix)

    optimizer_t = optim.Adam(net.parameters(), lr=config.lr_t, betas=(0.9, 0.99))
    if use_rotation:
        optimizer_b = optim.Adam([theta], lr=config.lr_b, betas=(0.9, 0.99))
    else:
        optimizer_b = optim.Adam([b_matrix], lr=config.lr_b, betas=(0.9, 0.99))
    scheduler_t = optim.lr_scheduler.MultiStepLR(
        optimizer_t,
        milestones=list(config.milestones),
        gamma=config.lr_gamma,
    )
    scheduler_b = optim.lr_scheduler.MultiStepLR(
        optimizer_b,
        milestones=list(config.milestones),
        gamma=config.lr_gamma,
    )

    snr_sources: list[list[float]] = [[] for _ in range(n_src)]
    history = {
        "kl": [],
        "mean_log_c": [],
        "snr_epochs": [],
        "mean_snr_db": [],
        "snr_sources": snr_sources,
        "checkpoint_mmd2": [],
        "gradient_mode": "explicit smoothed empirical-CDF pseudo-observation gradient",
        "objective": "CODINE KL Fenchel dual",
        "method_version": "codine-kl-explicit-pobs-v2",
        "plot_smoothing_alpha": config.plot_smoothing_alpha,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    if n_src >= 1:
        history["snr_source_1"] = snr_sources[0]
    if n_src >= 2:
        history["snr_source_2"] = snr_sources[1]

    valid_checkpoint_rules = {"final", "min_target_mmd", "target_mmd_plateau"}
    if config.checkpoint_selection not in valid_checkpoint_rules:
        raise ValueError(
            f"Unknown checkpoint_selection={config.checkpoint_selection!r}; "
            f"expected one of {sorted(valid_checkpoint_rules)}."
        )

    final_eval = None
    final_b = None
    final_y = None
    final_mmd2 = float("nan")
    selected_eval = None
    selected_b = None
    selected_y = None
    selected_mmd2 = float("inf")
    selected_epoch = None
    checkpoint_candidates: list[tuple[int, float, dict, np.ndarray, np.ndarray]] = []

    if config.initial_demixing == "fastica":
        with torch.no_grad():
            initial_y = (x_data @ b_eval_matrix.T).detach().cpu().numpy().astype(np.float64)
            initial_b = b_eval_matrix.detach().cpu().numpy().astype(np.float64)
        initial_eval = evaluate_demixing(initial_y, s_np, initial_b, a_eff_np)
        if reference_uv_np is None:
            initial_reference = np.random.default_rng(104729 + config.seed).uniform(
                0.0, 1.0, size=(max(4096, len(initial_y)), n_src)
            )
        else:
            initial_reference = reference_uv_np
        initial_mmd2 = copula_mmd2_score(
            initial_y,
            initial_reference,
            seed=config.seed,
            max_samples=config.checkpoint_mmd_max_samples,
        )
        history["snr_epochs"].append(0)
        history["mean_snr_db"].append(initial_eval["mean_snr_db"])
        history["checkpoint_mmd2"].append(initial_mmd2)
        for source_idx, source_snr in enumerate(initial_eval["snrs"]):
            history["snr_sources"][source_idx].append(source_snr)
        if int(config.checkpoint_min_epoch) <= 0:
            checkpoint_candidates.append(
                (0, float(initial_mmd2), initial_eval, initial_b.copy(), initial_y.copy())
            )
            selected_mmd2 = float(initial_mmd2)
            selected_eval = initial_eval
            selected_b = initial_b.copy()
            selected_y = initial_y.copy()
            selected_epoch = 0
        print(
            f"[Epoch {0:4d}/{config.num_epochs}] FastICA initialization | "
            f"SNR range=({min(initial_eval['snrs']):.2f}, {max(initial_eval['snrs']):.2f}) dB | "
            f"target MMD^2={initial_mmd2:.3e} | "
            f"mean SNR={initial_eval['mean_snr_db']:.2f} dB"
        )

    start = time.perf_counter()

    for epoch in range(config.num_epochs):
        if use_rotation:
            b_current = rotation_matrix(theta)
        else:
            b_current = b_matrix

        kl_values = []
        for _ in range(config.t_steps_per_epoch):
            x_batch = sample_batch(x_data, config.batch_size)
            with torch.no_grad():
                y_batch = x_batch @ b_current.T
                u_cols = [smooth_cdf_pdf(y_batch[:, col])[0] for col in range(n_src)]
                uv_joint = torch.stack(u_cols, dim=1)
                if reference_data is None:
                    uv_reference = torch.rand_like(uv_joint)
                else:
                    uv_reference = sample_batch(reference_data, uv_joint.shape[0])

            kl_obj = codine_kl_objective(net, uv_joint, uv_reference)
            optimizer_t.zero_grad()
            (-kl_obj).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer_t.step()
            kl_values.append(float(kl_obj.item()))

        kl_obj_value = float(np.mean(kl_values))

        x_batch = sample_batch(x_data, config.batch_size)
        mean_log_c, grad_b = explicit_b_gradient(net, x_batch, b_current)

        optimizer_b.zero_grad()
        with torch.no_grad():
            if use_rotation:
                d_b_d_theta = rotation_matrix_derivative(theta.detach())
                grad_theta = torch.sum(grad_b * d_b_d_theta)
                theta_grad_ema.mul_(config.b_grad_ema_decay).add_(
                    grad_theta, alpha=1.0 - config.b_grad_ema_decay
                )
                theta.grad = theta_grad_ema.clone()
                torch.nn.utils.clip_grad_norm_([theta], max_norm=1.0)
                optimizer_b.step()
                theta_eval.mul_(config.b_eval_ema_decay).add_(
                    theta.detach(), alpha=1.0 - config.b_eval_ema_decay
                )
                b_eval_matrix = rotation_matrix(theta_eval)
            else:
                b_grad_ema.mul_(config.b_grad_ema_decay).add_(
                    grad_b, alpha=1.0 - config.b_grad_ema_decay
                )
                b_matrix.grad = b_grad_ema.clone()
                torch.nn.utils.clip_grad_norm_([b_matrix], max_norm=5.0)
                optimizer_b.step()

                if config.orthogonalize_b:
                    symmetric_decorrelation_(b_matrix)
                else:
                    row_normalize_(b_matrix)

                b_eval_matrix.mul_(config.b_eval_ema_decay).add_(
                    b_matrix.detach(), alpha=1.0 - config.b_eval_ema_decay
                )
                if config.orthogonalize_b:
                    symmetric_decorrelation_(b_eval_matrix)
                else:
                    row_normalize_(b_eval_matrix)

        history["kl"].append(kl_obj_value)
        history["mean_log_c"].append(float(mean_log_c.item()))
        scheduler_t.step()
        scheduler_b.step()

        if (epoch + 1) % config.eval_every == 0:
            with torch.no_grad():
                y_full = (x_data @ b_eval_matrix.T).detach().cpu().numpy().astype(np.float64)
                b_full = b_eval_matrix.detach().cpu().numpy().astype(np.float64)

            current_eval = evaluate_demixing(y_full, s_np, b_full, a_eff_np)
            if reference_uv_np is None:
                checkpoint_reference = np.random.default_rng(104729 + config.seed).uniform(
                    0.0, 1.0, size=(max(4096, len(y_full)), n_src)
                )
            else:
                checkpoint_reference = reference_uv_np
            checkpoint_mmd2 = copula_mmd2_score(
                y_full,
                checkpoint_reference,
                seed=config.seed,
                max_samples=config.checkpoint_mmd_max_samples,
            )
            history["snr_epochs"].append(epoch + 1)
            history["mean_snr_db"].append(current_eval["mean_snr_db"])
            history["checkpoint_mmd2"].append(checkpoint_mmd2)
            for source_idx, source_snr in enumerate(current_eval["snrs"]):
                history["snr_sources"][source_idx].append(source_snr)

            final_mmd2 = checkpoint_mmd2
            final_eval = current_eval
            final_b = b_full.copy()
            final_y = y_full.copy()

            eligible_for_selection = (epoch + 1) >= max(1, int(config.checkpoint_min_epoch))
            if eligible_for_selection:
                checkpoint_candidates.append(
                    (int(epoch + 1), float(checkpoint_mmd2), current_eval, b_full.copy(), y_full.copy())
                )
                if (
                    config.checkpoint_selection == "final"
                    or (
                        config.checkpoint_selection in {"min_target_mmd", "target_mmd_plateau"}
                        and checkpoint_mmd2 < selected_mmd2
                    )
                ):
                    selected_mmd2 = float(checkpoint_mmd2)
                    selected_eval = current_eval
                    selected_b = b_full.copy()
                    selected_y = y_full.copy()
                    selected_epoch = int(epoch + 1)

            print(
                f"[Epoch {epoch + 1:4d}/{config.num_epochs}] "
                f"KL={kl_obj_value: .5f} | "
                f"mean log c={mean_log_c.item(): .5f} | "
                f"SNR range=({min(current_eval['snrs']):.2f}, {max(current_eval['snrs']):.2f}) dB | "
                f"target MMD^2={checkpoint_mmd2:.3e} | "
                f"LR={optimizer_b.param_groups[0]['lr']:.2e} | "
                f"mean SNR={current_eval['mean_snr_db']:.2f} dB"
            )

    elapsed = time.perf_counter() - start
    history["elapsed_sec"] = elapsed

    assert final_b is not None and final_y is not None and final_eval is not None
    if config.checkpoint_selection == "target_mmd_plateau" and checkpoint_candidates:
        minimum_mmd2 = min(candidate[1] for candidate in checkpoint_candidates)
        relative_tolerance = max(0.0, float(config.checkpoint_mmd_rel_tolerance))
        plateau_limit = minimum_mmd2 * (1.0 + relative_tolerance)
        plateau_candidates = [
            candidate for candidate in checkpoint_candidates if candidate[1] <= plateau_limit
        ]
        selected_epoch, selected_mmd2, selected_eval, selected_b, selected_y = max(
            plateau_candidates,
            key=lambda candidate: candidate[0],
        )

    if selected_b is None or selected_y is None or selected_eval is None:
        selected_b = final_b
        selected_y = final_y
        selected_eval = final_eval
        selected_mmd2 = float(final_mmd2)
        selected_epoch = int(config.num_epochs)

    history["selection_rule"] = (
        "fixed final epoch"
        if config.checkpoint_selection == "final"
        else (
            "minimum target-copula MMD checkpoint"
            if config.checkpoint_selection == "min_target_mmd"
            else "latest checkpoint on target-copula MMD plateau"
        )
    )
    history["selected_mmd2"] = float(selected_mmd2)
    history["selected_epoch"] = int(selected_epoch)
    return selected_y, selected_b, {**history, "best_eval": selected_eval}


def target_copula_coupling(
    y_batch: torch.Tensor,
    target_uv_batch: torch.Tensor,
) -> torch.Tensor:
    columns = []
    for col in range(y_batch.shape[1]):
        ranks = torch.argsort(torch.argsort(target_uv_batch[:, col]))
        sorted_values, _ = torch.sort(y_batch[:, col])
        columns.append(sorted_values[ranks])
    return torch.stack(columns, dim=1)


def train_coupled_codine_bss(
    x_np: np.ndarray,
    s_np: np.ndarray,
    a_eff_np: np.ndarray,
    config: TrainConfig,
    reference_uv_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    device = get_device()
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    np.random.seed(config.seed)

    x_data = torch.tensor(x_np.astype(np.float32), dtype=torch.float32, device=device)
    reference_uv_np = np.asarray(reference_uv_np, dtype=np.float32)
    n_src = int(x_data.shape[1])
    if reference_uv_np.ndim != 2 or reference_uv_np.shape[1] != n_src:
        raise ValueError(
            f"reference_uv_np must have shape (N, {n_src}); got {reference_uv_np.shape}."
        )
    reference_data = torch.tensor(reference_uv_np, dtype=torch.float32, device=device)
    net = CodineNet(input_dim=n_src, hidden_dim=config.hidden_dim).to(device)
    b_matrix = nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device))
    b_eval_matrix = b_matrix.detach().clone()

    optimizer_t = optim.Adam(net.parameters(), lr=config.lr_t, betas=(0.9, 0.99))
    optimizer_b = optim.Adam([b_matrix], lr=config.lr_b, betas=(0.9, 0.99))
    scheduler_t = optim.lr_scheduler.MultiStepLR(
        optimizer_t, milestones=list(config.milestones), gamma=config.lr_gamma
    )
    scheduler_b = optim.lr_scheduler.MultiStepLR(
        optimizer_b, milestones=list(config.milestones), gamma=config.lr_gamma
    )

    history = {
        "kl": [],
        "snr_epochs": [],
        "mean_snr_db": [],
        "checkpoint_mmd2": [],
        "gradient_mode": "target-copula marginal coupling",
        "objective": "legacy output-space CODINE coupling surrogate",
        "method_version": "legacy-target-copula-coupling-v1",
        "plot_smoothing_alpha": config.plot_smoothing_alpha,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    final_eval = None
    final_b = None
    final_y = None
    final_mmd2 = float("nan")
    start = time.perf_counter()

    for epoch in range(config.num_epochs):
        critic_values = []
        for _ in range(config.t_steps_per_epoch):
            x_batch = sample_batch(x_data, config.batch_size)
            with torch.no_grad():
                y_joint = x_batch @ b_matrix.detach().T
                target_uv = sample_batch(reference_data, y_joint.shape[0])
                y_target = target_copula_coupling(y_joint, target_uv)
            kl_obj = codine_kl_objective(net, y_joint, y_target)
            optimizer_t.zero_grad(set_to_none=True)
            (-kl_obj).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer_t.step()
            critic_values.append(float(kl_obj.item()))

        for parameter in net.parameters():
            parameter.requires_grad_(False)
        x_batch = sample_batch(x_data, config.batch_size)
        y_joint = (x_batch @ b_matrix.T).detach().requires_grad_(True)
        target_uv = sample_batch(reference_data, y_joint.shape[0])
        y_target = target_copula_coupling(y_joint, target_uv)
        kl_obj_b = codine_kl_objective(net, y_joint, y_target)
        grad_y = torch.autograd.grad(kl_obj_b, y_joint, create_graph=False)[0]
        grad_b = grad_y.T @ x_batch.detach()
        optimizer_b.zero_grad(set_to_none=True)
        b_matrix.grad = grad_b
        torch.nn.utils.clip_grad_norm_([b_matrix], max_norm=5.0)
        optimizer_b.step()
        with torch.no_grad():
            if config.orthogonalize_b:
                symmetric_decorrelation_(b_matrix)
            else:
                row_normalize_(b_matrix)
            b_eval_matrix.mul_(config.b_eval_ema_decay).add_(
                b_matrix.detach(), alpha=1.0 - config.b_eval_ema_decay
            )
            if config.orthogonalize_b:
                symmetric_decorrelation_(b_eval_matrix)
            else:
                row_normalize_(b_eval_matrix)
        for parameter in net.parameters():
            parameter.requires_grad_(True)

        history["kl"].append(float(np.mean(critic_values)))
        scheduler_t.step()
        scheduler_b.step()

        if (epoch + 1) % config.eval_every == 0:
            with torch.no_grad():
                y_full = (x_data @ b_eval_matrix.T).detach().cpu().numpy().astype(np.float64)
                b_full = b_eval_matrix.detach().cpu().numpy().astype(np.float64)
            current_eval = evaluate_demixing(y_full, s_np, b_full, a_eff_np)
            checkpoint_mmd2 = copula_mmd2_score(
                y_full, reference_uv_np, seed=config.seed
            )
            history["snr_epochs"].append(epoch + 1)
            history["mean_snr_db"].append(current_eval["mean_snr_db"])
            history["checkpoint_mmd2"].append(checkpoint_mmd2)
            final_mmd2 = checkpoint_mmd2
            final_eval = current_eval
            final_b = b_full.copy()
            final_y = y_full.copy()
            print(
                f"[Coupled epoch {epoch + 1:4d}/{config.num_epochs}] "
                f"KL={history['kl'][-1]: .5f} | "
                f"SNR range=({min(current_eval['snrs']):.2f}, {max(current_eval['snrs']):.2f}) dB | "
                f"target MMD^2={checkpoint_mmd2:.3e} | "
                f"mean SNR={current_eval['mean_snr_db']:.2f} dB"
            )

    elapsed = time.perf_counter() - start
    assert final_b is not None and final_y is not None and final_eval is not None
    history["elapsed_sec"] = elapsed
    history["selection_rule"] = "fixed final epoch"
    history["selected_mmd2"] = float(final_mmd2)
    history["best_eval"] = final_eval
    return final_y, final_b, history


def plot_results(
    s_np: np.ndarray,
    x_np: np.ndarray,
    y_np: np.ndarray,
    history: dict,
) -> None:
    y_aligned, _ = align_perm(y_np, s_np)

    fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex=True)
    titles = ["Source 1", "Source 2"]
    for i in range(2):
        axes[0, i].plot(s_np[:1000, i], linewidth=1.0)
        axes[0, i].set_title(titles[i])
        axes[1, i].plot(x_np[:1000, i], linewidth=1.0)
        axes[1, i].set_title(f"Mixture {i + 1}")
        axes[2, i].plot(y_aligned[:1000, i], linewidth=1.0)
        axes[2, i].set_title(f"Separated {i + 1}")
    axes[0, 0].set_ylabel("True")
    axes[1, 0].set_ylabel("Mixed")
    axes[2, 0].set_ylabel("Estimated")
    plt.tight_layout()
    plt.show()

    epochs = np.arange(1, len(history["kl"]) + 1)
    kl_smooth = ema_smooth(history["kl"], history.get("plot_smoothing_alpha", 0.15))
    logc_smooth = ema_smooth(history["mean_log_c"], history.get("plot_smoothing_alpha", 0.15))
    plt.figure(figsize=(8, 3.6))
    plt.plot(epochs, history["kl"], label="CODINE KL objective (raw)", linewidth=1.0, alpha=0.25)
    plt.plot(epochs, history["mean_log_c"], label="Mean log copula (raw)", linewidth=1.0, alpha=0.25)
    plt.plot(epochs, kl_smooth, label="CODINE KL objective (EMA)", linewidth=1.8)
    plt.plot(epochs, logc_smooth, label="Mean log copula (EMA)", linewidth=1.8)
    plt.xlabel("Epoch")
    plt.ylabel("Objective")
    plt.title("CODINE / Copula BSS training curves")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    snr_mean_smooth = ema_smooth(history["mean_snr_db"], history.get("plot_smoothing_alpha", 0.15))
    snr_1_smooth = ema_smooth(history["snr_source_1"], history.get("plot_smoothing_alpha", 0.15))
    snr_2_smooth = ema_smooth(history["snr_source_2"], history.get("plot_smoothing_alpha", 0.15))
    plt.figure(figsize=(8, 3.6))
    plt.plot(history["snr_epochs"], history["mean_snr_db"], label="Mean SNR (raw)", linewidth=1.0, alpha=0.25)
    plt.plot(history["snr_epochs"], history["snr_source_1"], "--", label="SNR source 1 (raw)", linewidth=1.0, alpha=0.25)
    plt.plot(history["snr_epochs"], history["snr_source_2"], "--", label="SNR source 2 (raw)", linewidth=1.0, alpha=0.25)
    plt.plot(history["snr_epochs"], snr_mean_smooth, label="Mean SNR (EMA)", linewidth=1.8)
    plt.plot(history["snr_epochs"], snr_1_smooth, "--", label="SNR source 1 (EMA)", linewidth=1.5)
    plt.plot(history["snr_epochs"], snr_2_smooth, "--", label="SNR source 2 (EMA)", linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("SNR (dB)")
    plt.title("Copula-CODINE BSS: SNR vs epoch")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main() -> None:
    config = TrainConfig()
    s_np, x_np, a_eff_np = generate_two_source_problem(config.n_samples, config.seed)
    if config.use_whitening:
        x_train_np, w_white = pca_whiten(x_np)
        a_model_np = (w_white @ a_eff_np).astype(np.float64)
    else:
        x_train_np = x_np
        a_model_np = a_eff_np

    y_best, b_best, history = train_codine_bss(x_train_np, s_np, a_model_np, config)

    best_eval = history["best_eval"]
    print("\n==================== COPULA-CODINE BSS ====================")
    print("Method         | SNR (dB) |  |r|   |   MSE    |  Amari | time(s)")
    print("---------------+----------+--------+----------+--------+--------")
    print(
        f"CODINE copula  | {best_eval['mean_snr_db']:>8.2f} | "
        f"{best_eval['mean_abs_corr']:>6.4f} | "
        f"{best_eval['mean_mse']:>8.3e} | "
        f"{best_eval['amari']:>6.4f} | "
        f"{history['elapsed_sec']:>6.2f}"
    )
    print("\nBest demixing matrix B:")
    print(np.array2string(b_best, precision=4, suppress_small=True))

    plot_results(s_np, x_np, y_best, history)


if __name__ == "__main__":
    main()
