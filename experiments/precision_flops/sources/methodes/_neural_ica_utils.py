
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import random
from typing import Callable

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from ._utils import EPS, w_from_centered_output


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def sample_batch(X_data: torch.Tensor, batch_size: int) -> torch.Tensor:
    batch_size = min(int(batch_size), int(X_data.shape[0]))
    idx = torch.randint(0, X_data.shape[0], (batch_size,), device=X_data.device)
    return X_data.index_select(0, idx)


def clamp_exp_torch(tensor: torch.Tensor, max_val: float = 10.0) -> torch.Tensor:
    return torch.exp(torch.clamp(tensor, max=max_val))


def standardize_signal(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return ((x - np.mean(x)) / (np.std(x) + eps)).astype(np.float32)


def zero_mean(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return x - np.mean(x)


def sdr_db(y: np.ndarray, s: np.ndarray, eps: float = EPS) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    alpha = float((y @ s) / (s @ s + eps))
    s_scaled = alpha * s
    num = float(np.mean(s_scaled**2))
    den = float(np.mean((y - s_scaled) ** 2))
    return float(10.0 * np.log10((num + eps) / (den + eps)))


def snr_db(y: np.ndarray, s: np.ndarray, eps: float = EPS) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    alpha = float((y @ s) / (s @ s + eps))
    s_scaled = alpha * s
    signal_power = float(np.mean(s_scaled**2))
    error_power = float(np.mean((y - s_scaled) ** 2))
    return float(10.0 * np.log10((signal_power + eps) / (error_power + eps)))


def direct_snr_db(y: np.ndarray, s: np.ndarray, eps: float = EPS) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    y0 = zero_mean(y)
    s0 = zero_mean(s)
    sign = 1.0 if float(y0 @ s0) >= 0.0 else -1.0
    y_signed = sign * y0
    signal_power = float(np.mean(s0**2))
    error_power = float(np.mean((s0 - y_signed) ** 2))
    return float(10.0 * np.log10((signal_power + eps) / (error_power + eps)))


def si_sdr_db(y: np.ndarray, s: np.ndarray, eps: float = EPS) -> float:
    y0 = zero_mean(y)
    s0 = zero_mean(s)
    alpha = float((y0 @ s0) / (s0 @ s0 + eps))
    s_target = alpha * s0
    e_noise = y0 - s_target
    num = float(np.sum(s_target**2))
    den = float(np.sum(e_noise**2))
    return float(10.0 * np.log10((num + eps) / (den + eps)))


def affine_align_to_reference(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, float, float]:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    design = np.column_stack([y, np.ones_like(y)])
    theta, *_ = np.linalg.lstsq(design, s, rcond=None)
    a, b = theta
    aligned = (a * y + b).astype(np.float32)
    return aligned, float(a), float(b)


def pairwise_metric_matrix(
    S_true: np.ndarray,
    Y_est: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
) -> np.ndarray:
    n_src = int(S_true.shape[1])
    scores = np.zeros((n_src, n_src), dtype=np.float64)
    for i in range(n_src):
        for j in range(n_src):
            scores[i, j] = float(metric_fn(Y_est[:, i], S_true[:, j]))
    return scores


def best_assignment_by_metric(
    S_true: np.ndarray,
    Y_est: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
) -> tuple[np.ndarray, tuple[int, ...], list[float]]:
    scores = pairwise_metric_matrix(S_true, Y_est, metric_fn)
    rows, cols = linear_sum_assignment(-scores)
    perm = np.empty(S_true.shape[1], dtype=int)
    per_source_scores = np.empty(S_true.shape[1], dtype=np.float64)
    perm[cols] = rows
    per_source_scores[cols] = scores[rows, cols]
    return Y_est[:, perm], tuple(int(v) for v in perm), [float(v) for v in per_source_scores]


def best_mean_metric(
    S_true: np.ndarray,
    Y_est: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
) -> tuple[float, tuple[int, ...], list[float]]:
    _, perm, values = best_assignment_by_metric(S_true, Y_est, metric_fn)
    return float(np.mean(values)), perm, values


def split_train_val_tensors(
    X_tensor: torch.Tensor,
    S_np: np.ndarray | None,
    seed: int,
    val_fraction: float = 0.2,
    max_val_samples: int = 50000,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray | None]:
    n_samples = int(X_tensor.shape[0])
    n_val = int(round(n_samples * float(val_fraction)))
    n_val = max(1, min(int(max_val_samples), n_val))
    if n_val >= n_samples:
        n_val = max(1, n_samples // 5)
    gen = torch.Generator(device=X_tensor.device)
    gen.manual_seed(int(seed))
    perm = torch.randperm(n_samples, generator=gen, device=X_tensor.device)
    idx_val = perm[:n_val]
    idx_train = perm[n_val:]
    if idx_train.numel() == 0:
        idx_train = idx_val
    X_val = X_tensor.index_select(0, idx_val)
    X_train = X_tensor.index_select(0, idx_train)
    if S_np is None:
        S_val_np = None
    else:
        S_val_np = np.asarray(S_np[idx_val.detach().cpu().numpy()], dtype=np.float64)
    return X_train, X_val, S_val_np


def restore_module_state(module: torch.nn.Module, state_dict: dict[str, torch.Tensor] | None, device: torch.device) -> None:
    if state_dict is None:
        return
    module.load_state_dict({key: value.to(device) for key, value in state_dict.items()})


def approximate_unmixing_matrix(X_np: np.ndarray, Y_np: np.ndarray) -> np.ndarray:
    return w_from_centered_output(
        np.asarray(X_np, dtype=np.float64),
        np.asarray(Y_np, dtype=np.float64),
    )






__all__ = [
    "affine_align_to_reference",
    "approximate_unmixing_matrix",
    "best_assignment_by_metric",
    "best_mean_metric",
    "clamp_exp_torch",
    "pairwise_metric_matrix",
    "restore_module_state",
    "sample_batch",
    "direct_snr_db",
    "snr_db",
    "sdr_db",
    "set_torch_seed",
    "si_sdr_db",
    "split_train_val_tensors",
    "standardize_signal",
    "zero_mean",
]
