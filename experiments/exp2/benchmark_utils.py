
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


if __package__ in (None, ""):
    import sys
    from pathlib import Path
    _project_root = str(Path(__file__).resolve().parents[1])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from bss_metrics import (
    corr_abs, mse_scaled, snr_db, align_perm,
    evaluate_sources, metric_fields, retain_evaluation,
)


import math

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = 1e-14


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x)) / (np.std(x) + EPS)


def standardize_with_params(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    mu = float(np.mean(x))
    sd = float(np.std(x) + EPS)
    return (x - mu) / sd, mu, sd


def generate_source_by_index(
    idx: int,
    n_samples: int,
    time_axis: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    kind = idx % 10
    freq = 0.004 + 0.0015 * (idx + 1)
    phase = rng.uniform(0.0, 2.0 * np.pi)

    if kind == 0:
        src = rng.laplace(0.0, 1.0, n_samples)
    elif kind == 1:
        src = np.tanh(0.8 * rng.standard_normal(n_samples) + 0.4 * np.sin(2.0 * np.pi * freq * time_axis + phase))
    elif kind == 2:
        src = rng.standard_t(df=3 + (idx % 4), size=n_samples)
    elif kind == 3:
        src = rng.uniform(-1.0, 1.0, n_samples) + 0.2 * np.sin(2.0 * np.pi * freq * time_axis + phase)
    elif kind == 4:
        src = np.sign(np.sin(2.0 * np.pi * freq * time_axis + phase)) + 0.25 * rng.standard_normal(n_samples)
    elif kind == 5:
        df = 2 + (idx % 5)
        src = rng.chisquare(df=df, size=n_samples) - df
    elif kind == 6:
        src = rng.logistic(0.0, 1.0, n_samples)
    elif kind == 7:
        gate = rng.uniform(0.0, 1.0, n_samples) < 0.6
        src = np.where(gate, rng.normal(-2.0, 0.45, n_samples), rng.normal(1.7, 0.8, n_samples))
    elif kind == 8:
        saw = 2.0 * ((freq * time_axis + phase / (2.0 * np.pi)) % 1.0) - 1.0
        src = saw + 0.12 * rng.standard_normal(n_samples)
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_samples)
        src = signs * (rng.exponential(scale=1.0, size=n_samples) - 1.0)
        src = src + 0.15 * np.sin(2.0 * np.pi * freq * time_axis + phase)

    return standardize(src.astype(np.float64))


def build_base_sources(n_samples: int, n_src: int, rng: np.random.Generator) -> np.ndarray:
    time_axis = np.arange(n_samples, dtype=np.float64)
    cols = [generate_source_by_index(i, n_samples, time_axis, rng) for i in range(n_src)]
    return np.column_stack(cols).astype(np.float64)


def fgm_theta_limit(n_src: int) -> float:
    if n_src < 2:
        raise ValueError("n_src must be at least 2.")
    return 1.0 / (n_src * (n_src - 1) / 2.0)


def pairwise_sum_centered_np(centered: np.ndarray) -> np.ndarray:
    sum_centered = np.sum(centered, axis=1)
    sum_sq = np.sum(centered * centered, axis=1)
    return 0.5 * (sum_centered * sum_centered - sum_sq)


def fgm_pairwise_density_np(U: np.ndarray, theta_pair: float) -> np.ndarray:
    centered = 1.0 - 2.0 * U
    pair_sum = pairwise_sum_centered_np(centered)
    return 1.0 + theta_pair * pair_sum


def sample_fgm_copula_np(
    size: int,
    n_src: int,
    theta_pair: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    theta_limit = fgm_theta_limit(n_src)
    if abs(theta_pair) >= theta_limit:
        raise ValueError(
            f"copula_theta must satisfy abs(copula_theta) < {theta_limit:.6f} for n_src={n_src}."
        )

    max_pair_sum = n_src * (n_src - 1) / 2.0
    max_density = 1.0 + max_pair_sum * abs(theta_pair)
    accepted_chunks = []
    accepted = 0
    draws = 0

    while accepted < size:
        remaining = size - accepted
        proposal_size = max(2048, int(math.ceil(1.5 * remaining * max_density)))
        u_prop = rng.uniform(0.0, 1.0, size=(proposal_size, n_src))
        dens = fgm_pairwise_density_np(u_prop, theta_pair)
        if np.any(dens < -1e-12):
            raise RuntimeError("FGM density became negative; reduce copula_theta.")

        keep = rng.uniform(0.0, max_density, size=proposal_size) <= dens
        if np.any(keep):
            accepted_chunks.append(u_prop[keep])
            accepted += int(np.sum(keep))
        draws += proposal_size

    u_samples = np.vstack(accepted_chunks)[:size].astype(np.float64)
    acceptance_rate = float(size / draws)
    return u_samples, acceptance_rate


def introduce_copula_dependence(
    sources: np.ndarray,
    rng: np.random.Generator,
    copula_theta: float = 0.3,
) -> np.ndarray:
    n_samples, n_src = sources.shape
    if n_src < 2:
        return sources.astype(np.float64)

    uniform_correlated, _ = sample_fgm_copula_np(
        n_samples,
        n_src=n_src,
        theta_pair=float(copula_theta),
        rng=rng,
    )

    dependent_sources = np.zeros_like(sources)
    for j in range(n_src):
        sorted_values = np.sort(sources[:, j])
        ranks = np.argsort(np.argsort(uniform_correlated[:, j], kind="mergesort"), kind="mergesort")
        dependent_sources[:, j] = sorted_values[ranks]

    return dependent_sources.astype(np.float64)


def build_dependent_sources(
    n_samples: int,
    n_src: int,
    rng: np.random.Generator,
    copula_theta: float = 0.3,
) -> np.ndarray:
    sources = build_base_sources(n_samples, n_src, rng)
    dependent_sources = introduce_copula_dependence(sources, rng, copula_theta=copula_theta)
    return dependent_sources.astype(np.float64)


def make_dense_mixing_matrix(
    n_src: int,
    rng: np.random.Generator,
    cond_max: float = 25.0,
    max_tries: int = 256,
) -> np.ndarray:
    for _ in range(max_tries):
        mixing = np.eye(n_src, dtype=np.float64) + 0.45 * rng.uniform(-1.0, 1.0, size=(n_src, n_src))
        diag_boost = 1.0 + 0.25 * rng.uniform(-1.0, 1.0, size=n_src)
        np.fill_diagonal(mixing, diag_boost)
        cond = np.linalg.cond(mixing)
        if np.isfinite(cond) and cond < cond_max:
            return mixing.astype(np.float64)
    raise RuntimeError(f"Could not build a well-conditioned {n_src}x{n_src} mixing matrix.")


def whiten_observations_np(
    x_np: np.ndarray,
    a_eff_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_centered = x_np - np.mean(x_np, axis=0, keepdims=True)
    cov = np.cov(x_centered, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    whitener = evecs @ np.diag(1.0 / np.sqrt(evals + EPS)) @ evecs.T
    x_white_np = (x_centered @ whitener.T).astype(np.float64)
    a_white_np = (whitener @ a_eff_np).astype(np.float64)
    return x_white_np, a_white_np, whitener.astype(np.float64), evals.astype(np.float64)


def pairwise_abs_corr_matrix(y_est: np.ndarray, s_ref: np.ndarray) -> np.ndarray:
    n_src = s_ref.shape[1]
    cost = np.zeros((n_src, n_src), dtype=np.float64)
    for i in range(n_src):
        for j in range(n_src):
            cost[i, j] = -corr_abs(y_est[:, i], s_ref[:, j])
    return cost


def best_assignment_by_abs_corr(y_est: np.ndarray, s_ref: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    return align_perm(y_est, s_ref)


def permute_rows(w: np.ndarray, perm: tuple[int, ...] | None) -> np.ndarray:
    if perm is None:
        return w
    return w[np.array(perm), :]


def amari_error(w_est: np.ndarray, a_true: np.ndarray) -> float:
    prod = np.abs(w_est @ a_true)
    rows, cols = prod.shape
    if rows != cols:
        raise ValueError("Amari: matrices must be square.")
    row_terms = [(np.sum(row / (np.max(row) + EPS)) - 1.0) for row in prod]
    col_terms = [(np.sum(col / (np.max(col) + EPS)) - 1.0) for col in prod.T]
    value = (np.sum(row_terms) + np.sum(col_terms)) / (2.0 * rows * (rows - 1) + EPS)
    return float(max(0.0, value))


def amari_on(w_est: np.ndarray, a_true: np.ndarray, perm: tuple[int, ...] | None = None) -> float:
    return amari_error(permute_rows(w_est, perm), a_true)


def evaluate_method(
    name: str, y: np.ndarray, w_est: np.ndarray,
    s_np: np.ndarray, a_eff_np: np.ndarray,
) -> dict[str, object]:
    metrics = evaluate_sources(y, s_np)
    return {
        "Method": name,
        "SNR(dB)": metrics["mean_snr_db"],
        "|r|": metrics["mean_abs_corr"],
        "MSE": metrics["mean_mse"],
        "Amari": amari_on(w_est, a_eff_np, perm=metrics["perm"]),
        "perm": metrics["perm"],
        **metric_fields(metrics),
        "meta.evaluation_artifact": retain_evaluation(name, y, s_np, w_est, a_eff_np),
    }


__all__ = [
    "EPS",
    "build_base_sources",
    "build_dependent_sources",
    "evaluate_method",
    "fgm_theta_limit",
    "introduce_copula_dependence",
    "make_dense_mixing_matrix",
    "standardize",
    "standardize_with_params",
    "whiten_observations_np",
]
