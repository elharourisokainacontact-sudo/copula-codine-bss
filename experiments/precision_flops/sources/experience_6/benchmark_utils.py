
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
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


import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau, spearmanr

from copula_target_samplers import sample_target_copula

EPS = 1e-14

SOURCE_PROFILE_TO_INDICES = {
    "laplace_tanh": (0, 1),
    "student_bpsk": (2, 4),
    "uniform_saw": (3, 8),
    "logistic_bimodal": (6, 7),
}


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


def resolve_source_profile_indices(source_profile: str) -> tuple[int, int]:
    key = str(source_profile).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in SOURCE_PROFILE_TO_INDICES:
        available = ", ".join(sorted(SOURCE_PROFILE_TO_INDICES))
        raise ValueError(f"Unknown source_profile '{source_profile}'. Available profiles: {available}")
    return SOURCE_PROFILE_TO_INDICES[key]


def build_source_profile_sources(
    n_samples: int,
    source_profile: str,
    rng: np.random.Generator,
) -> np.ndarray:
    idx_1, idx_2 = resolve_source_profile_indices(source_profile)
    time_axis = np.arange(int(n_samples), dtype=np.float64)
    cols = [
        generate_source_by_index(idx_1, int(n_samples), time_axis, rng),
        generate_source_by_index(idx_2, int(n_samples), time_axis, rng),
    ]
    return np.column_stack(cols).astype(np.float64)


def introduce_copula_dependence(
    sources: np.ndarray,
    rng: np.random.Generator,
    copula_family: str,
    copula_param: float | None = None,
    copula_kendall_tau: float | None = None,
) -> tuple[np.ndarray, dict[str, float | str]]:
    n_samples, n_src = sources.shape
    if n_src < 2:
        raise ValueError("At least two sources are required.")

    U_np, copula_meta = sample_target_copula(
        size=int(n_samples),
        n_src=int(n_src),
        family=copula_family,
        param=None if copula_param is None else float(copula_param),
        kendall_tau=None if copula_kendall_tau is None else float(copula_kendall_tau),
        rng=rng,
    )

    dependent_sources = np.zeros_like(sources)
    for j in range(n_src):
        sorted_values = np.sort(sources[:, j])
        ranks = np.argsort(np.argsort(U_np[:, j], kind="mergesort"), kind="mergesort")
        dependent_sources[:, j] = sorted_values[ranks]

    return dependent_sources.astype(np.float64), copula_meta


def build_dependent_sources(
    n_samples: int,
    source_profile: str,
    rng: np.random.Generator,
    copula_family: str,
    copula_param: float | None = None,
    copula_kendall_tau: float | None = None,
) -> tuple[np.ndarray, dict[str, float | str]]:
    sources = build_source_profile_sources(int(n_samples), source_profile, rng)
    return introduce_copula_dependence(
        sources,
        rng,
        copula_family=copula_family,
        copula_param=copula_param,
        copula_kendall_tau=copula_kendall_tau,
    )


def summarize_source_dependence(s_np: np.ndarray) -> dict[str, float]:
    corr_12 = float(np.corrcoef(s_np[:, 0], s_np[:, 1])[0, 1])
    spear_12 = float(spearmanr(s_np[:, 0], s_np[:, 1]).statistic)
    kend_12 = float(kendalltau(s_np[:, 0], s_np[:, 1]).statistic)
    return {
        "src_num_pairs": 1.0,
        "src_pair_corr_mean": corr_12,
        "src_pair_corr_abs_mean": abs(corr_12),
        "src_pair_corr_max_abs": abs(corr_12),
        "src_pair_spearman_mean": spear_12,
        "src_pair_spearman_abs_mean": abs(spear_12),
        "src_pair_kendall_mean": kend_12,
        "src_pair_kendall_abs_mean": abs(kend_12),
    }


def make_dense_mixing_matrix(
    n_src: int,
    rng: np.random.Generator,
    cond_max: float = 25.0,
    max_tries: int = 256,
) -> np.ndarray:
    for _ in range(int(max_tries)):
        mixing = np.eye(int(n_src), dtype=np.float64) + 0.45 * rng.uniform(-1.0, 1.0, size=(int(n_src), int(n_src)))
        diag_boost = 1.0 + 0.25 * rng.uniform(-1.0, 1.0, size=int(n_src))
        np.fill_diagonal(mixing, diag_boost)
        cond = np.linalg.cond(mixing)
        if np.isfinite(cond) and cond < float(cond_max):
            return mixing.astype(np.float64)
    raise RuntimeError(f"Could not build a well-conditioned {int(n_src)}x{int(n_src)} mixing matrix.")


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
    "SOURCE_PROFILE_TO_INDICES",
    "build_dependent_sources",
    "build_source_profile_sources",
    "evaluate_method",
    "introduce_copula_dependence",
    "make_dense_mixing_matrix",
    "resolve_source_profile_indices",
    "standardize",
    "standardize_with_params",
    "summarize_source_dependence",
    "whiten_observations_np",
]
