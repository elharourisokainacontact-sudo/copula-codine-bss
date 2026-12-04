
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

EPS = 1e-14
DEFAULT_KENDALL_TAU = 0.30
FGM_MAX_KENDALL_TAU = 2.0 / 9.0
AMH_MAX_KENDALL_TAU = 1.0 / 3.0
SUPPORTED_COPULA_FAMILIES = ("fgm", "gaussian", "amh", "gumbel")


def normalize_copula_family(family: str | None) -> str:
    if family is None:
        return "fgm"

    key = str(family).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "normal": "gaussian",
        "gauss": "gaussian",
        "gaussian_copula": "gaussian",
        "ali_mikhail_haq": "amh",
        "ali_mikhail_haq_copula": "amh",
        "gumbal": "gumbel",
    }
    key = aliases.get(key, key)
    if key not in SUPPORTED_COPULA_FAMILIES:
        raise ValueError(
            f"Unsupported copula_family '{family}'. Supported families: {', '.join(SUPPORTED_COPULA_FAMILIES)}."
        )
    return key


def copula_parameter_label(family: str | None) -> str:
    family_key = normalize_copula_family(family)
    return "rho" if family_key == "gaussian" else "theta"


def conservative_theta_limit(n_src: int) -> float:
    if int(n_src) < 2:
        raise ValueError("n_src must be at least 2.")
    return 1.0 / (float(n_src) * float(n_src - 1) / 2.0)


def pairwise_sum_centered_np(centered: np.ndarray) -> np.ndarray:
    sum_centered = np.sum(centered, axis=1)
    sum_sq = np.sum(centered * centered, axis=1)
    return 0.5 * (sum_centered * sum_centered - sum_sq)


def fgm_pairwise_density_np(U: np.ndarray, theta_pair: float) -> np.ndarray:
    centered = 1.0 - 2.0 * U
    pair_sum = pairwise_sum_centered_np(centered)
    return 1.0 + float(theta_pair) * pair_sum


def gaussian_copula_density_np(U: np.ndarray, rho: float) -> np.ndarray:
    U_safe = np.clip(np.asarray(U, dtype=np.float64), EPS, 1.0 - EPS)
    n_src = U_safe.shape[1]
    corr = _equicorrelation_matrix(int(n_src), float(rho))
    inv_corr = np.linalg.inv(corr)
    delta = inv_corr - np.eye(int(n_src), dtype=np.float64)
    z = norm.ppf(U_safe)
    quad = np.einsum("ni,ij,nj->n", z, delta, z)
    det_corr = float(np.linalg.det(corr))
    return np.clip((det_corr ** -0.5) * np.exp(-0.5 * quad), EPS, np.inf)


def amh_copula_density_np(U: np.ndarray, theta: float) -> np.ndarray:
    U_safe = np.clip(np.asarray(U, dtype=np.float64), EPS, 1.0 - EPS)
    if U_safe.shape[1] != 2:
        raise NotImplementedError("AMH density is currently implemented only for D=2.")
    theta = float(theta)
    if not (-1.0 < theta < 1.0):
        raise ValueError("AMH theta must satisfy -1 < theta < 1.")
    u = U_safe[:, 0]
    v = U_safe[:, 1]
    denom = 1.0 - theta * (1.0 - u) * (1.0 - v)
    numer = 1.0 + theta * (u + v + u * v - 2.0) + theta * theta * (1.0 - u) * (1.0 - v)
    return np.clip(numer / np.power(denom, 3), EPS, np.inf)


def gumbel_copula_density_np(U: np.ndarray, theta: float) -> np.ndarray:
    U_safe = np.clip(np.asarray(U, dtype=np.float64), EPS, 1.0 - EPS)
    if U_safe.shape[1] != 2:
        raise NotImplementedError("Gumbel density is currently implemented only for D=2.")
    theta = float(theta)
    if theta < 1.0:
        raise ValueError("Gumbel theta must satisfy theta >= 1.")
    u = U_safe[:, 0]
    v = U_safe[:, 1]
    x = -np.log(u)
    y = -np.log(v)
    a = np.power(x, theta) + np.power(y, theta)
    cdf = np.exp(-np.power(a, 1.0 / theta))
    xy_factor = np.power(x * y, theta - 1.0) / (u * v)
    a_factor = np.power(a, 2.0 / theta - 2.0)
    bracket = 1.0 + (theta - 1.0) * np.power(a, -1.0 / theta)
    return np.clip(cdf * xy_factor * a_factor * bracket, EPS, np.inf)


def copula_density_np(U: np.ndarray, family: str | None, param: float) -> np.ndarray:
    family_key = normalize_copula_family(family)
    if family_key == "fgm":
        return fgm_pairwise_density_np(U, float(param))
    if family_key == "gaussian":
        return gaussian_copula_density_np(U, float(param))
    if family_key == "amh":
        return amh_copula_density_np(U, float(param))
    if family_key == "gumbel":
        return gumbel_copula_density_np(U, float(param))
    raise ValueError(f"Unsupported copula family '{family}'.")


def sample_fgm_copula_np(
    size: int,
    n_src: int,
    theta_pair: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    if rng is None:
        rng = np.random.default_rng()

    theta_limit = conservative_theta_limit(n_src)
    if abs(float(theta_pair)) >= theta_limit:
        raise ValueError(
            f"theta_pair must satisfy abs(theta_pair) < {theta_limit:.6f} for n_src={n_src}."
        )

    max_pair_sum = int(n_src) * int(n_src - 1) / 2.0
    max_density = 1.0 + max_pair_sum * abs(float(theta_pair))
    accepted_chunks: list[np.ndarray] = []
    accepted = 0
    draws = 0

    while accepted < int(size):
        remaining = int(size) - accepted
        proposal_size = max(2048, int(math.ceil(1.5 * remaining * max_density)))
        U_prop = rng.uniform(0.0, 1.0, size=(proposal_size, int(n_src)))
        dens = fgm_pairwise_density_np(U_prop, float(theta_pair))
        if np.any(dens < -1e-12):
            raise RuntimeError("FGM density became negative; reduce theta_pair.")
        keep = rng.uniform(0.0, max_density, size=proposal_size) <= dens
        if np.any(keep):
            accepted_chunks.append(U_prop[keep])
            accepted += int(np.sum(keep))
        draws += proposal_size

    U = np.vstack(accepted_chunks)[: int(size)].astype(np.float64)
    acceptance_rate = float(size / draws)
    return U, acceptance_rate


def _equicorrelation_matrix(n_src: int, rho: float) -> np.ndarray:
    n_src = int(n_src)
    rho = float(rho)
    lower = -1.0 / float(n_src - 1)
    if not (lower < rho < 1.0):
        raise ValueError(
            f"Gaussian equicorrelation requires {-1.0 / float(n_src - 1):.6f} < rho < 1.0 for n_src={n_src}."
        )
    corr = np.full((n_src, n_src), rho, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    return corr


def sample_gaussian_copula_np(
    size: int,
    n_src: int,
    rho: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    if rng is None:
        rng = np.random.default_rng()
    corr = _equicorrelation_matrix(int(n_src), float(rho))
    z = rng.multivariate_normal(mean=np.zeros(int(n_src), dtype=np.float64), cov=corr, size=int(size))
    return np.clip(norm.cdf(z), EPS, 1.0 - EPS).astype(np.float64), 1.0


def amh_kendall_tau(theta: float) -> float:
    theta = float(theta)
    if abs(theta) < 1e-12:
        return 0.0
    if not (-1.0 < theta < 1.0):
        raise ValueError("AMH theta must satisfy -1 < theta < 1.")
    return 1.0 - (2.0 / (3.0 * theta * theta)) * (theta + (1.0 - theta) ** 2 * math.log1p(-theta))


def sample_amh_copula_np(
    size: int,
    n_src: int,
    theta: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    if int(n_src) != 2:
        raise NotImplementedError("AMH sampling is currently implemented only for D=2.")
    if rng is None:
        rng = np.random.default_rng()

    theta = float(theta)
    if not (-1.0 < theta < 1.0):
        raise ValueError("AMH theta must satisfy -1 < theta < 1.")

    u = rng.uniform(0.0, 1.0, size=int(size))
    z = rng.uniform(0.0, 1.0, size=int(size))
    if abs(theta) < 1e-12:
        return np.column_stack([u, z]).astype(np.float64), 1.0

    a = 1.0 - theta + theta * u
    b = theta * (1.0 - u)
    c = 1.0 - theta

    A = z * b * b - theta
    B = 2.0 * z * a * b - c
    C = z * a * a

    v = np.empty_like(u)
    linear_mask = np.abs(A) < 1e-12
    linear_den = B[linear_mask]
    linear_den = np.where(
        np.abs(linear_den) < 1e-12,
        np.where(linear_den >= 0.0, 1e-12, -1e-12),
        linear_den,
    )
    v[linear_mask] = -C[linear_mask] / linear_den

    nonlinear = ~linear_mask
    disc = np.maximum(B[nonlinear] * B[nonlinear] - 4.0 * A[nonlinear] * C[nonlinear], 0.0)
    sqrt_disc = np.sqrt(disc)
    root_1 = (-B[nonlinear] - sqrt_disc) / (2.0 * A[nonlinear])
    root_2 = (-B[nonlinear] + sqrt_disc) / (2.0 * A[nonlinear])
    choose_root_1 = (0.0 <= root_1) & (root_1 <= 1.0)
    v[nonlinear] = np.where(choose_root_1, root_1, root_2)

    U = np.column_stack([u, np.clip(v, EPS, 1.0 - EPS)]).astype(np.float64)
    return U, 1.0


def _sample_positive_stable_np(
    alpha: float,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    alpha = float(alpha)
    if not (0.0 < alpha <= 1.0):
        raise ValueError("Stable index alpha must satisfy 0 < alpha <= 1.")
    if abs(alpha - 1.0) < 1e-12:
        return np.ones(int(size), dtype=np.float64)

    U = rng.uniform(0.0, math.pi, size=int(size))
    W = rng.exponential(scale=1.0, size=int(size))
    term_1 = np.sin(alpha * U) / np.power(np.sin(U), 1.0 / alpha)
    term_2 = np.power(np.sin((1.0 - alpha) * U) / W, (1.0 - alpha) / alpha)
    return np.clip(term_1 * term_2, EPS, np.inf).astype(np.float64)


def sample_gumbel_copula_np(
    size: int,
    n_src: int,
    theta: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    if int(n_src) < 2:
        raise ValueError("n_src must be at least 2.")
    if rng is None:
        rng = np.random.default_rng()

    theta = float(theta)
    if theta < 1.0:
        raise ValueError("Gumbel theta must satisfy theta >= 1.")

    alpha = 1.0 / theta
    frailty = _sample_positive_stable_np(alpha, int(size), rng)
    expo = rng.exponential(scale=1.0, size=(int(size), int(n_src)))
    U = np.exp(-np.power(expo / frailty[:, np.newaxis], alpha))
    return np.clip(U, EPS, 1.0 - EPS).astype(np.float64), 1.0


def kendall_tau_from_copula_param(
    family: str | None,
    param: float,
    n_src: int = 2,
) -> float:
    family_key = normalize_copula_family(family)
    param = float(param)

    if family_key == "fgm":
        return (2.0 / 9.0) * param
    if family_key == "gaussian":
        if not (-1.0 < param < 1.0):
            raise ValueError("Gaussian rho must satisfy -1 < rho < 1.")
        return (2.0 / math.pi) * math.asin(param)
    if family_key == "amh":
        return amh_kendall_tau(param)
    if family_key == "gumbel":
        if param < 1.0:
            raise ValueError("Gumbel theta must satisfy theta >= 1.")
        return 1.0 - 1.0 / param

    raise ValueError(f"Unsupported copula family '{family}'.")


def copula_param_from_kendall_tau(
    family: str | None,
    kendall_tau: float,
    n_src: int = 2,
) -> float:
    family_key = normalize_copula_family(family)
    tau = float(kendall_tau)

    if family_key == "fgm":
        if abs(tau) >= FGM_MAX_KENDALL_TAU:
            raise ValueError(
                f"FGM in D={int(n_src)} only supports |Kendall tau| < {FGM_MAX_KENDALL_TAU:.6f}."
            )
        theta = 4.5 * tau
        theta_limit = conservative_theta_limit(int(n_src))
        if abs(theta) >= theta_limit:
            raise ValueError(
                f"Converted FGM theta={theta:.6f} violates abs(theta) < {theta_limit:.6f} for n_src={int(n_src)}."
            )
        return float(theta)

    if family_key == "gaussian":
        if not (-1.0 < tau < 1.0):
            raise ValueError("Gaussian Kendall tau must satisfy -1 < tau < 1.")
        rho = math.sin(math.pi * tau / 2.0)
        _equicorrelation_matrix(int(n_src), rho)
        return float(rho)

    if family_key == "amh":
        if int(n_src) != 2:
            raise NotImplementedError("AMH parametrisation by Kendall tau is currently implemented only for D=2.")
        if not (-AMH_MAX_KENDALL_TAU < tau < AMH_MAX_KENDALL_TAU):
            raise ValueError(
                f"AMH only supports Kendall tau in (-{AMH_MAX_KENDALL_TAU:.6f}, {AMH_MAX_KENDALL_TAU:.6f})."
            )
        lower = -1.0 + 1e-9 if tau < 0.0 else 1e-9
        upper = -1e-9 if tau < 0.0 else 1.0 - 1e-9
        return float(brentq(lambda theta: amh_kendall_tau(theta) - tau, lower, upper, maxiter=512))

    if family_key == "gumbel":
        if tau < 0.0 or tau >= 1.0:
            raise ValueError("Gumbel Kendall tau must satisfy 0 <= tau < 1.")
        return float(1.0 / (1.0 - tau))

    raise ValueError(f"Unsupported copula family '{family}'.")


def resolve_copula_parameter(
    family: str | None,
    n_src: int,
    param: float | None = None,
    kendall_tau: float | None = None,
) -> tuple[float, float]:
    family_key = normalize_copula_family(family)

    if param is None and kendall_tau is None:
        if family_key == "fgm":
            param = 0.75 * conservative_theta_limit(int(n_src))
        else:
            kendall_tau = DEFAULT_KENDALL_TAU

    if param is None:
        param = copula_param_from_kendall_tau(family_key, float(kendall_tau), n_src=int(n_src))
    tau = kendall_tau_from_copula_param(family_key, float(param), n_src=int(n_src))
    return float(param), float(tau)


def sample_copula_np(
    size: int,
    n_src: int,
    family: str | None = None,
    param: float | None = None,
    kendall_tau: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, float | str]]:
    family_key = normalize_copula_family(family)
    if rng is None:
        rng = np.random.default_rng()

    param_use, tau_use = resolve_copula_parameter(
        family_key,
        int(n_src),
        param=None if param is None else float(param),
        kendall_tau=None if kendall_tau is None else float(kendall_tau),
    )

    if family_key == "fgm":
        U, acceptance = sample_fgm_copula_np(int(size), int(n_src), float(param_use), rng=rng)
    elif family_key == "gaussian":
        U, acceptance = sample_gaussian_copula_np(int(size), int(n_src), float(param_use), rng=rng)
    elif family_key == "amh":
        U, acceptance = sample_amh_copula_np(int(size), int(n_src), float(param_use), rng=rng)
    elif family_key == "gumbel":
        U, acceptance = sample_gumbel_copula_np(int(size), int(n_src), float(param_use), rng=rng)
    else:
        raise ValueError(f"Unsupported copula family '{family_key}'.")

    meta = {
        "family": family_key,
        "param": float(param_use),
        "kendall_tau": float(tau_use),
        "param_name": copula_parameter_label(family_key),
        "acceptance_rate": float(acceptance),
    }
    return U.astype(np.float64), meta


__all__ = [
    "AMH_MAX_KENDALL_TAU",
    "DEFAULT_KENDALL_TAU",
    "EPS",
    "FGM_MAX_KENDALL_TAU",
    "SUPPORTED_COPULA_FAMILIES",
    "amh_copula_density_np",
    "amh_kendall_tau",
    "conservative_theta_limit",
    "copula_density_np",
    "copula_param_from_kendall_tau",
    "copula_parameter_label",
    "fgm_pairwise_density_np",
    "gaussian_copula_density_np",
    "gumbel_copula_density_np",
    "kendall_tau_from_copula_param",
    "normalize_copula_family",
    "pairwise_sum_centered_np",
    "resolve_copula_parameter",
    "sample_amh_copula_np",
    "sample_copula_np",
    "sample_fgm_copula_np",
    "sample_gaussian_copula_np",
    "sample_gumbel_copula_np",
]
