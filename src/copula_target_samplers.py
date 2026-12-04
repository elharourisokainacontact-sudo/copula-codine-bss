
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
from repo_bootstrap import REPO_ROOT


import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


EPS = 1e-12


def normalize_copula_family(family: str | None) -> str:
    key = "independence" if family is None else str(family).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "uniform": "independence",
        "independent": "independence",
        "normal": "gaussian",
        "gauss": "gaussian",
        "ali_mikhail_haq": "amh",
    }
    key = aliases.get(key, key)
    if key not in {"independence", "fgm", "gaussian", "amh", "gumbel"}:
        raise ValueError(f"Unsupported target copula family: {family!r}.")
    return key


def conservative_fgm_limit(n_src: int) -> float:
    if int(n_src) < 2:
        raise ValueError("n_src must be at least 2.")
    return 1.0 / (float(n_src) * float(n_src - 1) / 2.0)


def _fgm_density(u: np.ndarray, theta: float) -> np.ndarray:
    centered = 1.0 - 2.0 * u
    pair_sum = 0.5 * (np.sum(centered, axis=1) ** 2 - np.sum(centered**2, axis=1))
    return 1.0 + float(theta) * pair_sum


def _sample_fgm(size: int, n_src: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    limit = conservative_fgm_limit(n_src)
    if abs(float(theta)) >= limit:
        raise ValueError(f"FGM theta must satisfy |theta| < {limit:.6g} for D={n_src}.")
    max_pairs = float(n_src * (n_src - 1) / 2)
    max_density = 1.0 + max_pairs * abs(float(theta))
    chunks: list[np.ndarray] = []
    accepted = 0
    while accepted < int(size):
        remaining = int(size) - accepted
        proposal_size = max(2048, int(math.ceil(1.5 * remaining * max_density)))
        proposal = rng.uniform(0.0, 1.0, size=(proposal_size, int(n_src)))
        density = _fgm_density(proposal, theta)
        keep = rng.uniform(0.0, max_density, size=proposal_size) <= density
        if np.any(keep):
            chunks.append(proposal[keep])
            accepted += int(np.sum(keep))
    return np.vstack(chunks)[: int(size)].astype(np.float64)


def _equicorrelation_matrix(n_src: int, rho: float) -> np.ndarray:
    lower = -1.0 / float(int(n_src) - 1)
    if not (lower < float(rho) < 1.0):
        raise ValueError(f"Gaussian rho must satisfy {lower:.6g} < rho < 1 for D={n_src}.")
    corr = np.full((int(n_src), int(n_src)), float(rho), dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    return corr


def _sample_gaussian(size: int, n_src: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    corr = _equicorrelation_matrix(n_src, rho)
    z = rng.multivariate_normal(np.zeros(int(n_src)), corr, size=int(size))
    return np.clip(norm.cdf(z), EPS, 1.0 - EPS).astype(np.float64)


def amh_kendall_tau(theta: float) -> float:
    theta = float(theta)
    if abs(theta) < 1e-12:
        return 0.0
    return 1.0 - (2.0 / (3.0 * theta * theta)) * (
        theta + (1.0 - theta) ** 2 * math.log1p(-theta)
    )


def _sample_amh(size: int, n_src: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    if int(n_src) != 2:
        raise NotImplementedError("AMH sampling is implemented only for D=2.")
    theta = float(theta)
    if not (-1.0 < theta < 1.0):
        raise ValueError("AMH theta must satisfy -1 < theta < 1.")
    u = rng.uniform(0.0, 1.0, size=int(size))
    z = rng.uniform(0.0, 1.0, size=int(size))
    if abs(theta) < 1e-12:
        return np.column_stack([u, z]).astype(np.float64)
    a = 1.0 - theta + theta * u
    b = theta * (1.0 - u)
    c = 1.0 - theta
    qa = z * b * b - theta
    qb = 2.0 * z * a * b - c
    qc = z * a * a
    v = np.empty_like(u)
    linear = np.abs(qa) < 1e-12
    v[linear] = -qc[linear] / np.where(np.abs(qb[linear]) < 1e-12, 1e-12, qb[linear])
    nonlinear = ~linear
    disc = np.maximum(qb[nonlinear] ** 2 - 4.0 * qa[nonlinear] * qc[nonlinear], 0.0)
    root_1 = (-qb[nonlinear] - np.sqrt(disc)) / (2.0 * qa[nonlinear])
    root_2 = (-qb[nonlinear] + np.sqrt(disc)) / (2.0 * qa[nonlinear])
    v[nonlinear] = np.where((0.0 <= root_1) & (root_1 <= 1.0), root_1, root_2)
    return np.column_stack([u, np.clip(v, EPS, 1.0 - EPS)]).astype(np.float64)


def _sample_positive_stable(alpha: float, size: int, rng: np.random.Generator) -> np.ndarray:
    if abs(float(alpha) - 1.0) < 1e-12:
        return np.ones(int(size), dtype=np.float64)
    angle = rng.uniform(0.0, math.pi, size=int(size))
    expo = rng.exponential(scale=1.0, size=int(size))
    first = np.sin(alpha * angle) / np.power(np.sin(angle), 1.0 / alpha)
    second = np.power(np.sin((1.0 - alpha) * angle) / expo, (1.0 - alpha) / alpha)
    return np.clip(first * second, EPS, np.inf)


def _sample_gumbel(size: int, n_src: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    theta = float(theta)
    if theta < 1.0:
        raise ValueError("Gumbel theta must satisfy theta >= 1.")
    alpha = 1.0 / theta
    frailty = _sample_positive_stable(alpha, size, rng)
    expo = rng.exponential(scale=1.0, size=(int(size), int(n_src)))
    u = np.exp(-np.power(expo / frailty[:, None], alpha))
    return np.clip(u, EPS, 1.0 - EPS).astype(np.float64)


def copula_param_from_kendall_tau(family: str, tau: float, n_src: int = 2) -> float:
    family = normalize_copula_family(family)
    tau = float(tau)
    if family == "independence":
        return 0.0
    if family == "fgm":
        return 4.5 * tau
    if family == "gaussian":
        return math.sin(math.pi * tau / 2.0)
    if family == "amh":
        lower = 1e-9 if tau >= 0.0 else -1.0 + 1e-9
        upper = 1.0 - 1e-9 if tau >= 0.0 else -1e-9
        return float(brentq(lambda theta: amh_kendall_tau(theta) - tau, lower, upper))
    if family == "gumbel":
        return 1.0 / (1.0 - tau)
    raise ValueError(f"Unsupported family: {family}.")


def kendall_tau_from_copula_param(family: str, param: float) -> float:
    family = normalize_copula_family(family)
    param = float(param)
    if family == "independence":
        return 0.0
    if family == "fgm":
        return (2.0 / 9.0) * param
    if family == "gaussian":
        return (2.0 / math.pi) * math.asin(param)
    if family == "amh":
        return amh_kendall_tau(param)
    if family == "gumbel":
        return 1.0 - 1.0 / param
    raise ValueError(f"Unsupported family: {family}.")


def sample_target_copula(
    size: int,
    n_src: int,
    family: str | None = "independence",
    param: float | None = None,
    kendall_tau: float | None = None,
    seed: int = 0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, float | str]]:
    family_key = normalize_copula_family(family)
    if rng is None:
        rng = np.random.default_rng(int(seed))
    if family_key == "independence":
        param_use = 0.0
        u = rng.uniform(0.0, 1.0, size=(int(size), int(n_src)))
    else:
        if param is None:
            if kendall_tau is None:
                raise ValueError("param or kendall_tau is required for a dependent target copula.")
            param = copula_param_from_kendall_tau(family_key, float(kendall_tau), n_src=n_src)
        param_use = float(param)
        if family_key == "fgm":
            u = _sample_fgm(size, n_src, param_use, rng)
        elif family_key == "gaussian":
            u = _sample_gaussian(size, n_src, param_use, rng)
        elif family_key == "amh":
            u = _sample_amh(size, n_src, param_use, rng)
        else:
            u = _sample_gumbel(size, n_src, param_use, rng)
    tau_use = kendall_tau_from_copula_param(family_key, param_use)
    return u.astype(np.float64), {
        "family": family_key,
        "param": float(param_use),
        "kendall_tau": float(tau_use),
        "param_name": "rho" if family_key == "gaussian" else "theta",
        "seed": int(seed),
    }
