from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import time

import numpy as np
from scipy.stats import rankdata
from .ecopica_exact_search import exact_interval_search


def _whiten(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc = x - x.mean(0, keepdims=True)
    evals, evecs = np.linalg.eigh(np.cov(xc, rowvar=False))
    w = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    return xc @ w.T, w


def _rot(phi: float) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


class EcopicaStatistic:

    def __init__(self, T: int, n: int = 2, sigma: float = 0.25):
        self.T, self.n, self.sigma = T, n, sigma
        g = np.arange(1, T + 1) / T
        k1 = np.exp(-(g[:, None] - g[None, :]) ** 2 / (2 * sigma ** 2))
        self.row = k1.sum(1)                      
        self.v3 = (k1.sum() / T ** 2) ** n
        v1 = np.mean(k1 ** n)                     
        v2 = np.sum(self.row ** n) / T ** (n + 1)
        self.b = v1 - 2 * v2 + self.v3

    def __call__(self, y: np.ndarray) -> float:
        T, n, s2 = self.T, self.n, self.sigma ** 2
        r = np.column_stack([rankdata(y[:, j], method="ordinal") for j in range(n)]).astype(int)
        u = r / T
        diff2 = sum((u[:, j, None] - u[None, :, j]) ** 2 for j in range(n))
        s1 = np.exp(-diff2 / (2 * s2)).mean()
        s2t = np.sum(np.prod(self.row[r - 1], axis=1)) / T ** (n + 1)
        a = s1 - 2 * s2t + self.v3
        return float(np.sqrt(max(a, 0.0) / self.b))


def ecopica_objective(z: np.ndarray, phi: float, stat: EcopicaStatistic) -> float:
    y = z @ _rot(phi).T
    T = stat.T
    nb = len(y) // T
    vals = [stat(y[i * T:(i + 1) * T]) for i in range(nb)]
    rest = len(y) - nb * T
    if rest >= T // 2:                           
        vals.append(EcopicaStatistic(rest, stat.n, stat.sigma)(y[nb * T:]))
    return float(np.mean(vals))


def run_ecopica(x: np.ndarray, batch_size: int = 250, sigma: float = 0.25) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("This ECOPICA-style implementation is bivariate.")
    started = time.perf_counter()
    z, w = _whiten(x)
    stat = EcopicaStatistic(min(batch_size, len(z)), 2, sigma)
    search = exact_interval_search(z, stat, EcopicaStatistic, ecopica_objective)
    phi = search["angle"]
    w_total = _rot(phi) @ w
    elapsed = time.perf_counter() - started
    xc = x - x.mean(0, keepdims=True)
    return dict(name="ECOPICA 2024 (empirical-copula independence)", Y=xc @ w_total.T,
                W=w_total, elapsed=elapsed,
                meta=dict(batch_size=batch_size, sigma=sigma,
                          final_angle=phi, final_statistic=search["value"],
                          optimizer="exact search over rank-change intervals (D=2)",
                          parameterization="whitening + rotation", **search["meta"]))
