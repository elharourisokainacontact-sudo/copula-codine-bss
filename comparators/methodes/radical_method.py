
from __future__ import annotations

import math
import time

import numpy as np
from numpy.linalg import svd

from ._utils import EPS, package_result

METHOD_NAME = "RADICAL"


def vasicekm(v: np.ndarray, m: int) -> float:
    vals = np.sort(v)
    gaps = vals[m:] - vals[:-m]
    return float(np.sum(np.log(gaps + 1e-300)))


def radical_opt_theta(
    x: np.ndarray,
    stdev: float,
    m: int,
    reps: int,
    K: int,
    rng: np.random.Generator,
):
    d, N = x.shape
    if reps == 1:
        x_aug = x.copy()
    else:
        noise = rng.normal(size=(d, N * reps)) * stdev
        x_aug = np.repeat(x, reps, axis=1) + noise

    ent = np.zeros(K)
    for idx in range(K):
        theta = (idx / (K - 1)) * (math.pi / 2) - (math.pi / 4)
        c = math.cos(theta)
        s = math.sin(theta)
        R = np.array([[c, -s], [s, c]])
        rot_pts = R @ x_aug
        e = 0.0
        for j in range(d):
            e += vasicekm(rot_pts[j, :], m)
        ent[idx] = e

    ind = int(np.argmin(ent))
    theta_star = (ind / (K - 1)) * (math.pi / 2) - (math.pi / 4)
    c = math.cos(theta_star)
    s = math.sin(theta_star)
    return theta_star, np.array([[c, -s], [s, c]])


def radical(
    X: np.ndarray,
    seed: int | None = 0,
    K: int = 50,
    reps: int = 10,
    stdev: float = 0.175,
):
    rng = np.random.default_rng(seed)
    dim, N = X.shape
    X = X - X.mean(axis=1, keepdims=True)
    m = int(math.floor(math.sqrt(N)))

    covX = np.cov(X)
    U, S, Vt = svd(covX)
    V = Vt.T
    Dhi = np.diag(1.0 / np.sqrt(S + EPS))
    Wh = V @ Dhi @ U.T
    Xw = Wh @ X

    total = np.eye(dim)
    xcur = Xw.copy()
    for i in range(dim - 1):
        for j in range(i + 1, dim):
            sub = np.vstack((xcur[i, :], xcur[j, :]))
            theta, _ = radical_opt_theta(sub, stdev, m, reps, K, rng)
            c = math.cos(theta)
            s = math.sin(theta)
            G = np.eye(dim)
            G[i, i] = c
            G[i, j] = -s
            G[j, i] = s
            G[j, j] = c
            total = G @ total
            xcur = total @ Xw

    W = total @ Wh
    Y = W @ X
    return Y, W


def run_radical(
    X_np: np.ndarray,
    seed: int | None = 0,
    K: int = 50,
    reps: int = 10,
    stdev: float = 0.175,
) -> dict[str, object]:
    t0 = time.perf_counter()

    X_sensors = X_np.T
    Y_t, W = radical(X_sensors, seed=seed, K=K, reps=reps, stdev=stdev)
    Y = Y_t.T.astype(np.float64)
    elapsed = time.perf_counter() - t0

    return package_result(
        METHOD_NAME,
        Y,
        W.astype(np.float64),
        elapsed,
        meta={"seed": seed, "K": K, "reps": reps, "stdev": stdev},
    )
