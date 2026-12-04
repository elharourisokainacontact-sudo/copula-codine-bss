
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import time

import numpy as np
from sklearn.decomposition import FastICA

from ._utils import package_result, w_from_centered_output

METHOD_NAME = "FastICA"


def run_fastica(
    X_np: np.ndarray,
    n_components: int | None = None,
    random_state: int = 0,
    max_iter: int = 2000,
    tol: float = 1e-4,
    whiten: str = "unit-variance",
) -> dict[str, object]:
    if n_components is None:
        n_components = X_np.shape[1]

    t0 = time.perf_counter()
    model = FastICA(
        n_components=n_components,
        whiten=whiten,
        random_state=random_state,
        max_iter=max_iter,
        tol=tol,
    )
    Y = model.fit_transform(X_np).astype(np.float64)
    W = w_from_centered_output(X_np, Y)
    elapsed = time.perf_counter() - t0

    return package_result(
        METHOD_NAME,
        Y,
        W,
        elapsed,
        meta={
            "n_components": int(n_components),
            "random_state": int(random_state),
            "max_iter": int(max_iter),
            "tol": float(tol),
            "whiten": whiten,
        },
    )
