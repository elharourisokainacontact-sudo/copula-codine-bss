
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


from typing import Any

import numpy as np
import torch

EPS = 1e-14


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def w_from_centered_output(X_np: np.ndarray, Y_np: np.ndarray) -> np.ndarray:
    Xc = X_np - np.mean(X_np, axis=0, keepdims=True)
    wt = np.linalg.pinv(Xc) @ Y_np
    return wt.T.astype(np.float64)


def package_result(name: str, Y: np.ndarray, W: np.ndarray, elapsed: float, **extra: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": name,
        "Y": Y.astype(np.float64),
        "W": W.astype(np.float64),
        "elapsed": float(elapsed),
    }
    result.update(extra)
    return result


def build_notebook_only_runner(method_name: str):
    def _runner(*args: Any, **kwargs: Any):
        raise NotImplementedError(
            f"{method_name} is not implemented as standalone Python yet. "
            "Only the benchmark-ready wrappers extracted into this folder are available."
        )

    _runner.__name__ = f"run_{method_name.lower().replace('-', '_')}"
    return _runner
