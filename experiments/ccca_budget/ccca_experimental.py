from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = REPO_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from methodes.ccca_blocked import loss_gradient                


def run_ccca_variant(x: np.ndarray, family: str, target_mode: str = "known_parameter",
                     theta: float | None = None, max_updates: int = 500, step: float = 0.01,
                     tolerance: float = 1e-6, orientation: str = "cdf",
                     bandwidth_gradient: str = "adaptive", block_size: int = 2048,
                     device: str = "cpu", torch_dtype: str = "float64", observer=None, continue_after_tolerance: bool = False) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("CCCA reconstruction requires finite N x 2 observations")
    calib_hash = None
    if target_mode == "known_parameter":
        if theta is None or not np.isfinite(theta):
            raise ValueError("Known-parameter mode requires the protocol parameter")
    else:
        raise ValueError(target_mode)

    if torch_dtype not in ("float32", "float64"):
        raise ValueError(torch_dtype)
    xt = torch.tensor(x, dtype=getattr(torch, torch_dtype), device=device)
    b = torch.eye(2, dtype=xt.dtype, device=device)
    if xt.is_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    history, stop = [], "update_cap"
    training_elapsed = 0.0
    first_tolerance_update = None
    for k in range(1, max_updates + 1):
        tick = time.perf_counter()
        coord, raw_parameter = None, float(theta)
        parameter = float(theta)
        value, gradient = loss_gradient(xt, b, family, parameter, block_size,
                                        orientation, bandwidth_gradient)
        candidate = b - step * gradient
        if not torch.isfinite(candidate).all() or not torch.isfinite(value):
            stop = "nonfinite_failure"
            break
        condition = float(torch.linalg.cond(candidate))
        change = float(torch.linalg.vector_norm(candidate - b))
        history.append(dict(update=k, objective_before=float(value), parameter=parameter,
                            raw_parameter=raw_parameter, parameter_coordinate=coord,
                            update_norm=change, condition=condition,
                            gradient_norm=float(torch.linalg.vector_norm(gradient))))
        if not np.isfinite(condition) or condition > 1e10:
            stop = "singular_failure"
            break
        b = candidate
        if xt.is_cuda:
            torch.cuda.synchronize()
        training_elapsed += time.perf_counter() - tick
        if change < tolerance and first_tolerance_update is None:
            first_tolerance_update = k
        if observer is not None:
            observer(k, b, history[-1], training_elapsed, first_tolerance_update)
        if change < tolerance and not continue_after_tolerance:
            stop = "separator_tolerance"
            break
    if xt.is_cuda:
        torch.cuda.synchronize()
    elapsed = training_elapsed
    w = b.cpu().numpy()
    label = "known theta"
    return dict(name=f"CCCA 2024 ({label})", Y=x @ w.T, W=w, elapsed=elapsed, history=history,
                meta=dict(family=family, target_mode=target_mode, step=step,
                          max_updates=max_updates, tolerance=tolerance, orientation=orientation,
                          bandwidth_gradient=bandwidth_gradient, block_size=block_size,
                          calibration_sha256=calib_hash, stop_reason=stop,
                          attempted_updates=len(history),
                          first_tolerance_update=first_tolerance_update,
                          experimental_continuation=continue_after_tolerance,
                          last_parameter=history[-1]["parameter"] if history else None,
                          torch_dtype=torch_dtype, device=str(device),
                          original_ccca_fidelity_certified=False, selection="last iterate"))
