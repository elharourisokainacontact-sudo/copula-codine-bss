from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from ._utils import package_result
from .ccca_paper import BOUNDS, Settings, solve
from .ccca_independence import solve_independence

METHOD_NAME = "CCCA 2023 (reconstruction Python)"
INDEPENDENT_METHOD_NAME = "CCCA 2023 (indep., reconstruction Python)"
DEFAULT_CALIBRATION = (
    REPO_ROOT
    / 'artifacts/metrics/revision_20260924/ccca_python_theory/calibration.json'
)


def run_ccca(
    X_np: np.ndarray,
    family: str = "gaussian",
    max_updates: int = 500,
    step: float = 0.01,
    tolerance: float = 1e-6,
    orientation: str = "cdf",
    bandwidth_gradient: str = "adaptive",
    signed_gaussian: bool = True,
    device: str = "cpu",
    calibration_path: str | Path | None = None,
    target_mode: str = "estimated",
    optimizer: str = "gradient_descent",
) -> dict[str, object]:
    x = np.asarray(X_np, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("CCCA requires finite N x 2 observations with N >= 4.")
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("CCCA requires nonconstant observation columns.")
    if family not in BOUNDS:
        raise ValueError(f"Unsupported CCCA copula family: {family}")
    if target_mode not in ("estimated", "independence"):
        raise ValueError("target_mode must be 'estimated' or 'independence'.")
    if target_mode == "independence" and family != "gaussian":
        raise ValueError("Use family='gaussian' for the exact independence target (rho=0).")
    if target_mode == "independence" and calibration_path is not None:
        raise ValueError("An independence target does not use a calibration file.")
    if optimizer not in ("gradient_descent", "lbfgs"):
        raise ValueError("optimizer must be 'gradient_descent' or 'lbfgs'.")
    if optimizer == "lbfgs" and target_mode != "independence":
        raise ValueError("L-BFGS is only supported for the fixed independence target.")
    if isinstance(max_updates, bool) or not isinstance(max_updates, (int, np.integer)) or max_updates < 1:
        raise ValueError("max_updates must be a positive integer.")
    if not np.isfinite(step) or step <= 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("step must be positive and tolerance nonnegative (both finite).")

    if target_mode == "independence":
        path = None
        calibration_bytes = None

        calibration = {"coefficients": [0.0, 0.0, 0.0]}
    else:
        path = DEFAULT_CALIBRATION if calibration_path is None else Path(calibration_path)
        calibration_bytes = path.read_bytes()
        calibration = json.loads(calibration_bytes)[family]
    coefficients = np.asarray(calibration["coefficients"], dtype=np.float64)
    if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
        raise ValueError("CCCA calibration must contain three finite quadratic coefficients.")
    settings = Settings(
        max_updates=int(max_updates), step=float(step), tolerance=float(tolerance),
        orientation=orientation, bandwidth_gradient=bandwidth_gradient,
        signed_gaussian=signed_gaussian, device=str(device),
    )
    target_device = torch.device(device)
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    started = time.perf_counter()
    fit = (solve_independence(x, settings) if optimizer == "lbfgs"
           else solve(x, family, calibration, settings))
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - started
    history = fit["history"]
    return package_result(
        INDEPENDENT_METHOD_NAME if target_mode == "independence" else METHOD_NAME,
        fit["Y"], fit["W"], elapsed,
        history=history,
        loss_hist=[row.get("objective", row.get("objective_before")) for row in history],
        meta={
            **asdict(settings),
            "family": family,
            "target_mode": target_mode,
            "optimizer": optimizer,
            "step": float(step) if optimizer == "gradient_descent" else None,
            **({"optimizer_ftol": 1e-12, "optimizer_maxls": 30,
                "optimizer_maxfun": 10*int(max_updates), "initialization": "identity"}
               if optimizer == "lbfgs" else {}),
            "implementation": "ccca_paper_equation_reconstruction",
            "original_ccca_fidelity_certified": False,
            "calibration_path": str(path) if path is not None else None,
            "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest() if calibration_bytes is not None else None,
            "stop_reason": fit["stop_reason"],
            "attempted_updates": len(history),
            "last_target_parameter": history[-1]["parameter"] if history else None,
            "last_estimated_parameter": history[-1]["parameter"] if history and target_mode == "estimated" else None,
            **{key: fit[key] for key in ("objective_calls", "final_objective", "final_gradient_norm", "optimizer_message") if key in fit},
        },
    )
