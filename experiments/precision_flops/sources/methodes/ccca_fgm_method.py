from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import math
import time
import numpy as np
from scipy.optimize import minimize
import torch

from ._utils import package_result
from .ccca_paper import kernel_coordinates

METHOD_NAME = 'CCCA 2023 (extension FGM, theta connu)'


def fgm_log_density(u, theta):
    if not np.isfinite(theta) or not -1 < theta < 1:
        raise ValueError('FGM theta must be finite and strictly between -1 and 1.')
    return torch.log1p(float(theta) * (1-2*u).prod(dim=1))


def objective(x, b, theta):
    u, h, H = kernel_coordinates(x, b, orientation='cdf')
    delta = (u[:, None, :] - u[None, :, :]) / H
    log_kernel = -.5 * delta.square().sum(2)
    log_estimate = (torch.logsumexp(log_kernel, dim=1) - math.log(len(x))
                    - math.log(2*math.pi) - torch.log(H).sum())
    return (log_estimate - fgm_log_density(u, theta)).mean()


def run_ccca_fgm(X_np, theta_pair, max_updates=500, tolerance=1e-6, device='cpu'):
    x = np.asarray(X_np, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError('CCCA-FGM requires finite N x 2 observations, N >= 4.')
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError('CCCA-FGM requires nonconstant margins.')
    if not np.isfinite(theta_pair) or not -1 < theta_pair < 1:
        raise ValueError('theta_pair must be finite and strictly between -1 and 1.')
    if isinstance(max_updates, bool) or not isinstance(max_updates, (int, np.integer)) or max_updates < 1:
        raise ValueError('max_updates must be a positive integer.')
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('tolerance must be finite and nonnegative.')
    target_device = torch.device(device)
    if target_device.type == 'cuda':
        torch.cuda.synchronize(target_device)
    started = time.perf_counter()
    xt = torch.tensor(x, dtype=torch.float64, device=target_device)
    history, calls, last = [], 0, {}

    def value_gradient(flat):
        nonlocal calls, last
        b = torch.tensor(flat.reshape(2, 2), dtype=torch.float64,
                         device=target_device, requires_grad=True)
        loss = objective(xt, b, theta_pair)
        derivative, = torch.autograd.grad(loss, b)
        value = float(loss.detach())
        gradient = derivative.detach().cpu().numpy().ravel()
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ArithmeticError('Nonfinite CCCA-FGM objective or gradient.')
        calls += 1
        last = dict(flat=flat.copy(), objective=value, gradient=gradient.copy())
        return value, gradient

    def record(flat):
        if not np.array_equal(flat, last.get('flat')):
            value_gradient(flat)
        history.append(dict(update=len(history)+1, objective=last['objective'],
                            parameter=float(theta_pair), objective_calls=calls,
                            gradient_norm=float(np.linalg.norm(last['gradient'])),
                            condition=float(np.linalg.cond(flat.reshape(2, 2)))))

    result = minimize(value_gradient, np.eye(2).ravel(), jac=True, method='L-BFGS-B',
                      callback=record, options=dict(maxiter=int(max_updates),
                      maxfun=10*int(max_updates), gtol=float(tolerance), ftol=1e-12, maxls=30))
    w = result.x.reshape(2, 2)
    if not np.isfinite(w).all() or np.linalg.cond(w) > 1e10:
        raise ArithmeticError('Invalid final CCCA-FGM separator.')
    if result.success:
        stop = 'gradient_tolerance' if np.max(np.abs(result.jac)) <= tolerance else 'objective_tolerance'
    else:
        stop = 'update_cap' if result.nit >= max_updates else 'optimizer_failure'
    if target_device.type == 'cuda':
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter()-started
    return package_result(
        METHOD_NAME, x@w.T, w, elapsed, history=history,
        loss_hist=[row['objective'] for row in history],
        meta=dict(family='fgm', theta_pair=float(theta_pair),
                  target_mode='known_parameter', parameter_source='experiment_protocol',
                  implementation='ccca_direct_kde_fgm_extension',
                  original_ccca_fidelity_certified=False, optimizer='lbfgs',
                  initialization='identity', orientation='cdf', bandwidth_gradient='adaptive',
                  max_updates=int(max_updates), tolerance=float(tolerance), optimizer_ftol=1e-12,
                  optimizer_maxfun=10*int(max_updates), optimizer_maxls=30,
                  device=str(target_device), torch_dtype='float64',
                  stop_reason=stop, attempted_updates=int(result.nit), objective_calls=calls,
                  final_objective=float(result.fun), final_gradient_norm=float(np.linalg.norm(result.jac)),
                  optimizer_message=str(result.message)),
    )
