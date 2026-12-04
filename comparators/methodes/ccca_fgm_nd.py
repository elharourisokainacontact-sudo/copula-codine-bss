
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import math
import time

import numpy as np
import torch
from scipy.optimize import minimize

from .ccca_paper import kernel_coordinates
from ._utils import package_result


def target_log_density(u, theta):
    d = u.shape[1]
    limit = 2.0 / (d * (d - 1))
    if not np.isfinite(theta) or abs(theta) >= limit:
        raise ValueError('theta must be inside the conservative pairwise FGM bound')
    z = 1 - 2*u
    pair_sum = (z.sum(1).square() - z.square().sum(1))/2
    return torch.log1p(theta * pair_sum)


def objective(x, b, theta):
    u, _, bandwidth = kernel_coordinates(x, b, orientation='cdf')
    delta = (u[:, None, :] - u[None, :, :]) / bandwidth
    log_kernel = -.5 * delta.square().sum(2)
    log_density = (torch.logsumexp(log_kernel, dim=1) - math.log(len(x))
                   - x.shape[1]/2 * math.log(2*math.pi) - bandwidth.log().sum())
    return (log_density - target_log_density(u, theta)).mean()


def run_ccca_fgm_nd(x, theta, max_updates=500, tolerance=1e-6, device='cuda'):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError('Expected finite N x D observations, N >= 4, D >= 2')
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError('Constant input margin')
    if max_updates < 1 or tolerance <= 0:
        raise ValueError('Invalid optimizer budget')
    d = x.shape[1]
    xt = torch.tensor(x, dtype=torch.float64, device=device)
    target_log_density(torch.full((1, d), .5, dtype=xt.dtype, device=device), theta)
    history = []
    calls = 0
    last = {}
    if xt.is_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()

    def value_gradient(flat):
        nonlocal calls, last
        b = torch.tensor(flat.reshape(d, d), dtype=xt.dtype, device=device, requires_grad=True)
        loss = objective(xt, b, theta)
        gradient, = torch.autograd.grad(loss, b)
        val, grad = float(loss.detach()), gradient.detach().cpu().numpy().ravel()
        if not np.isfinite(val) or not np.isfinite(grad).all():
            raise ArithmeticError('Nonfinite objective or gradient')
        calls += 1
        last = {'flat': flat.copy(), 'objective': val, 'gradient': grad.copy()}
        return val, grad

    def record(flat):
        if not np.array_equal(flat, last.get('flat')):
            value_gradient(flat)
        history.append({'update': len(history)+1, 'objective': last['objective'],
                        'gradient_norm': float(np.linalg.norm(last['gradient']))})

    result = minimize(value_gradient, np.eye(d).ravel(), jac=True, method='L-BFGS-B',
                      callback=record, options={'maxiter': int(max_updates),
                      'maxfun': 10*int(max_updates), 'gtol': tolerance,
                      'ftol': 1e-12, 'maxls': 30})
    w = result.x.reshape(d, d)
    if not np.isfinite(w).all() or np.linalg.cond(w) > 1e10:
        raise ArithmeticError('Invalid or near-singular final separator')
    if xt.is_cuda:
        torch.cuda.synchronize()
    if result.success:
        stop = 'gradient_tolerance' if np.max(np.abs(result.jac)) <= tolerance else 'objective_tolerance'
    else:
        stop = 'budget_limit' if result.status == 1 else 'optimizer_failure'
    return package_result('CCCA-FGM-ND (adapted, known theta)', x @ w.T, w,
        time.perf_counter()-started, history=history,
        meta={'converged': bool(result.success), 'stop_reason': stop,
              'attempted_updates': int(result.nit), 'objective_calls': calls,
              'final_objective': float(result.fun),
              'final_gradient_norm': float(np.linalg.norm(result.jac)),
              'final_gradient_max_abs': float(np.max(np.abs(result.jac))),
              'separator_condition': float(np.linalg.cond(w)),
              'optimizer_message': str(result.message),
              'original_ccca_fidelity_certified': False})
