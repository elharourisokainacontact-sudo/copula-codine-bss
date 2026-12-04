
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from dataclasses import asdict

import numpy as np
from scipy.optimize import minimize
import torch

from . import ccca_paper


def solve_independence(x, settings):
    if settings.bandwidth_gradient != 'adaptive':
        raise ValueError('L-BFGS requires the complete adaptive-bandwidth gradient.')
    if settings.orientation not in ('cdf', 'paper_survival'):
        raise ValueError(settings.orientation)
    x = np.asarray(x, dtype=np.float64)
    xt = torch.tensor(x, dtype=torch.float64, device=settings.device)
    history = []
    calls = 0
    last = {}

    def value_gradient(flat):
        nonlocal calls, last
        b = torch.tensor(flat.reshape(2, 2), dtype=torch.float64,
                         device=settings.device, requires_grad=True)
        value, h, H = ccca_paper.objective(xt, b, 'gaussian', 0., settings.orientation)
        gradient, = torch.autograd.grad(value, b)
        val = float(value.detach())
        grad = gradient.detach().cpu().numpy().ravel()
        if not np.isfinite(val) or not np.isfinite(grad).all():
            raise ArithmeticError('Nonfinite CCCA objective/gradient during L-BFGS.')
        calls += 1
        last = dict(flat=flat.copy(), objective=val, gradient=grad.copy(),
                    h=h.detach().cpu().tolist(), H=H.detach().cpu().tolist())
        return val, grad

    def record(flat):

        if not np.array_equal(flat, last.get('flat')):
            value_gradient(flat)
        history.append(dict(update=len(history)+1, objective=last['objective'],
                            parameter=0., gradient_norm=float(np.linalg.norm(last['gradient'])),
                            condition=float(np.linalg.cond(flat.reshape(2, 2))),
                            h=last['h'], H=last['H'], objective_calls=calls))

    result = minimize(
        value_gradient, np.eye(2).ravel(), jac=True, method='L-BFGS-B', callback=record,
        options=dict(maxiter=settings.max_updates, maxfun=10*settings.max_updates,
                     gtol=settings.tolerance, ftol=1e-12, maxls=30),
    )
    if not np.array_equal(result.x, last.get('flat')):
        value_gradient(result.x)
    w = result.x.reshape(2, 2)
    if not np.isfinite(w).all() or np.linalg.cond(w) > 1e10:
        raise ArithmeticError('Invalid final CCCA separator.')
    if result.success:
        stop = ('gradient_tolerance' if np.max(np.abs(result.jac)) <= settings.tolerance
                else 'objective_tolerance')
    else:
        stop = 'update_cap' if result.nit >= settings.max_updates else 'optimizer_failure'
    return dict(W=w, Y=x@w.T, history=history, stop_reason=stop,
                settings=asdict(settings), iterations=int(result.nit),
                objective_calls=calls, final_objective=float(result.fun),
                final_gradient_norm=float(np.linalg.norm(result.jac)),
                optimizer_message=str(result.message))
