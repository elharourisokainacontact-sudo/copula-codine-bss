
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from .ccca_paper import copula_statistic, kernel_coordinates
from .ccca_fgm_method import fgm_log_density
from ._utils import package_result

METHOD_NAME = 'CCCA (extension FGM, CoS, descente fixe)'
KNOWN_METHOD_NAME = 'CCCA (extension FGM, theta connu, descente fixe)'
DEFAULT_CALIBRATION = (REPO_ROOT /
    'experiments/exp2/outputs/ccca_fgm_cos_calibration/calibration.json')


def objective(x, b, theta, orientation='paper_survival', frozen=None):
    u, _, h = kernel_coordinates(x, b, orientation=orientation, frozen=frozen)
    delta = (u[:, None, :] - u[None, :, :])/h
    log_kde = (torch.logsumexp(-.5*delta.square().sum(2), dim=1)
               - math.log(len(x)) - math.log(2*math.pi) - h.log().sum())
    return (log_kde - fgm_log_density(u, theta)).mean()


def run_ccca_fgm_article(x, target_mode='estimated', theta_pair=None,
                         calibration_path=None, max_updates=500, step=.01,
                         tolerance=1e-6, orientation='paper_survival',
                         bandwidth_gradient='adaptive', device='cpu'):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError('Expected finite N x 2 observations, N >= 4')
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError('Constant input margin')
    if target_mode not in ('estimated', 'known_parameter'):
        raise ValueError('Invalid target mode')
    if orientation not in ('cdf', 'paper_survival') or bandwidth_gradient not in ('adaptive', 'frozen'):
        raise ValueError('Invalid KDE convention')
    if (isinstance(max_updates, bool) or not isinstance(max_updates, (int, np.integer))
            or max_updates < 1 or not np.isfinite(step) or step <= 0
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError('Invalid optimizer budget or tolerance')
    calibration_hash = None
    if target_mode == 'estimated':
        if theta_pair is not None:
            raise ValueError('Estimated mode must not receive the true theta')
        path = DEFAULT_CALIBRATION if calibration_path is None else Path(calibration_path)
        raw_bytes = path.read_bytes()
        calibration = json.loads(raw_bytes)
        if calibration['family'] != 'fgm_positive' or calibration['coordinate'] != 'unsigned_cos':
            raise ValueError('Expected declared positive-FGM quadratic CoS calibration')
        coefficients = np.asarray(calibration['coefficients'], dtype=float)
        bounds = np.asarray(calibration['bounds'], dtype=float)
        if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
            raise ValueError('Expected three finite quadratic coefficients')
        if bounds.shape != (2,) or not (0 <= bounds[0] < bounds[1] < 1):
            raise ValueError('Invalid positive-FGM parameter bounds')
        calibration_hash = hashlib.sha256(raw_bytes).hexdigest()
    else:
        if calibration_path is not None or theta_pair is None or not np.isfinite(theta_pair) or abs(theta_pair) >= 1:
            raise ValueError('Known-parameter mode requires valid theta and no calibration')
    xt = torch.tensor(x, dtype=torch.float64, device=device)
    b = torch.eye(2, dtype=torch.float64, device=device)
    if xt.is_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    history, stop = [], 'update_cap'
    for k in range(1, max_updates+1):
        coordinate = None
        if target_mode == 'estimated':
            coordinate = copula_statistic((xt @ b.T).detach().cpu().numpy())
            raw_theta = float(np.polyval(coefficients, coordinate))
            theta = float(np.clip(raw_theta, *bounds))
        else:
            raw_theta = theta = float(theta_pair)
        b = b.detach().requires_grad_(True)
        frozen = None
        if bandwidth_gradient == 'frozen':
            with torch.no_grad():
                _, h, H = kernel_coordinates(xt, b, orientation)
            frozen = (h, H)
        loss = objective(xt, b, theta, orientation, frozen)
        gradient, = torch.autograd.grad(loss, b)
        candidate = b.detach() - step*gradient
        if not torch.isfinite(candidate).all() or not torch.isfinite(loss):
            stop = 'nonfinite_failure'
            break
        change = float(torch.linalg.vector_norm(candidate-b.detach()))
        condition = float(torch.linalg.cond(candidate))
        history.append(dict(update=k, objective_before=float(loss.detach()),
                            parameter=theta, raw_parameter=raw_theta,
                            projected=theta != raw_theta, parameter_coordinate=coordinate,
                            gradient_norm=float(torch.linalg.vector_norm(gradient)),
                            update_norm=change, condition=condition))
        if not np.isfinite(condition) or condition > 1e10:
            stop = 'singular_failure'
            break
        b = candidate
        if change < tolerance:
            stop = 'separator_tolerance'
            break
    w = b.detach().cpu().numpy()
    if xt.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    return package_result(METHOD_NAME if target_mode == 'estimated' else KNOWN_METHOD_NAME,
        x@w.T, w, elapsed, history=history,
        loss_hist=[h['objective_before'] for h in history],
        meta=dict(family='fgm', target_mode=target_mode, optimizer='gradient_descent',
                  step=step, max_updates=max_updates, tolerance=tolerance,
                  orientation=orientation, bandwidth_gradient=bandwidth_gradient,
                  parameter_source='quadratic_cos_calibration' if target_mode == 'estimated' else 'experiment_protocol',
                  calibration_sha256=calibration_hash,
                  calibration_path=str(path) if target_mode == 'estimated' else None,
                  implementation='ccca_fgm_cos_gd_extension',
                  original_ccca_fidelity_certified=False, device=str(device),
                  torch_dtype='float64', initialization='identity',
                  stop_reason=stop, attempted_updates=len(history),
                  theta_pair=float(theta_pair) if target_mode == 'known_parameter' else None,
                  last_target_parameter=history[-1]['parameter'] if history else None,
                  parameter_projection_count=sum(h['projected'] for h in history),
                  converged=stop == 'separator_tolerance'))
