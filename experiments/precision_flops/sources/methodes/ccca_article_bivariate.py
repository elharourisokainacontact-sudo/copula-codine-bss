
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT

import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .ccca_blocked import loss_gradient
from .ccca_paper import parameter_coordinate
from ._utils import package_result

ROOT = REPO_ROOT
DEFAULT_AMH_CALIBRATION = REPO_ROOT/'experiments/exp5/outputs/ccca_amh_cos_calibration/calibration.json'


def calibration_file(family):
    if family == 'fgm':
        return REPO_ROOT/'experiments/exp2/outputs/ccca_fgm_cos_calibration/calibration.json'
    if family == 'amh':
        return DEFAULT_AMH_CALIBRATION
    if family in ('gaussian', 'gumbel'):
        return ROOT/'artifacts/metrics/revision_20260924/ccca_python_theory/calibration.json'
    raise ValueError('Supported families: fgm, amh, gaussian, gumbel')


def run_ccca_article(x, family='fgm', max_updates=500, step=.01, tolerance=1e-6,
                     orientation='paper_survival', bandwidth_gradient='adaptive',
                     block_size=2048, device='cuda', calibration_path=None, callback=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError('CCCA reconstruction requires finite N x 2 observations')
    if np.any(np.ptp(x,axis=0)==0):
        raise ValueError('Constant observation margin')
    if max_updates < 1 or int(max_updates) != max_updates or step <= 0 or tolerance < 0:
        raise ValueError('Invalid fixed-step optimizer settings')
    if not np.isfinite([step,tolerance]).all():
        raise ValueError('Nonfinite optimizer settings')
    default = calibration_file(family)
    path = default if calibration_path is None else Path(calibration_path)
    raw = path.read_bytes()
    calibration = json.loads(raw)
    if family in ('gaussian', 'gumbel'):
        calibration = calibration[family]
    elif calibration['family'] != family+'_positive':
        raise ValueError('Calibration family mismatch')
    coefficients = np.asarray(calibration['coefficients'], dtype=float)
    bounds = np.asarray(calibration['bounds'], dtype=float)
    if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
        raise ValueError('Expected finite quadratic calibration')
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0]>=bounds[1]:
        raise ValueError('Invalid calibration bounds')
    xt = torch.tensor(x,dtype=torch.float64,device=device)
    b = torch.eye(2,dtype=xt.dtype,device=device)
    if xt.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    history, stop = [], 'update_cap'
    for k in range(1, max_updates+1):
        coordinate = parameter_coordinate((xt@b.T).cpu().numpy(), family, signed_gaussian=True)
        raw_parameter = float(np.polyval(coefficients,coordinate))
        parameter = float(np.clip(raw_parameter,*bounds))
        value, gradient = loss_gradient(xt,b,family,parameter,block_size,orientation,bandwidth_gradient)
        candidate = b-step*gradient
        if not torch.isfinite(candidate).all() or not torch.isfinite(value):
            stop = 'nonfinite_failure'
            break
        condition = float(torch.linalg.cond(candidate))
        change = float(torch.linalg.vector_norm(candidate-b))
        history.append(dict(update=k,objective_before=float(value),parameter=parameter,
            raw_parameter=raw_parameter,parameter_coordinate=coordinate,
            projected=parameter!=raw_parameter,update_norm=change,condition=condition,
            gradient_norm=float(torch.linalg.vector_norm(gradient))))
        if not np.isfinite(condition) or condition>1e10:
            stop = 'singular_failure'
            break
        b = candidate
        if callback is not None:
            callback(k,history[-1])
        if change<tolerance:
            stop = 'separator_tolerance'
            break
    if xt.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    w = b.cpu().numpy()
    name = 'CCCA (reconstruction, CoS, fixed GD)'
    if family in ('fgm','amh'):
        name = f'CCCA ({family.upper()} extension, CoS, fixed GD)'
    return package_result(name,x@w.T,w,elapsed,history=history,
        loss_hist=[h['objective_before'] for h in history],
        meta=dict(family=family,target_mode='estimated',parameter_source='quadratic_cos_calibration',
            optimizer='gradient_descent',step=step,max_updates=max_updates,tolerance=tolerance,
            initialization='identity',orientation=orientation,bandwidth_gradient=bandwidth_gradient,
            implementation='ccca_exact_blocked_bivariate',block_size=block_size,
            all_observations_used=True,all_pairs_used=True,torch_dtype='float64',device=str(device),
            calibration_sha256=hashlib.sha256(raw).hexdigest(),calibration_path=str(path),
            original_ccca_fidelity_certified=False,stop_reason=stop,attempted_updates=len(history),
            converged=stop=='separator_tolerance',last_target_parameter=history[-1]['parameter'] if history else None,
            parameter_projection_count=sum(h['projected'] for h in history)))
