
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT

import math
import torch
from .ccca_paper import target_log_density
from .ccca_fgm_method import fgm_log_density


def log_target(u, family, parameter):
    if family == 'fgm':
        return fgm_log_density(u, parameter)
    if family == 'amh':
        t = float(parameter)
        a, b = u[:, 0], u[:, 1]
        numerator = 1 + t*((1+a)*(1+b)-3) + t*t*(1-a)*(1-b)
        denominator = 1-t*(1-a)*(1-b)
        return numerator.log()-3*denominator.log()
    return target_log_density(u, family, parameter)


def loss_gradient(x, b, family, parameter, block_size=512,
                  orientation='paper_survival', bandwidth_gradient='adaptive'):
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError('Bivariate observations required')
    if block_size < 1 or orientation not in ('cdf', 'paper_survival'):
        raise ValueError('Invalid block size or orientation')
    if bandwidth_gradient not in ('adaptive', 'frozen'):
        raise ValueError('Invalid bandwidth derivative')
    n, d = x.shape
    sign = 1 if orientation == 'cdf' else -1
    with torch.no_grad():
        y = x@b.T
        h = (4/3)**.2*n**(-.2)*y.std(0, correction=1)
        if torch.any(h <= 1e-12):
            raise ArithmeticError('Vanishing marginal bandwidth')
        u = torch.empty_like(y)
        for a in range(0, n, block_size):
            z = slice(a, min(a+block_size, n))
            for j in range(d):
                delta = sign*(y[z, j, None]-y[None, :, j])/h[j]
                u[z, j] = torch.special.ndtr(delta).mean(1)
        H = (4/(d+2))**(1/(d+4))*n**(-1/(d+4))*u.std(0, correction=1)
        sums = torch.empty(n, device=x.device, dtype=x.dtype)
        for a in range(0, n, block_size):
            z = slice(a, min(a+block_size, n))
            delta = (u[z, None, :]-u[None, :, :])/H
            sums[z] = torch.exp(-.5*delta.square().sum(2)).sum(1)
        value = sums.log().mean()-math.log(n)-math.log(2*math.pi)-H.log().sum()
        gu = torch.empty_like(u)
        gH = -1/H
        for a in range(0, n, block_size):
            z = slice(a, min(a+block_size, n))
            delta = (u[z, None, :]-u[None, :, :])/H
            square = delta.square()
            kernel = torch.exp(-.5*square.sum(2))
            weight = kernel*(1/sums[z, None]+1/sums[None, :])
            gu[z] = -(weight[:, :, None]*delta).sum(1)/(n*H)
            gH += ((kernel/sums[z, None])[:, :, None]*square).sum((0, 1))/(n*H)
    with torch.enable_grad():
        ut = u.detach().requires_grad_(True)
        target = log_target(ut, family, parameter)
        target_score, = torch.autograd.grad(target.sum(), ut)
    with torch.no_grad():
        value -= target.detach().mean()
        gu -= target_score/n
        if bandwidth_gradient == 'adaptive':
            uc = u-u.mean(0)
            gu += gH*H*uc/uc.square().sum(0)
        gy = torch.empty_like(y)
        gh = torch.zeros_like(h)
        for a in range(0, n, block_size):
            z = slice(a, min(a+block_size, n))
            for j in range(d):
                delta = sign*(y[z, j, None]-y[None, :, j])/h[j]
                kernel = torch.exp(-.5*delta.square())/math.sqrt(2*math.pi)
                gy[z, j] = sign*(gu[z, j]*kernel.sum(1)-kernel@gu[:, j])/(n*h[j])
                gh[j] -= (gu[z, j]*(kernel*delta).sum(1)).sum()/(n*h[j])
        if bandwidth_gradient == 'adaptive':
            yc = y-y.mean(0)
            gy += gh*h*yc/yc.square().sum(0)
        return value, gy.T@x
