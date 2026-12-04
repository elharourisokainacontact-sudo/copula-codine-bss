from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from repo_bootstrap import REPO_ROOT

import math
from functools import lru_cache
import torch

@lru_cache(maxsize=256)
def log_gumbel_coefficients(d: int, theta: float) -> tuple[float,...]:
    if not isinstance(d,int) or d<1 or not math.isfinite(theta) or theta<1:
        raise ValueError("Require integer d>=1 and finite theta>=1")
    alpha=1.0/theta
    la=-math.log(theta)
    logs=[float("-inf"),la]
    for n in range(1,d):
        nxt=[float("-inf")]*(n+2)
        for k in range(1,n+2):
            left=logs[k]+math.log(n-alpha*k) if k<=n and n-alpha*k>0 else float("-inf")
            right=la+logs[k-1]
            peak=max(left,right)
            nxt[k]=peak+math.log1p(math.exp(min(left,right)-peak)) if math.isfinite(peak) else peak
        logs=nxt
    return tuple(logs[1:])

def log_density(u: torch.Tensor, theta: float) -> torch.Tensor:
    if not isinstance(u,torch.Tensor) or u.dtype not in (torch.float64,torch.float32) or u.ndim<1 or u.shape[-1]<1:
        raise ValueError("u must be a float64 or float32 tensor with a nonempty last dimension")
    if isinstance(theta,torch.Tensor) and theta.requires_grad:
        raise ValueError("This implementation is for a known fixed theta")
    theta=float(theta)
    if not math.isfinite(theta) or theta<1 or not bool(torch.isfinite(u).all()) or not bool(((u>0)&(u<1)).all()):
        raise ValueError("Require finite theta>=1 and strictly interior u")
    d=u.shape[-1]
    if theta==1.0 or d==1:
        return u.sum(-1)*0.0
    logu=torch.log(u)
    lx=torch.log(-logu)

    top=lx.max(-1,keepdim=True).values
    offset=torch.logsumexp(theta*(lx-top),dim=-1)
    logr=top.squeeze(-1)+offset/theta
    r=torch.exp(logr)  
    coeff=torch.tensor(log_gumbel_coefficients(d,theta),dtype=u.dtype,device=u.device)
    powers=torch.arange(1,d+1,dtype=u.dtype,device=u.device)
    logpoly=torch.logsumexp(coeff+powers*logr.unsqueeze(-1),dim=-1)

    shape_term=theta*((lx-top).sum(-1)-d*offset/theta)-lx.sum(-1)
    return -r-logu.sum(-1)+d*math.log(theta)+shape_term+logpoly

gumbel_log_density=log_density
