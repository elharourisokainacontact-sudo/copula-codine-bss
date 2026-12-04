from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import math
import torch


DOMAINS = {
    "fgm": (-0.999, 0.999),
    "gaussian": (-0.99, 0.99),
    "amh": (-0.999, 0.999),
    "gumbel": (1.0, 20.0),
}

INDEPENDENCE = {"fgm": 0.0, "gaussian": 0.0, "amh": 0.0, "gumbel": 1.0}


def log_density(u: torch.Tensor, family: str, t: torch.Tensor | float) -> torch.Tensor:
    u = u.clamp(1e-12, 1 - 1e-12)
    t = torch.as_tensor(t, dtype=u.dtype, device=u.device)
    a, b = u[:, 0], u[:, 1]
    if family == "fgm":
        return torch.log1p(t * (1 - 2 * a) * (1 - 2 * b))
    if family == "amh":
        num = 1 + t * ((1 + a) * (1 + b) - 3) + t * t * (1 - a) * (1 - b)
        den = 1 - t * (1 - a) * (1 - b)
        return torch.log(num) - 3 * torch.log(den)
    if family == "gaussian":
        z1, z2 = torch.special.ndtri(a), torch.special.ndtri(b)
        return (-0.5 * torch.log1p(-t * t)
                + (2 * t * z1 * z2 - t * t * (z1 * z1 + z2 * z2)) / (2 * (1 - t * t)))
    if family == "gumbel":
        lx = torch.log(-torch.log(u))                    
        logs = torch.logsumexp(t * lx, dim=1)             
        root = torch.exp(logs / t)                        
        return (-root - torch.log(u).sum(1) + (t - 1) * lx.sum(1)
                + (2 / t - 2) * logs + torch.log(root + t - 1) - torch.log(root))
    raise ValueError(f"Unsupported family: {family}")


def project(family: str, value: float) -> float:
    lo, hi = DOMAINS[family]
    return float(min(hi, max(lo, value)))
