
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT

from dataclasses import dataclass, asdict
import math
import numpy as np
from numba import njit
from scipy.stats import rankdata, norm
import torch


@njit(cache=True)
def _dominance_counts(urank, vrank):
    n = len(urank)
    tree = np.zeros(n + 1, np.int64)
    count = np.zeros(n, np.int64)
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and urank[stop] == urank[start]:
            stop += 1
        for i in range(start, stop):
            j = vrank[i]
            while j <= n:
                tree[j] += 1
                j += j & (-j)
        for i in range(start, stop):
            j = vrank[i]
            while j > 0:
                count[i] += tree[j]
                j -= j & (-j)
        start = stop
    return count


def empirical_copula_points(x, direct=False):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError('Expected finite N x 2 data, N >= 4')
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError('Constant margins have undefined dependence here')

    ranks = np.column_stack([rankdata(x[:, j], method='max') for j in range(2)]).astype(np.int64)
    ranks = ranks[np.argsort(ranks[:, 0], kind='stable')]
    if direct:
        counts = np.array([np.sum(np.all(ranks <= row, axis=1)) for row in ranks])
    else:
        counts = _dominance_counts(ranks[:, 0], ranks[:, 1])
    return ranks / len(x), counts / len(x)


def copula_statistic(x, direct=False, details=False):
    uv, c = empirical_copula_points(x, direct)
    n = len(c)
    pi = uv.prod(1)
    upper = uv.min(1)
    lower = np.maximum(uv.sum(1) - 1, 0)
    positive = c >= pi
    denominator = np.where(positive, upper - pi, pi - lower)
    lam = np.ones(n)
    regular = denominator > 1e-14
    lam[regular] = np.abs(c[regular] - pi[regular]) / denominator[regular]

    if np.any(lam < -1e-7) or np.any(lam > 1 + 1e-7):
        raise ArithmeticError('Empirical copula violates Frechet bounds')
    lam = np.clip(lam, 0, 1)
    domains = []
    start, direction = 0, 0
    for j in range(1, n):
        sign = int(np.sign(c[j] - c[j - 1]))
        if sign and direction and sign != direction:
            domains.append((start, j - 1))
            start = j - 1
        if sign:
            direction = sign
    domains.append((start, n - 1))
    local = set()
    for k in range(len(domains) - 1):
        boundary = domains[k][1]
        distinct = domains[k + 1][1] - domains[k][0] + 1
        if 0 < boundary < n - 1 and distinct > 4:
            if np.max(np.abs(np.diff(c[boundary - 1:boundary + 2]))) <= 1 / n + 1e-14:
                local.add(boundary)
    weighted = 0.0
    for a, b in domains:
        gamma = 1.0 if a in local or b in local else .5 * (lam[a] + lam[b])
        weighted += (b - a + 1) * gamma
    value = weighted / (n + len(domains) - 1)
    if details:
        return dict(value=float(value), domains=domains, local_optima=sorted(local),
                    weights_total=sum(b-a+1 for a,b in domains))
    return float(value)


def parameter_coordinate(x, family, signed_gaussian=True):
    value = copula_statistic(x)

    if family == 'gaussian' and signed_gaussian:
        ranks = np.column_stack([rankdata(x[:, j]) for j in range(2)])
        value *= np.sign(np.sum((ranks[:, 0]-ranks[:, 0].mean()) * (ranks[:, 1]-ranks[:, 1].mean())))
    return float(value)


BOUNDS = {'gaussian': (-.99, .99), 'gumbel': (1., 20.),
          'clayton': (.001, 20.), 'frank': (.001, 20.)}


def sample_copula(n, family, parameter, seed):
    rng = np.random.default_rng(seed)
    t = float(parameter)
    if family == 'gaussian':
        z = rng.normal(size=(n, 2))
        z[:, 1] = t*z[:, 0] + math.sqrt(1-t*t)*z[:, 1]
        u = norm.cdf(z)
    elif family == 'gumbel':
        if t == 1:
            u = rng.random((n, 2))
        else:
            a = 1/t
            angle = rng.uniform(0, math.pi, n)
            e = rng.exponential(size=n)
            frailty = (np.sin(a*angle) / np.sin(angle)**(1/a)
                       * (np.sin((1-a)*angle)/e)**((1-a)/a))
            u = np.exp(-(rng.exponential(size=(n, 2))/frailty[:, None])**a)
    elif family == 'clayton':
        u0, w = rng.random((2, n))
        v = (1 + u0**(-t) * np.expm1(-t/(1+t)*np.log(w)))**(-1/t)
        u = np.column_stack([u0, v])
    elif family == 'frank':
        u0, w = rng.random((2, n))
        a = np.exp(-t*u0)
        v = -np.log1p(w*np.expm1(-t)/(a-w*(a-1)))/t
        u = np.column_stack([u0, v])
    else:
        raise ValueError(family)
    return np.clip(u, 1e-12, 1-1e-12)


def target_log_density(u, family, parameter):
    u = u.clamp(1e-12, 1-1e-12)
    t = float(parameter)
    if family == 'gaussian':
        z = torch.special.ndtri(u)
        return (-.5*math.log1p(-t*t)
                + (2*t*z[:, 0]*z[:, 1] - t*t*z.square().sum(1))/(2*(1-t*t)))
    if family == 'gumbel':
        if t == 1:
            return u.sum(1)*0
        logx = torch.log(-torch.log(u))
        logs = torch.logsumexp(t*logx, dim=1)
        root = torch.exp(logs/t)
        return (-root - torch.log(u).sum(1) + (t-1)*logx.sum(1)
                + (2/t-2)*logs + torch.log1p((t-1)/root))
    if family == 'clayton':
        s = torch.expm1(-t*torch.log(u)).sum(1)
        return math.log1p(t) - (t+1)*torch.log(u).sum(1) - (2+1/t)*torch.log1p(s)
    if family == 'frank':
        den = -math.expm1(-t) - torch.expm1(-t*u).prod(1)
        return math.log(t) + math.log(-math.expm1(-t)) - t*u.sum(1) - 2*torch.log(den)
    raise ValueError(family)


def kernel_coordinates(x, b, orientation='cdf', frozen=None):
    y = x @ b.T
    n, d = y.shape
    h = (4/3)**.2 * n**(-.2) * y.std(0, correction=1)
    if frozen is not None:
        h = frozen[0]
    if bool(torch.any(h <= 1e-12)):
        raise ArithmeticError('Vanishing marginal bandwidth')
    sign = 1 if orientation == 'cdf' else -1
    u = torch.stack([torch.special.ndtr(sign*(y[:, None, j]-y[None, :, j])/h[j]).mean(1)
                     for j in range(d)], dim=1)
    H = (4/(d+2))**(1/(d+4)) * n**(-1/(d+4)) * u.std(0, correction=1)
    if frozen is not None:
        H = frozen[1]
    return u, h, H


def objective(x, b, family, parameter, orientation='cdf', frozen=None):
    u, h, H = kernel_coordinates(x, b, orientation, frozen)
    delta = (u[:, None, :] - u[None, :, :]) / H
    log_kernel = -.5*delta.square().sum(2)
    log_estimate = torch.logsumexp(log_kernel, dim=1) - math.log(len(x)) - math.log(2*math.pi) - torch.log(H).sum()
    return (log_estimate - target_log_density(u, family, parameter)).mean(), h, H


@dataclass(frozen=True)
class Settings:
    max_updates: int = 500
    step: float = .01
    tolerance: float = 1e-6
    orientation: str = 'cdf'
    bandwidth_gradient: str = 'adaptive'
    signed_gaussian: bool = True
    device: str = 'cpu'


def solve(x, family, calibration, settings=Settings()):
    if settings.orientation not in ['cdf', 'paper_survival']:
        raise ValueError(settings.orientation)
    if settings.bandwidth_gradient not in ['adaptive', 'frozen']:
        raise ValueError(settings.bandwidth_gradient)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite N x 2 observations')
    xt = torch.tensor(x, dtype=torch.float64, device=settings.device)
    b = torch.eye(2, dtype=torch.float64, device=settings.device)
    history, stop = [], 'update_cap'
    for k in range(1, settings.max_updates+1):
        y = (xt @ b.T).cpu().numpy()
        coordinate = parameter_coordinate(y, family, settings.signed_gaussian)
        raw = float(np.polyval(calibration['coefficients'], coordinate))
        parameter = float(np.clip(raw, *BOUNDS[family]))
        b = b.detach().requires_grad_(True)
        frozen = None
        if settings.bandwidth_gradient == 'frozen':
            with torch.no_grad():
                _, h, H = kernel_coordinates(xt, b, settings.orientation)
            frozen = (h, H)
        value, h, H = objective(xt, b, family, parameter, settings.orientation, frozen)
        gradient, = torch.autograd.grad(value, b)
        candidate = b.detach() - settings.step*gradient
        if not torch.isfinite(candidate).all() or not torch.isfinite(value):
            stop = 'nonfinite_failure'
            break
        condition = float(torch.linalg.cond(candidate))
        change = float(torch.linalg.vector_norm(candidate-b.detach()))
        history.append(dict(update=k, objective_before=float(value), parameter=parameter,
            raw_parameter=raw, projected=raw!=parameter, parameter_coordinate=coordinate,
            gradient_norm=float(torch.linalg.vector_norm(gradient)), update_norm=change,
            condition=condition, h=h.detach().cpu().tolist(), H=H.detach().cpu().tolist()))
        if not np.isfinite(condition) or condition > 1e10:
            stop = 'singular_failure'
            break
        b = candidate
        if change < settings.tolerance:
            stop = 'separator_tolerance'
            break
    W = b.detach().cpu().numpy()
    return dict(W=W, Y=x@W.T, history=history, stop_reason=stop, settings=asdict(settings))
