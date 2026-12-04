from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

A2_DIR = Path(__file__).resolve().parent
ROOT = REPO_ROOT
for p in (str(ROOT), str(REPO_ROOT / 'experiments/comparisons')):
    if p not in sys.path:
        sys.path.insert(0, p)


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def run_keziou_traced(x_np, theta, iters=150, dtype="float64", device="cuda",
                      learning_rate=1.0, schedule_power=0.8):
    from methodes import keziou_method as K
    dt = torch.float64 if dtype == "float64" else torch.float32
    with torch.no_grad():
        X = torch.as_tensor(np.asarray(x_np, dtype=np.float64), dtype=dt, device=device)
        x = K._centreduit_t(X)
        B = torch.eye(x.shape[1], dtype=dt, device=device)
        y = x @ B.T
        trace = [dict(iteration=0, time_train=0.0, W=B.double().cpu().numpy())]
        _sync(device)
        t0 = time.perf_counter()
        paused = 0.0
        for e in range(int(iters)):
            mu = float(learning_rate) / ((e + 1) ** float(schedule_power))
            h = K._bandwidth_marginal_t(y)
            U = K._marginal_cdf_t(y, h)
            H = K._bandwidth_copula_t(U)
            grad = K._gradient_klm_t(y, x, h, H, theta_pair=float(theta), copula_family="fgm",
                                     copula_param=float(theta))
            B = B - mu * grad
            y = x @ B.T
            _sync(device)
            now = time.perf_counter()
            trace.append(dict(iteration=e + 1, time_train=now - t0 - paused,
                              W=B.double().cpu().numpy()))
            paused += time.perf_counter() - now      
        x_used = x.double().cpu().numpy()
    return trace, x_used


def run_ccca_traced(x_np, theta, device="cuda", max_updates=500, step=0.01, tolerance=1e-6):
    from methodes.ccca_blocked import loss_gradient
    x = torch.tensor(np.asarray(x_np, dtype=np.float64), device=device)
    b = torch.eye(2, dtype=torch.float64, device=device)
    trace = [dict(iteration=0, time_train=0.0, W=b.cpu().numpy())]
    _sync(device)
    t0 = time.perf_counter()
    paused = 0.0
    for k in range(1, max_updates + 1):
        value, gradient = loss_gradient(x, b, "fgm", float(theta), 2048, "cdf", "adaptive")
        cand = b - step * gradient
        if not torch.isfinite(cand).all():
            break
        change = float(torch.linalg.vector_norm(cand - b))
        b = cand
        _sync(device)
        now = time.perf_counter()
        trace.append(dict(iteration=k, time_train=now - t0 - paused, W=b.cpu().numpy()))
        paused += time.perf_counter() - now
        if change < tolerance:
            break
    return trace, np.asarray(x_np, dtype=np.float64)


def run_codine_traced(x_np, s_np, a_eff, seed, theta, n_samples, eval_every=25):
    import copula_codine_bss_demo as D
    from codine_experiment_utils import publication_config, run_codine_on_observations
    cfg = publication_config(seed=seed, n_samples=n_samples, n_src=2, num_epochs=800,
                             high_dim_epochs=1200, orthogonal_demixing=False,
                             checkpoint_selection="target_mmd_plateau")
    cfg = replace(cfg, milestones=(600,), eval_every=int(eval_every))   
    stamps, overhead, start = [], {"sec": 0.0}, {}
    orig_eval, orig_mmd, orig_batch = D.evaluate_demixing, D.copula_mmd2_score, D.sample_batch

    def timed_batch(*a, **k):                 
        start.setdefault("t", time.perf_counter())
        return orig_batch(*a, **k)

    def timed_eval(y, s, w, a):
        t = time.perf_counter()
        out = orig_eval(y, s, w, a)
        stamps.append(dict(call=t, overhead_before=overhead["sec"], snr=float(out["mean_snr_db"]),
                           mse=float(out["mean_mse"]), amari=float(out["amari"])))
        overhead["sec"] += time.perf_counter() - t
        return out

    def timed_mmd(*a, **k):
        t = time.perf_counter()
        out = orig_mmd(*a, **k)
        overhead["sec"] += time.perf_counter() - t
        return out

    D.evaluate_demixing, D.copula_mmd2_score, D.sample_batch = timed_eval, timed_mmd, timed_batch
    try:
        t_start = time.perf_counter()
        row = run_codine_on_observations(x_np, s_np, a_eff, seed=seed, config=cfg,
                                         target_copula_family="fgm", target_copula_param=float(theta),
                                         return_estimates=True)
        total = time.perf_counter() - t_start
    finally:
        D.evaluate_demixing, D.copula_mmd2_score, D.sample_batch = orig_eval, orig_mmd, orig_batch

    n_ckpt = 800 // int(eval_every)
    ckpt = stamps[:n_ckpt]
    trace = [dict(iteration=(i + 1) * int(eval_every),
                  time_train=max(0.0, (st["call"] - start["t"]) - st["overhead_before"]),
                  snr=st["snr"], mse=st["mse"], amari=st["amari"])
             for i, st in enumerate(ckpt)]
    return trace, row, total, overhead["sec"]


