from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

import a2_methods as M  
import a1_common as C  
from bss_metrics import evaluate_sources  
from experience_2.benchmark_utils import amari_error  

A2_DIR = Path(__file__).resolve().parent
THETA = 0.9
METHODS = {'codine': 'Copula-CODINE BSS', 'keziou64': 'Keziou 2014 (float64, prolonged)', 'keziou32': 'Keziou 2014 (float32, prolonged)', 'ccca_known': 'CCCA 2024 (known theta)'}


def score(y, w, s, a):
    m = evaluate_sources(y, s)
    return m["mean_snr_db"], m["mean_mse"], amari_error(w[np.array(m["perm"]), :], a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--method', required=True, choices=list(METHODS))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--keziou-iters', type=int, default=150)
    args = ap.parse_args()
    device = args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = A2_DIR / 'outputs' / f'N{args.N}' / args.method
    out.mkdir(parents=True, exist_ok=True)
    stem = f'seed{args.seed}'
    if (out / f'{stem}.json').exists():
        print(f'SKIP N={args.N} seed={args.seed} {args.method}')
        return
    exp = 2 if args.N == C.N_SAMPLES else 3
    case = dict(experiment=exp, family='fgm', profile='laplace_tanh', seed=args.seed, N=args.N)
    sc = C.make_scenario(case)
    pairing = C.verify_pairing(case, sc)
    if pairing['status'] == 'MISMATCH':
        raise RuntimeError(f'MISMATCH with published data: {pairing}')
    if device == 'cuda':
        a = torch.randn(256, 256, device='cuda')
        (a @ a).sum().item()
        torch.cuda.synchronize()
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    t0 = time.perf_counter()
    extra = {}
    if args.method == 'codine':
        (trace, row, total, overhead) = M.run_codine_traced(sc['X'], sc['S'], sc['A_eff'], args.seed, THETA, args.N)
        extra = dict(final_reported_SNR=row.get('SNR(dB)'), selected_epoch=row.get('meta.selected_epoch'), time_total_wall=total, evaluation_overhead=overhead)
        records = [dict(iteration=t['iteration'], time_train=t['time_train'], snr=t['snr'], mse=t['mse'], amari=t['amari']) for t in trace]
    else:
        if args.method.startswith('keziou'):
            (trace, x_used) = M.run_keziou_traced(sc['X'], THETA, iters=args.keziou_iters, dtype='float64' if args.method == 'keziou64' else 'float32', device=device)
        else:
            (trace, x_used) = M.run_ccca_traced(sc['X'], THETA, device=device)
        records = []
        for t in trace:
            w = t['W']
            y = x_used @ w.T
            if not np.isfinite(y).all():
                records.append(dict(iteration=t['iteration'], time_train=t['time_train'], snr=float('nan'), mse=float('nan'), amari=float('nan')))
                continue
            (snr, mse, am) = score(y, w, sc['S'], sc['A_eff'])
            records.append(dict(iteration=t['iteration'], time_train=t['time_train'], snr=snr, mse=mse, amari=am))
    wall = time.perf_counter() - t0
    res = dict(N=args.N, seed=args.seed, method=args.method, label=METHODS[args.method], device=device, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None, pairing=pairing, wall_including_scoring=wall, trace=records, **extra)
    (out / f'{stem}.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    last = records[-1]
    print(f"DONE N={args.N} seed={args.seed} {args.method}: {len(records)} points, final SNR {last['snr']:.2f} dB at {last['time_train']:.1f} s (train time)", flush=True)


if __name__ == "__main__":
    main()
