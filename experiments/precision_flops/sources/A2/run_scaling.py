from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

A2_DIR = Path(__file__).resolve().parent
ROOT = REPO_ROOT
OUT = A2_DIR / "outputs" / "scaling"
THETA = 0.9
LABEL = {'codine': 'Copula-CODINE', 'keziou32': 'Keziou 2014 (float32)', 'keziou64': 'Keziou 2014 (float64)', 'ccca_known': 'CCCA 2024 (known θ)'}


def worker(n, seed, method):
    import torch
    import a2_methods as M
    import a1_common as C
    from bss_metrics import evaluate_sources
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    case = dict(experiment=3, family='fgm', profile='laplace_tanh', seed=seed, N=n)
    sc = C.make_scenario(case)
    pairing = C.verify_pairing(case, sc)['status']
    if pairing == 'MISMATCH':
        raise RuntimeError('MISMATCH with published data')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        a = torch.randn(256, 256, device='cuda')
        (a @ a).sum().item()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    res = dict(N=n, seed=seed, method=method, pairing=pairing, gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu')
    t0 = time.perf_counter()
    try:
        if method == 'codine':
            (trace, row, total, overhead) = M.run_codine_traced(sc['X'], sc['S'], sc['A_eff'], seed, THETA, n, eval_every=100)
            res.update(status='ok', snr=float(row['SNR(dB)']), selected_epoch=row.get('meta.selected_epoch'), time_train=float(trace[-1]['time_train']), time_total=float(total))
        elif method.startswith('keziou'):
            from methodes.keziou_method import run_keziou
            out = run_keziou(sc['X'], theta_pair=THETA, num_epochs=30, learning_rate=1.0, schedule_power=0.8, device=dev, require_gpu=dev == 'cuda', torch_dtype='float32' if method == 'keziou32' else 'float64')
            snr = evaluate_sources(np.asarray(out['Y'], dtype=np.float64), sc['S'])['mean_snr_db']
            res.update(status='ok', snr=float(snr), time_train=float(out['elapsed']), time_total=time.perf_counter() - t0)
        else:
            (trace, x_used) = M.run_ccca_traced(sc['X'], THETA, device=dev)
            w = trace[-1]['W']
            snr = evaluate_sources(x_used @ w.T, sc['S'])['mean_snr_db']
            res.update(status='ok', snr=float(snr), time_train=float(trace[-1]['time_train']), time_total=time.perf_counter() - t0, iterations=trace[-1]['iteration'])
    except torch.cuda.OutOfMemoryError as exc:
        res.update(status='oom', error=str(exc)[:300], time_total=time.perf_counter() - t0)
    except RuntimeError as exc:
        if 'out of memory' not in str(exc).lower():
            raise
        res.update(status='oom', error=str(exc)[:300], time_total=time.perf_counter() - t0)
    res['peak_gpu_gb'] = torch.cuda.max_memory_allocated() / 1000000000.0 if dev == 'cuda' else float('nan')
    print('RESULT ' + json.dumps(res, default=float), flush=True)


def run_all(a):
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "raw.jsonl"
    log = OUT / "run_scaling.log"
    done = {}
    if raw.exists():
        for line in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["N"], r["seed"], r["method"])] = r
    methods = list(a.methods) + (["ccca_known"] if a.with_ccca and "ccca_known" not in a.methods else [])
    jobs = [(m, n, s) for m in methods for n in sorted(a.sizes) for s in a.seeds]
    failed_at = {}
    for r in done.values():
        if r["status"] in ("oom", "timeout"):
            failed_at[r["method"]] = min(failed_at.get(r["method"], 10**9), r["N"])
    t_all = time.time()
    for i, (m, n, s) in enumerate(jobs, 1):
        if (n, s, m) in done:
            print(f"[{i}/{len(jobs)}] SKIP (done) {m} N={n} seed={s}"); continue
        f = failed_at.get(m)
        if f is not None and (n > f or (n == f and not a.all_seeds_after_failure)):
            r = dict(N=n, seed=s, method=m, status="skipped_after_failure", failed_at_N=f)
            print(f"[{i}/{len(jobs)}] {m} N={n} seed={s}: skipped (failed at N={f})")
        else:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(n), str(s), m]
            t = time.time()
            try:
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   cwd=str(ROOT), timeout=a.timeout)
                with log.open("a", encoding="utf-8") as fh:
                    fh.write(p.stdout)
                res = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                if res:
                    r = json.loads(res[0][7:])
                else:
                    r = dict(N=n, seed=s, method=m, status="error", error=p.stdout[-500:],
                             time_total=time.time() - t)
            except subprocess.TimeoutExpired:
                r = dict(N=n, seed=s, method=m, status="timeout", time_total=float(a.timeout))
            if r["status"] in ("oom", "timeout"):
                failed_at[m] = min(failed_at.get(m, 10**9), n)
            msg = (f"SNR {r['snr']:.2f} dB, train {r['time_train']:.1f} s, peak {r.get('peak_gpu_gb', float('nan')):.2f} GB"
                   if r["status"] == "ok" else r["status"])
            print(f"[{i}/{len(jobs)}] {m} N={n} seed={s}: {msg}", flush=True)
        with raw.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r, default=float) + "\n")
    print(f"Finished in {(time.time() - t_all) / 60:.1f} min.")


def summary():
    raw = OUT / "raw.jsonl"
    if not raw.exists():
        print("No scaling results yet."); return
    df = pd.DataFrame([json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines()])

    df.to_csv(OUT / "scaling.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for m in LABEL:
            g = df[(df.method == m) & (df.status == "ok")]
            if g.empty:
                continue
            t = g.groupby("N").time_train.median()
            p = g.groupby("N").peak_gpu_gb.max() if "peak_gpu_gb" in g else None
            ax[0].plot(t.index, t.values, "o-", label=LABEL[m])
            if p is not None:
                ax[1].plot(p.index, p.values, "o-", label=LABEL[m])
            fail = df[(df.method == m) & df.status.isin(["oom", "timeout"])]
            if not fail.empty:
                ax[0].axvline(fail.N.min(), ls=":", lw=1, color=ax[0].lines[-1].get_color())
        ax[0].set(xscale="log", yscale="log", xlabel="N", ylabel="training time (s)")
        ax[1].set(xscale="log", yscale="log", xlabel="N", ylabel="peak GPU memory (GB)")
        ax[1].axhline(6, ls="--", lw=1, color="grey")
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "fig_scaling.pdf"); fig.savefig(OUT / "fig_scaling.png", dpi=150)
    except Exception as exc:  
        print("figure skipped:", exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', nargs=3)
    ap.add_argument('--sizes', type=int, nargs='+', default=[7000, 10000, 15000, 20000, 50000])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--methods', nargs='+', default=['codine', 'keziou32', 'keziou64', 'ccca_known'], choices=list(LABEL))
    ap.add_argument('--with-ccca', action='store_true')
    ap.add_argument('--timeout', type=float, default=900.0)
    ap.add_argument('--all-seeds-after-failure', action='store_true')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.worker:
        worker(int(a.worker[0]), int(a.worker[1]), a.worker[2])
        return
    if not a.summary:
        run_all(a)
    summary()


if __name__ == "__main__":
    main()
