from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import json
from pathlib import Path

import numpy as np
import pandas as pd

A2_DIR = Path(__file__).resolve().parent
OUT = A2_DIR / "outputs"
PUB = {4000: A2_DIR.parent / 'artifacts/metrics/revision_20260917/experience_2/outputs/exp2_dependent_runs.csv',
       "exp3": A2_DIR.parent / 'artifacts/metrics/revision_20260917/experience_3/outputs/exp3_scalability_runs.csv'}


def published_codine(n, seed):
    d = pd.read_csv(PUB[4000] if n == 4000 else PUB["exp3"])
    d = d[d.Method.str.contains("CODINE") & (d.N_samples == n) & (d.seed == seed)]
    if d.empty:
        return np.nan, np.nan
    return float(d["SNR(dB)"].iloc[0]), float(d["meta.selected_epoch"].iloc[0])
BUDGETS = [2, 5, 10, 20, 30, 60, 120]
THRESHOLDS = [25, 30, 35]
LABEL = {'codine': 'Copula-CODINE', 'keziou32': 'Keziou (float32)', 'keziou64': 'Keziou (float64)', 'ccca_known': 'CCCA (known θ)'}
ORDER = ["codine", "ccca_known", "keziou64", "keziou32"]  


def load():
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("N*/*/seed*.json")]
    return runs


def snr_at(trace, budget):
    pts = [t for t in trace if t["time_train"] <= budget and np.isfinite(t["snr"])]
    return pts[-1]["snr"] if pts else np.nan


def time_to(trace, thr):
    for t in trace:
        if np.isfinite(t["snr"]) and t["snr"] >= thr:
            return t["time_train"]
    return np.nan


def main():
    runs = load()
    if not runs:
        print('No A2 results yet.')
        return
    rows = []
    for r in runs:
        tr = r['trace']
        row = dict(N=r['N'], seed=r['seed'], method=r['method'], final_snr=tr[-1]['snr'], final_time=tr[-1]['time_train'], iterations=tr[-1]['iteration'], pairing=r['pairing']['status'])
        if r['method'] == 'codine':
            (snr_pub, ep) = published_codine(r['N'], r['seed'])
            same = [t for t in tr if t['iteration'] == ep]
            row.update(last_iterate_snr=tr[-1]['snr'], final_snr=snr_pub, iterations=ep, trajectory_match=bool(same) and abs(same[0]['snr'] - snr_pub) < 1e-06)
        if r['method'] in ('ccca_known',):
            a1 = REPO_ROOT / 'experiments/comparisons' / 'outputs' / f"runs_exp{(2 if r['N'] == 4000 else 3)}.csv"
            if a1.exists():
                d = pd.read_csv(a1)
                d = d[(d.method_key == r['method']) & (d.seed == r['seed']) & (d.N == r['N'])]
                if len(d):
                    row['a1_snr'] = float(d['SNR(dB)'].iloc[0])
        if r['method'] == 'keziou64':
            pub = [t for t in tr if t['iteration'] == 30]
            row['snr_at_30_updates'] = pub[0]['snr'] if pub else np.nan
        for b in BUDGETS:
            row[f'snr@{b}s'] = snr_at(tr, b)
        for th in THRESHOLDS:
            row[f't>={th}dB'] = time_to(tr, th)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'per_run.csv', index=False)
    (tex, budget_rows) = ([], [])
    for n in sorted(df.N.unique()):
        d = df[df.N == n]
        for m in ORDER:
            g = d[d.method == m]
            if g.empty:
                continue
            rec = dict(N=n, method=LABEL[m], **{f'{b}s': g[f'snr@{b}s'].mean() for b in BUDGETS}, final=g.final_snr.mean(), final_time=g.final_time.mean())
            budget_rows.append(rec)
            tex.append(f'{n} & {LABEL[m]} & ' + ' & '.join(('--' if np.isnan(rec[f'{b}s']) else f"{rec[f'{b}s']:.1f}" for b in BUDGETS)) + f" & {rec['final']:.1f} ({rec['final_time']:.0f} s) \\\\")
    pd.DataFrame(budget_rows).to_csv(OUT / 'budget_table.csv', index=False)
    (OUT / 'budget_rows.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    plot(runs)


def plot(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = sorted({r["N"] for r in runs})
    colors = {"codine": "#1f4e79", "ccca_known": "#c55a11", "keziou64": "#548235", "keziou32": "#7f7f7f"}
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.4), squeeze=False, sharey=True)
    for ax, n in zip(axes[0], sizes):
        tmax = max(t["time_train"] for r in runs if r["N"] == n for t in r["trace"])
        grid = np.logspace(-1, np.log10(max(tmax, 1.0)), 200)
        for m in ORDER:
            rs = [r for r in runs if r["N"] == n and r["method"] == m]
            if not rs:
                continue
            curves = np.array([[snr_at(r["trace"], g) for g in grid] for r in rs])
            med = np.nanmedian(curves, 0) if np.isfinite(curves).any() else None
            if med is None:
                continue
            lo, hi = np.nanpercentile(curves, 25, 0), np.nanpercentile(curves, 75, 0)
            ax.plot(grid, med, color=colors[m], lw=1.8, label=LABEL[m])
            ax.fill_between(grid, lo, hi, color=colors[m], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("Training time (s, log scale)")
        ax.set_title(f"N = {n}")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Mean source SNR (dB)")
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_a2_anytime.pdf")
    fig.savefig(OUT / "fig_a2_anytime.png", dpi=160)
    print("figure:", OUT / "fig_a2_anytime.pdf")


if __name__ == "__main__":
    main()
