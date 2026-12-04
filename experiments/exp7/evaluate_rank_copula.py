from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import hashlib
import json
from pathlib import Path
import sys

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata
from bss_metrics import evaluate_sources, align_perm

REV = ROOT / 'artifacts/metrics/revision_20260917'
OUT = REV / 'rank_copula_evaluation'
SENS = REV / 'smoothing_sensitivity'
THETA = .9


def ranks(y):
    return np.column_stack([rankdata(y[:, j], method='average') for j in range(2)]) / (len(y) + 1.)


def integrated_error(u, theta=THETA):
    u = np.asarray(u, dtype=np.float64)
    assert u.ndim == 2 and u.shape[1] == 2 and np.isfinite(u).all()
    assert np.all((u >= 0) & (u <= 1))
    total = 0.
    for start in range(0, len(u), 256):
        block = u[start:start + 256]
        total += np.sum((1 - np.maximum(block[:, None, 0], u[None, :, 0])) *
                        (1 - np.maximum(block[:, None, 1], u[None, :, 1])))
    first = total / len(u) ** 2
    f0 = (1 - u ** 2) / 2
    f1 = 1/6 - u ** 2 / 2 + u ** 3 / 3
    cross = np.mean(f0[:, 0] * f0[:, 1] + theta * f1[:, 0] * f1[:, 1])
    target_square = 1/9 + theta/72 + theta ** 2/900
    answer = float(first - 2 * cross + target_square)
    assert answer > -1e-12
    return max(0., answer)


def aligned(y, s):
    yp, perm = align_perm(y, s)
    yc, sc = yp - yp.mean(axis=0), s - s.mean(axis=0)
    signs = np.where(np.sum(yc * sc, axis=0) >= 0, 1., -1.)
    return yp * signs, perm, signs


def assess(y, s):
    ya, perm, signs = aligned(y, s)
    u = ranks(ya)
    raw_u = ranks(y)
    tau = float(kendalltau(u[:, 0], u[:, 1]).statistic)
    raw_tau = float(kendalltau(raw_u[:, 0], raw_u[:, 1]).statistic)
    record = dict(copula_ISE=integrated_error(u), kendall_tau=tau,
        abs_tau_error=abs(tau - 2 * THETA/9), raw_copula_ISE=integrated_error(raw_u),
        raw_kendall_tau=raw_tau, permutation=json.dumps(perm), signs=json.dumps(signs.tolist()),
        ties=sum(len(y) - len(np.unique(y[:, j])) for j in range(2)))
    return record, u, raw_u


def validate():

    from numpy.polynomial.legendre import leggauss
    rng = np.random.default_rng(2718)
    points = rng.uniform(.02, .98, size=(7, 2))
    nodes, weights = leggauss(3)
    boundaries = [np.unique(np.r_[0., points[:, j], 1.]) for j in range(2)]
    direct = 0.
    for lo, hi in zip(boundaries[0][:-1], boundaries[0][1:]):
        x = (lo + hi)/2 + (hi - lo)/2 * nodes
        for bottom, top in zip(boundaries[1][:-1], boundaries[1][1:]):
            y = (bottom + top)/2 + (top - bottom)/2 * nodes
            c_n = np.mean((points[:, 0] <= (lo+hi)/2) & (points[:, 1] <= (bottom+top)/2))
            c = x[:, None]*y[None, :] + THETA*x[:, None]*(1-x[:, None])*y[None, :]*(1-y[None, :])
            direct += (hi-lo)*(top-bottom)/4 * np.sum(weights[:,None]*weights[None,:]*(c_n-c)**2)
    exact = integrated_error(points)
    assert abs(exact-direct) < 1e-13, (exact, direct)
    y = rng.normal(size=(80, 2))
    assert np.array_equal(ranks(y), ranks(np.exp(y)))
    assert abs(integrated_error(ranks(y))-integrated_error(ranks(y)[:, ::-1])) < 1e-13

    one, _, _ = assess(y, y)
    two, _, _ = assess(y[:, ::-1] * [-2., 3.] + 5., y)
    assert abs(one['copula_ISE'] - two['copula_ISE']) < 1e-13
    assert np.array_equal(ranks(np.array([[1,1],[1,2],[2,3]]))[:,0], [.375,.375,.75])
    result = dict(status='passed', analytic_vs_piecewise_quadrature_abs_error=abs(exact-direct),
        rank_monotone_invariance=True, permutation_invariance=True,
        sign_alignment_invariance=True, average_ties_checked=True)
    (OUT / 'metric_validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


def summarize(df, groups, metrics):
    result = []
    for keys, g in df.groupby(groups, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groups, keys))
        row['seeds'] = len(g)
        assert len(g) == 5 and sorted(g.seed.tolist()) == list(range(5))
        for metric in metrics:
            row[metric + '_mean'] = float(g[metric].mean())
            row[metric + '_sd'] = float(g[metric].std(ddof=1))
        result.append(row)
    return pd.DataFrame(result)


def existing():
    frame = pd.read_csv(REPO_ROOT / 'experiments/exp2/outputs/exp2_dependent_runs.csv')
    rows, sources, saved_ranks, manifest = [], {}, {}, []
    for _, r in frame.iterrows():
        path = ROOT / r['meta.evaluation_artifact']
        with np.load(path) as data:
            y, s = data['Y'], data['S']
        if r.seed in sources:
            assert np.array_equal(sources[r.seed], s)
        sources[r.seed] = s
        metrics, u, raw = assess(y, s)
        recovered = evaluate_sources(y, s)
        assert abs(recovered['mean_mse'] - r.MSE) < 1e-10
        ident = f'run{len(rows):02}'
        saved_ranks[ident + '_aligned'] = u
        saved_ranks[ident + '_raw'] = raw
        rows.append(dict(Method=r.Method, seed=int(r.seed), **metrics,
            MSE=r.MSE, SNR_dB=r['SNR(dB)'], Amari=r.Amari, rank_key=ident,
            artifact=str(path.relative_to(ROOT))))
        manifest.append(dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for seed, s in sources.items():

        for name, values in [('True sources (finite-sample reference)', s),
                             ('Permuted-source independence control',
                              np.column_stack([s[:, 0], np.random.default_rng(700000+seed).permutation(s[:, 1])]))]:
            u = ranks(values)
            tau = float(kendalltau(u[:, 0], u[:, 1]).statistic)
            rows.append(dict(Method=name, seed=int(seed), copula_ISE=integrated_error(u),
                kendall_tau=tau, abs_tau_error=abs(tau-2*THETA/9), raw_copula_ISE=integrated_error(u),
                raw_kendall_tau=tau))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'existing_outputs_per_seed.csv', index=False)
    summary = summarize(result, ['Method'], ['copula_ISE','kendall_tau','abs_tau_error','raw_copula_ISE'])
    summary.to_csv(OUT / 'existing_outputs_summary.csv', index=False)
    np.savez_compressed(OUT / 'existing_output_ranks.npz', **saved_ranks)
    (OUT / 'input_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(summary[['Method','copula_ISE_mean','kendall_tau_mean']].to_string(index=False), flush=True)


def sensitivity():
    rows, fingerprints = [], {}
    for path in sorted(SENS.glob('alpha*_batch*_seed*.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        seed = payload['seed']
        key = (payload['source_sha256'], payload['observations_sha256'])
        assert seed not in fingerprints or fingerprints[seed] == key
        fingerprints[seed] = key
        cfg, old = payload['config'], payload['archived_config']
        assert {k:v for k,v in cfg.items() if k!='batch_size'} == {k:v for k,v in old.items() if k!='batch_size'}
        assert hashlib.sha256((SENS / payload['arrays']).read_bytes()).hexdigest() == payload['arrays_sha256']
        with np.load(SENS / payload['arrays']) as data:
            values, _, _ = assess(data['Y'], data['S'])
            final, _, _ = assess(data['Y_final'], data['S'])
        r = payload['result']
        rows.append(dict(alpha=payload['alpha'], batch_size=payload['batch_size'], seed=seed,
            **values, MSE=r['MSE'], SNR_dB=r['SNR(dB)'], Amari=r['Amari'],
            total_seconds=payload['total_seconds'], peak_MiB=payload['peak_allocated_bytes']/2**20,
            selected_iteration=r['meta.selected_epoch'],
            bandwidth_median=payload['bandwidth_median'], bandwidth_min=payload['bandwidth_min'],
            bandwidth_max=payload['bandwidth_max'], bandwidth_at_floor_fraction=payload['bandwidth_at_floor_fraction'],
            source_row_visits=payload['source_row_visits'], target_row_visits=payload['target_row_visits'],
            final_MSE=payload['final_metrics']['mean_mse'], final_SNR_dB=payload['final_metrics']['mean_snr_db'],
            final_copula_ISE=final['copula_ISE'], final_kendall_tau=final['kendall_tau'],
            baseline_output_max_abs_difference=payload['baseline_output_max_abs_difference']))
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(SENS / 'per_seed_results.csv', index=False)
    if len(rows) == 30:
        metrics = ['MSE','SNR_dB','Amari','copula_ISE','kendall_tau','abs_tau_error',
                   'total_seconds','peak_MiB','bandwidth_median','bandwidth_at_floor_fraction',
                   'selected_iteration','final_MSE','final_SNR_dB','final_copula_ISE','final_kendall_tau']
        summary = summarize(frame, ['alpha','batch_size'], metrics)
        summary.to_csv(SENS / 'summary.csv', index=False)
        baseline = frame.loc[frame.alpha.eq(1) & frame.batch_size.eq(1024)].set_index('seed')
        for metric in ['MSE','SNR_dB','Amari','copula_ISE','kendall_tau']:
            frame['paired_delta_'+metric] = frame[metric] - frame.seed.map(baseline[metric])
        frame.to_csv(SENS / 'per_seed_results.csv', index=False)
        print(summary[['alpha','batch_size','MSE_mean','SNR_dB_mean','copula_ISE_mean','kendall_tau_mean','total_seconds_mean']].to_string(index=False))
        print('All 30 cases complete; inputs and non-varied configuration fields match.')
    else:
        print(f'{len(rows)}/30 sensitivity runs available; summary deferred.')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    validate()
    if '--sensitivity-only' not in sys.argv:
        existing()
    sensitivity()


if __name__ == '__main__':
    main()
