
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
from repo_bootstrap import REPO_ROOT

from pathlib import Path
import hashlib
import itertools
import json
import sys

import numpy as np
import pandas as pd

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))
from audit_metrics.recalculate_article_tables import scenario
from experience_2.benchmark_utils import whiten_observations_np

OUT = ROOT / 'artifacts/metrics/revision_20260917/table6_amari'
METHODS = ['RADICAL', 'DDICA', 'FastICA', 'JADE']


def amari(g):
    q = np.abs(g)
    d = len(q)
    return ((q.sum(1) / q.max(1) - 1).sum()
            + (q.sum(0) / q.max(0) - 1).sum()) / (2*d*(d-1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / 'artifacts/metrics/revision_20260917/experience_2/outputs/exp2_dependent_runs.csv', float_precision='round_trip')
    old = pd.read_csv(ROOT / 'experiments/exp2/outputs/exp2_dependent_runs.csv', float_precision='round_trip')
    data = data[data.Method.isin(METHODS)]
    assert len(data) == 20
    rows, matrices = [], {}
    for row in data.to_dict('records'):
        method, seed = row['Method'], int(row['seed'])
        path = ROOT / row['meta.evaluation_artifact']
        with np.load(path) as z:
            s, y, w, a = (z[key].copy() for key in ('S', 'Y', 'W', 'A'))
        s_replay, x, a_standardized, _ = scenario(2, row)
        np.testing.assert_allclose(s, s_replay, atol=1e-12, rtol=0)
        sc, yc, xc = (v-v.mean(0) for v in (s, y, x))
        _, a_white, whitening, _ = whiten_observations_np(x, a_standardized)
        expected_a = a_white if method == 'DDICA' else a_standardized
        np.testing.assert_allclose(a, expected_a, atol=1e-12, rtol=0)
        b = w @ whitening if method == 'DDICA' else w
        g = w @ a
        np.testing.assert_allclose(g, b @ a_standardized, atol=1e-12, rtol=0)

        b_fit = np.linalg.lstsq(xc, yc, rcond=None)[0].T
        g_fit = b_fit @ a_standardized
        fit_error = np.linalg.norm(yc-xc @ b.T)/np.linalg.norm(yc)
        assert fit_error < 2e-6, (method, seed, fit_error)
        np.testing.assert_allclose(g, g_fit, atol=2e-6, rtol=0)
        score = amari(g)
        assert abs(score-row['Amari']) < 1e-10

        corr = np.corrcoef(yc.T, sc.T)[:2, 2:]
        perm = max(itertools.permutations(range(2)), key=lambda p: sum(abs(corr[p[i], i]) for i in range(2)))
        ya = yc[:, perm]
        beta = (ya*sc).sum(0)/(ya*ya).sum(0)
        mse_sources = np.mean((sc-ya*beta)**2, axis=0)
        mse = mse_sources.mean()
        assert abs(mse-row['MSE']) < 1e-12
        hist = old[(old.Method == method) & (old.seed == seed)].iloc[0]
        assert abs(score-hist.Amari) < 1e-10

        ga = g[list(perm)] * np.sign(np.diag(g[list(perm)]))[:, None]
        cov_s = sc.T @ sc / len(sc)
        rho = cov_s[0, 1] / np.sqrt(cov_s[0, 0]*cov_s[1, 1])
        vals, vecs = np.linalg.eigh(cov_s)
        sqrt_cs = (vecs*np.sqrt(vals)) @ vecs.T
        h = (vecs*(1/np.sqrt(vals))) @ vecs.T
        cov_y = yc.T @ yc / len(yc)
        common_scale = np.sqrt(np.trace(cov_y)/2)
        gn = ga/common_scale
        q = gn @ sqrt_cs
        u, _, vt = np.linalg.svd(q)
        rotation = u @ vt
        assert np.linalg.det(rotation) > 0
        angle = np.arctan2(rotation[1, 0], rotation[0, 0])
        t = np.tan(angle)
        k = rho/(1+np.sqrt(1-rho*rho))
        assert rho > 0 and abs(t) < k
        ideal_g = rotation @ h
        predicted = k/(1-k*k*t*t)
        np.testing.assert_allclose(amari(ideal_g), predicted, atol=1e-11, rtol=0)
        predicted_mse = (1-np.sqrt(1-rho*rho)*np.cos(2*angle))/2
        matrices[f'{method}_{seed}'] = dict(B=b.tolist(), G=g.tolist(),
            G_aligned_common_scale=gn.tolist(), source_covariance=cov_s.tolist(),
            output_covariance=cov_y.tolist(), whitening=whitening.tolist(),
            A_standardized=a_standardized.tolist(), artifact=str(path.relative_to(ROOT)),
            artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(dict(Method=method, seed=seed, Amari=row['Amari'], recomputed_Amari=score, MSE=mse,
            historical_Amari=hist.Amari, historical_MSE=hist.MSE,
            MSE_source_1=mse_sources[0], MSE_source_2=mse_sources[1],
            rho=rho, k=k, angle_degrees=np.degrees(angle),
            amari_whitening_prediction=predicted, amari_prediction_error=score-predicted,
            mse_whitening_prediction=predicted_mse, mse_prediction_error=mse-predicted_mse,
            normalized_whitening_error=np.max(np.abs(q @ q.T-np.eye(2))),
            output_correlation=np.corrcoef(yc.T)[0, 1],
            separator_fit_relative_error=fit_error,
            gain_refit_max_error=np.max(np.abs(g-g_fit))))
    frame = pd.DataFrame(rows).sort_values(['seed', 'Method'])
    frame.to_csv(OUT / 'per_seed_audit.csv', index=False, float_format='%.17g')
    assert frame.normalized_whitening_error.max() < 2e-4
    assert abs(frame.amari_prediction_error).max() < 5e-6
    assert abs(frame.mse_prediction_error).max() < 1e-6
    for metric in ('Amari', 'historical_Amari', 'MSE', 'historical_MSE'):
        frame.pivot(index='seed', columns='Method', values=metric)[METHODS].to_csv(
            OUT / f'{metric}_by_seed.csv', float_format='%.17g')
    (OUT / 'matrices.json').write_text(json.dumps(matrices, indent=2), encoding='utf-8')
    distances = []
    for seed in range(5):
        for left, right in itertools.combinations(METHODS, 2):
            gl = np.array(matrices[f'{left}_{seed}']['G_aligned_common_scale'])
            gr = np.array(matrices[f'{right}_{seed}']['G_aligned_common_scale'])
            distances.append(dict(seed=seed, method_1=left, method_2=right,
                                  max_gain_difference=float(np.max(np.abs(gl-gr)))))
    pd.DataFrame(distances).to_csv(OUT / 'pairwise_gain_differences.csv', index=False)
    assert min(r['max_gain_difference'] for r in distances) > 1e-5
    summary = dict(runs=len(frame), seeds=list(range(5)),
        max_historical_amari_difference=float(abs(frame.Amari-frame.historical_Amari).max()),
        max_separator_fit_relative_error=float(frame.separator_fit_relative_error.max()),
        max_gain_refit_error=float(frame.gain_refit_max_error.max()),
        max_whitening_error=float(frame.normalized_whitening_error.max()),
        max_amari_prediction_error=float(abs(frame.amari_prediction_error).max()),
        max_exact_whitening_amari_prediction_error=float(abs(frame.loc[frame.Method != 'DDICA', 'amari_prediction_error']).max()),
        max_mse_prediction_error=float(abs(frame.mse_prediction_error).max()),
        min_pairwise_gain_difference=min(r['max_gain_difference'] for r in distances),
        amari_spread_by_seed=frame.groupby('seed').Amari.agg(lambda v: v.max()-v.min()).to_dict(),
        rho_by_seed=frame.groupby('seed').rho.first().to_dict(),
        mse_means=frame.groupby('Method').MSE.mean().to_dict(),
        amari_means=frame.groupby('Method').Amari.mean().to_dict(),
        amari_stds=frame.groupby('Method').Amari.std().to_dict())
    (OUT / 'validation.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(frame[['Method','seed','Amari','MSE','angle_degrees','amari_prediction_error']].to_string(index=False))


if __name__ == '__main__':
    main()
