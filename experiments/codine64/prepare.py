import csv, json, sys
import numpy as np
from common import *
from audit_metrics.recalculate_article_tables import scenario
from copula_target_samplers import sample_target_copula
from bss_metrics import METRIC_VERSION, evaluate_sources
from copula_codine_bss_demo import pca_whiten

def read(path):
    return list(csv.DictReader(Path(path).open(encoding='utf-8-sig')))

def main():
    assert not (ROOT / 'manifest.json').exists(), 'Prepared inputs already exist'
    cases = []
    protected = json.loads((ROOT / 'release_checksums.json').read_text())
    for exp, stem, submitted in [(1, 'exp1_independent', 'baseline_exp1'), (2, 'exp2_dependent', 'exp2_dependent_runs'), (3, 'exp3_scalability', 'baseline_exp3')]:
        archive = REV / f'experience_{exp}/outputs/{stem}_runs.csv'
        raw = read(archive)
        current = read(SUBMISSION / f'data/{submitted}.csv')
        ccca = read(SUBMISSION / f'data/new_methods_exp{exp}.csv')
        protected[str(archive)] = digest(archive)
        rows = [r for r in raw if r['Method'] == 'Copula-CODINE BSS']
        rows.sort(key=lambda r: (int(r['N_samples']), int(r['seed'])))
        assert len(rows) == (20 if exp == 3 else 5)
        for row in rows:
            n, seed = int(row['N_samples']), int(row['seed'])
            cid = f'exp{exp}_n{n}_seed{seed}'
            s, x, a, _ = scenario(exp, row)
            artifact = project_path(row['meta.evaluation_artifact'])
            protected[str(artifact)] = digest(artifact)
            with np.load(artifact) as z:
                ds = float(np.max(np.abs(s-z['S'])))
                da = float(np.max(np.abs(a-z['A'])))
                assert array_digest(s) == array_digest(z['S']), ('MISMATCH S', cid, ds)
                assert da <= 2e-12, ('MISMATCH A', cid, da)
                saved_metrics = evaluate_sources(z['Y'], z['S'])
            match = lambda r: int(r['seed']) == seed and int(float(r.get('N_samples', r.get('N', n)))) == n
            published = next(r for r in current if match(r) and r['Method'] == 'Copula-CODINE BSS')
            for key, val in [('SNR(dB)', 'mean_snr_db'), ('|r|', 'mean_abs_corr'), ('MSE', 'mean_mse')]:
                assert abs(saved_metrics[val]-float(published[key])) <= 1e-10, (cid, key)
            competitor = next(r for r in ccca if match(r) and r['method_key'] == 'ccca_known')
            ccca_path = project_path(f'experiments/comparisons/outputs/exp{exp}/ccca_known') / (competitor['case_id'] + '.npz')
            protected[str(ccca_path)] = digest(ccca_path)
            with np.load(ccca_path) as z:
                dx = float(np.max(np.abs(x-z['X'])))
                dca = float(np.max(np.abs(a-z['A'])))
                assert array_digest(s) == array_digest(z['S']), ('MISMATCH CCCA S', cid)

                assert dca <= 2e-12, ('MISMATCH CCCA A', cid, dca)
                assert np.array_equal(x.astype(np.float32), z['X'].astype(np.float32)), ('MISMATCH float32 inputs', cid)
                assert np.array_equal(pca_whiten(x)[0].astype(np.float32),pca_whiten(z['X'])[0].astype(np.float32)), ('MISMATCH whitened float32 inputs', cid)
            cfg = json.loads(row['meta.replay_config_json'])
            size = int(float(row['meta.target_reference_size']))
            family, param = row['meta.target_copula_family'], float(row['meta.target_copula_param'])
            target, _ = sample_target_copula(size, 2, family, param=param, seed=100000+seed)
            path = ROOT / 'inputs' / (cid + '.npz')
            np.savez_compressed(path, X=x, S=s, A=a, target=target)
            comparison = [dict(r, method_series=('Copula-CODINE float32 (archive)' if r['Method']=='Copula-CODINE BSS' else 'Keziou float64 (archive)')) for r in current if match(r) and (r['Method']=='Copula-CODINE BSS' or r['Method'].startswith('Keziou'))]
            comparison.append(dict(competitor, method_series='CCCA float64 (archive)'))
            cases.append(dict(case_id=cid, experiment=exp, N=n, seed=seed, config=cfg,
                target_family=family, target_param=param, target_size=size,
                input_sha256=digest(path), array_sha256={k:array_digest(v) for k,v in dict(X=x,S=s,A=a,target=target).items()},
                pairing=dict(status='verified', archived_sources_bitwise=True, archived_A_max_abs=da,
                    ccca_X_max_abs=dx, ccca_A_max_abs=dca, float32_inputs_bitwise=True, whitened_float32_inputs_bitwise=True,
                    matrix_tolerance=2e-12, original_X_not_retained=True),
                archive_csv=str(archive), archive_artifact=str(artifact), ccca_input_artifact=str(ccca_path),
                archive_row=row, comparison_rows=comparison))
            print('PAIRED', cid, 'max A', da, 'max CCCA X', dx, flush=True)
    assert len(cases)==30
    atomic_json(ROOT/'release_checksums.json', protected)
    atomic_json(ROOT/'manifest.json', dict(metric_version=METRIC_VERSION, cases=cases,
        timeout_seconds=1800, threads=6, target_seed_rule='100000 + seed',
        precision_only_changes='solver_float64.diff', initialization='Original float32 random weights promoted to float64 before training; same RNG state and sample indices'))
    print('READY:', len(cases), 'paired cases')

if __name__ == '__main__': main()
