from common import *
import argparse, csv, io, math, shutil, statistics, subprocess, time
from datetime import datetime, timezone

EXP6 = ROOT / 'exp6'
METRICS = ['SNR(dB)', '|r|', 'MSE', 'Amari', 'time_total(s)']


def read_json(path):
    return resolve_records(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def load_manifest():
    return read_json(EXP6 / 'manifest.json')


def verify_integrity():
    count = verify_protected()
    paths = [EXP6 / 'release_dependency_checksums.json', EXP6 / 'source_sha256.json']
    for path in paths:
        if path.exists():
            for file, sha in read_json(path).items():
                if digest(file) != sha:
                    raise RuntimeError('MISMATCH protected file: ' + file)
                count += 1
    return count




def prepare():
    if (EXP6 / 'manifest.json').exists():
        verify_integrity()
        return
    import numpy as np
    from dataclasses import asdict
    from experience_4.run_exp4_gumbel_tau_dimensionality import make_scenario, gumbel_dimension_config
    from copula_target_samplers import sample_target_copula
    from bss_metrics import METRIC_VERSION, evaluate_sources
    assert METRIC_VERSION == 'centered-reference-ls-v1'
    verify_integrity()
    for name in ['inputs', 'outputs', 'logs', 'validation']:
        (EXP6 / name).mkdir(exist_ok=True)
    archive = REV / 'experience_4/outputs/exp4_gumbel_tau030_runs.csv'
    with archive.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    source_files = [archive, ROOT / 'solver_float64.py', ROOT / 'common.py',
                    ROOT / 'run_exp6.py', ROOT / 'run_exp6_case.py']
    source_files += [project_path(p) for p in [
        'experiments/exp6/run_exp4_gumbel_tau_dimensionality.py',
        'experiments/exp6/benchmark_utils.py', 'codine_experiment_utils.py',
        'copula_target_samplers.py', 'bss_metrics.py', 'experiments/ccca_d2/run_a6.py',
        'experiments/ccca_d3/run_campaign_d3.py']]
    cases = []
    for d in (2, 3):
        for seed in range(5):
            selected = [r for r in rows if int(r['D']) == d and int(r['seed']) == seed
                        and r['Method'] == 'Copula-CODINE BSS']
            assert len(selected) == 1, 'MISMATCH archive row count'
            row = selected[0]
            assert row['status'] == 'ok' and row['meta.metric_version'] == METRIC_VERSION
            n = int(row['N_samples']); tau = float(row['target_kendall_tau'])
            assert n == 20000 and tau == .30
            cfg = json.loads(row['meta.replay_config_json'])
            expected = json.loads(json.dumps(asdict(gumbel_dimension_config(seed, n, 1000, d))))
            assert cfg == expected, 'MISMATCH archived configuration'
            s, x, a, meta = make_scenario(d, seed, n, tau)
            gaps = {k: abs(float(meta[k]) - float(row[k])) for k in
                    ['empirical_tau_mean', 'mixing_condition_number']}
            assert all(math.isfinite(v) and v <= 1e-9 for v in gaps.values()), 'MISMATCH pairing'
            artifact = project_path(row['meta.evaluation_artifact'])
            source_files.append(artifact)
            with np.load(artifact) as z:
                for name, val in [('S', s), ('A', a)]:
                    assert array_digest(val) == array_digest(z[name]), 'MISMATCH archived ' + name
                archived_metrics = evaluate_sources(z['Y'], z['S'])
            for key, metric in [('SNR(dB)', 'mean_snr_db'), ('|r|', 'mean_abs_corr'), ('MSE', 'mean_mse')]:
                assert abs(archived_metrics[metric] - float(row[key])) <= 1e-10, 'MISMATCH archive metric'
            ccca_file = project_path(f'experiments/ccca_d2/outputs/seed{seed}.json' if d == 2 else f'experiments/ccca_d3/outputs/d3_ccca_seed{seed}.json')
            ccca = read_json(ccca_file)
            source_files.append(ccca_file)
            assert ccca['status'] in ('completed', 'ok'), 'MISMATCH CCCA status'
            ccca_hash_match = None
            if d == 3:
                raw = {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                       for k, v in dict(X=x, S=s, A_eff=a).items()}
                assert raw == ccca['data_sha256'], 'MISMATCH CCCA D3 arrays'
                ccca_hash_match = True
            else:
                assert ccca['pairing'] == 'ok'
                assert all(abs(float(v)) <= 1e-9 for v in ccca['pairing_gaps'].values())
            family = row['meta.target_copula_family']
            param = float(row['meta.target_copula_param'])
            size = int(row['meta.target_reference_size'])
            assert family == 'gumbel' and param == 10 / 7 and size == 20000
            target, _ = sample_target_copula(size, d, family, param=param, seed=100000 + seed)
            cid = f'exp6_d{d}_n{n}_seed{seed}'
            path = EXP6 / 'inputs' / (cid + '.npz')
            assert not path.exists(), 'Frozen input already present; inspect before preparing again'
            np.savez_compressed(path, X=x, S=s, A=a, target=target)
            cases.append(dict(case_id=cid, experiment=6, D=d, N=n, seed=seed, config=cfg,
                target_family=family, target_param=param, target_size=size, target_seed=100000 + seed,
                input_sha256=digest(path),
                array_sha256={k: array_digest(v) for k, v in dict(X=x, S=s, A=a, target=target).items()},
                scenario_meta=meta,
                pairing=dict(status='verified', archived_S_bitwise=True, archived_A_bitwise=True,
                    original_X_not_retained=True, X_from_original_generator=True,
                    published_metadata_gaps=gaps, metadata_tolerance=1e-9,
                    ccca_D3_arrays_bitwise=ccca_hash_match,
                    ccca_D2_check='A6 metadata pairing; no archived X hash' if d == 2 else None),
                archive_csv=str(archive), archive_artifact=str(artifact), archive_row=row,
                ccca_archive_file=str(ccca_file), ccca_archive_row=ccca))
    atomic_json(EXP6 / 'source_sha256.json', {str(p): digest(p) for p in source_files})
    atomic_json(EXP6 / 'manifest.json', dict(cases=cases, threads=6, timeout_seconds=1800,
        requested_now='exp6_d2_n20000_seed0', policy='One explicitly requested case per command; no automatic next seed'))
    print('Prepared 10 cases; no training performed.', flush=True)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    tmp = path.with_suffix('.csv.tmp'); tmp.write_text(buf.getvalue(), encoding='utf-8'); tmp.replace(path)


def summarize():
    info = load_manifest(); flat = []; paired = []; states = []
    for c in info['cases']:
        p = EXP6 / 'outputs' / (c['case_id'] + '.json')
        r = read_json(p) if p.exists() else dict(status='remaining')
        states.append((c, r))
        base = {k: c[k] for k in ['case_id', 'D', 'N', 'seed']}
        flat.append(dict(base, status=r['status'], **{k: r.get(k) for k in
            METRICS + ['time_core(s)', 'selected_epoch', 'stop_reason', 'peak_cuda_allocated_bytes', 'peak_cuda_reserved_bytes', 'empirical_tau_mean']}))
        for label, val in [('Copula-CODINE float64', r), ('Copula-CODINE float32 (archive)', c['archive_row']), ('CCCA float64 (archive)', c['ccca_archive_row'])]:
            if val.get('status') not in ('completed', 'ok'):
                continue
            paired.append(dict(base, method=label, **{k: float(val.get(k, val.get('time_total'))) for k in METRICS}))
    write_csv(EXP6 / 'outputs/runs_exp6_float64.csv', flat)
    write_csv(EXP6 / 'outputs/paired_exp6.csv', paired)
    return states


def validate_case(cid):
    import numpy as np
    c = next(c for c in load_manifest()['cases'] if c['case_id'] == cid)
    r = read_json(EXP6 / 'outputs' / (cid + '.json'))
    if r['status'] != 'completed':
        return
    m = load_module(64); m.torch.set_num_threads(6)
    with np.load(EXP6 / 'outputs' / (cid + '.npz')) as z:
        for k in ['X', 'S', 'A']:
            assert array_digest(z[k]) == c['array_sha256'][k], 'MISMATCH retained ' + k
        met = m.evaluate_demixing(z['Y'], z['S'], z['W'], z['A'])
    gaps = {a: abs(r[a] - met[b]) for a, b in [('SNR(dB)', 'mean_snr_db'), ('|r|', 'mean_abs_corr'), ('MSE', 'mean_mse'), ('Amari', 'amari')]}
    assert all(v <= 1e-12 for v in gaps.values()), 'MISMATCH serialized metrics'
    h = read_json(EXP6 / 'outputs' / (cid + '_history.json'))
    cfg = c['config']
    assert len(h['kl']) == 1000 and len(h['checkpoint_mmd2']) == 10
    eligible = [(e, v) for e, v in zip(h['snr_epochs'], h['checkpoint_mmd2']) if e >= cfg['checkpoint_min_epoch']]
    limit = min(v for _, v in eligible) * (1 + cfg['checkpoint_mmd_rel_tolerance'])
    selected = max(e for e, v in eligible if v <= limit)
    assert selected == r['selected_epoch'], 'MISMATCH checkpoint'
    assert r['counts'] == dict(batch_calls=7000, critic_updates=3000, separator_updates=1000)
    assert all(v == 'torch.float64' for k, v in r['dtype_audit'].items() if not k.endswith('_step'))
    assert r['metric_version'] == 'centered-reference-ls-v1'
    protected = verify_integrity()
    atomic_json(EXP6 / 'validation' / (cid + '.json'), dict(status='PASS',
        saved_inputs_bitwise=True, metric_gaps=gaps, metric_tolerance=1e-12,
        selected_epoch_verified=selected, counts_verified=True, float64_verified=True,
        protected_files_unchanged=protected))


def run_one(cid):
    info = load_manifest()
    assert cid in [c['case_id'] for c in info['cases']], 'Unknown case'
    verify_integrity()
    dest = EXP6 / 'outputs' / (cid + '.json')
    if dest.exists():
        old = read_json(dest)
        if old['status'] not in ('running', 'interrupted'):
            print('SKIP', cid, old['status']); summarize(); return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        shutil.copy2(dest, dest.with_name(cid + '_previous_' + stamp + '.json'))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='6', MKL_NUM_THREADS='6')
    cmd = [sys.executable, '-B', '-u', str(ROOT / 'run_exp6_case.py'), '--case', cid]
    started = time.perf_counter()
    print('Launching ONE case:', cid, flush=True)
    with (EXP6 / 'logs' / (cid + '.log')).open('a', encoding='utf-8') as log:
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            rc = process.wait(timeout=info['timeout_seconds'])
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            process.terminate(); process.wait()
            row = read_json(dest) if dest.exists() else dict(case_id=cid)
            row.update(status='timeout' if isinstance(exc, subprocess.TimeoutExpired) else 'interrupted',
                       process_wall_seconds=time.perf_counter() - started)
            atomic_json(dest, row); summarize()
            return
    row = read_json(dest) if dest.exists() else dict(case_id=cid, status='failed', error='Worker did not create JSON')
    if row['status'] == 'running':
        row.update(status='failed', error=f'Worker exited with code {rc} without a terminal JSON')
    row['process_returncode'] = rc; row['process_wall_seconds'] = time.perf_counter() - started
    atomic_json(dest, row)
    try:
        validate_case(cid)
    except Exception as exc:
        row.update(status='MISMATCH', final_validation_error=repr(exc))
        atomic_json(dest, row)
        summarize();  raise
    summarize()
    print(json.dumps({k: row.get(k) for k in ['case_id', 'status'] + METRICS + ['selected_epoch', 'stop_reason', 'peak_cuda_allocated_bytes']}, indent=2), flush=True)
    if row['status'] in ('MISMATCH', 'validation_failed'):
        raise SystemExit(2)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--status', action='store_true')
    group.add_argument('--case')
    args = p.parse_args()
    if args.prepare:
        prepare(); summarize()
    elif args.status:
        for c, r in summarize():
            print(c['case_id'], r['status'])
    else:
        run_one(args.case)
