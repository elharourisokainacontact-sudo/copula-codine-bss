import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, csv, json, shutil, statistics, traceback
from datetime import datetime, timezone
from common import ROOT, PROJECT, atomic_json, digest, project_path
import run_exp6 as campaign
from exp6.reporting_details import preflight, published_reference, checkpoint_details
from exp6.run_with_details import check_reporting_sources, summarize_with_details

BASE = ROOT / 'exp6'
BACKUP = BASE / 'backups/before_remaining_7'
ORDER = [(2, 3), (2, 4)] + [(3, s) for s in range(5)]
EXPECTED = {
    2: [(42.291, 30.47), (36.004, 31.75), (29.087, 29.00), (40.040, 30.05), (29.170, 31.26)],
    3: [(32.281, 38.70), (26.616, 38.15), (28.716, 38.78), (26.509, 39.49), (29.320, 39.70)],
}




def cases():
    return campaign.load_manifest()['cases']


def result_path(c):
    return BASE / 'outputs' / (c['case_id'] + '.json')


def verify_references():
    records = []; aggregates = []
    for c in cases():
        r = published_reference(c)
        snr, seconds = EXPECTED[c['D']][c['seed']]
        assert f"{r['SNR(dB)']:.3f}" == f'{snr:.3f}', 'MISMATCH supplied SNR reference'
        assert f"{r['time_total(s)']:.2f}" == f'{seconds:.2f}', 'MISMATCH supplied time reference'
        records.append(dict(case_id=c['case_id'], **r, supplied_snr_db=snr, supplied_time_s=seconds))
    for d, expected in [(2, (35.32, 6.08, 30.50, 1.07, 1261.16)),
                        (3, (28.69, 2.36, 38.97, .63, 3579.28))]:
        rr = [r for r in records if r['D'] == d]
        values = [statistics.mean(r['SNR(dB)'] for r in rr), statistics.stdev(r['SNR(dB)'] for r in rr),
                  statistics.mean(r['time_total(s)'] for r in rr), statistics.stdev(r['time_total(s)'] for r in rr)]
        ccca = [c['ccca_archive_row'] for c in cases() if c['D'] == d]
        assert all(r['status'] in ('ok', 'completed') for r in ccca)
        values.append(statistics.mean(float(r.get('time_total(s)', r['time_total'])) for r in ccca))
        assert [f'{v:.2f}' for v in values] == [f'{v:.2f}' for v in expected], 'MISMATCH supplied aggregate reference'
        aggregates.append(dict(D=d, float32_snr_mean=values[0], float32_snr_sd=values[1],
            float32_time_mean_s=values[2], float32_time_sd_s=values[3], ccca_time_mean_s=values[4]))
    atomic_json(BASE / 'validation/references_remaining7.json', dict(status='PASS', cases=records, aggregates=aggregates,
        rounding_check='Exact equality after formatting SNR to 3 decimals and per-seed times to 2 decimals; aggregate values to 2 decimals. Calculations retain full CSV precision.'))
    return records


def setup():
    campaign.verify_integrity(); check_reporting_sources(); verify_references()
    if BACKUP.exists():
        return
    BACKUP.mkdir(parents=True)
    for rel in ['outputs/runs_exp6_float64.csv', 'outputs/paired_exp6.csv',
                'outputs/paired_precision_deltas.csv'] + [f'outputs/exp6_d2_n20000_seed{s}.json' for s in range(3)]:
        dest = BACKUP / rel; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / rel, dest)
    unchanged = {}
    for folder in ['inputs', 'outputs']:
        for p in (BASE / folder).iterdir():
            if p.suffix == '.npz' or p.name.endswith('_history.json'):
                unchanged[str(p)] = digest(p)
    document_roots = [project_path('article_bss_R2'), ROOT.parent]
    for folder in document_roots:
        for p in folder.glob('*'):
            if p.is_file() and p.suffix in ('.tex', '.bib', '.pdf'):
                unchanged[str(p)] = digest(p)
        for name in ['response_R2', 'supplementary', '07_latex_source', '03_manuscript', '05_supplementary']:
            if (folder / name).exists():
                for p in (folder / name).rglob('*'):
                    if p.is_file() and p.suffix in ('.tex', '.bib', '.pdf'):
                        unchanged[str(p)] = digest(p)
    atomic_json(BACKUP / 'unchanged_artifacts_sha256.json', unchanged)
    atomic_json(BASE / 'validation/completion_script_sha256.json', {str(Path(__file__).resolve()): digest(__file__)})


def canonicalize_times():
    for c in cases():
        path = result_path(c)
        if not path.exists():
            continue
        r = campaign.read_json(path)
        value = r.get('time_total(s)')
        if r['status'] == 'completed':
            assert isinstance(value, (float, int)), 'Missing original total time'
        if 'time_total_s' in r:
            assert r['time_total_s'] == value, 'MISMATCH canonical total time'
        else:
            r['time_total_s'] = value
            atomic_json(path, r)


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None




def rebuild():
    canonicalize_times()
    states = summarize_with_details()

    for filename in ['runs_exp6_float64.csv', 'paired_exp6.csv', 'paired_precision_deltas.csv']:
        path = BASE / 'outputs' / filename
        if not path.exists():
            continue
        with path.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            source = r.get('time_total(s)', r.get('time_float64_s', ''))
            if 'time_total_s' in r and r['time_total_s']:
                assert float(r['time_total_s']) == float(source)
            r['time_total_s'] = source
            if 'time_float32_published_s' in r:
                r['published_float32_time_total_s'] = r['time_float32_published_s']
        campaign.write_csv(path, rows)
    done = [(c, r) for c, r in states if r['status'] == 'completed']
    summaries = []
    for d in (2, 3):
        group = [(c, r) for c, r in done if c['D'] == d]
        archived = [c['archive_row'] for c in cases() if c['D'] == d]
        s32 = mean_sd([float(r['SNR(dB)']) for r in archived])
        t32 = mean_sd([float(r['time_total(s)']) for r in archived])
        if not group:
            continue
        s64 = mean_sd([r['SNR(dB)'] for _, r in group]); t64 = mean_sd([r['time_total_s'] for _, r in group])
        delta = [r['paired_float64_minus_float32_snr_db'] for _, r in group]
        ratios = [r['paired_time_ratio_float64_over_float32'] for _, r in group]
        dt = [r['time_total_s'] - float(c['archive_row']['time_total(s)']) for c, r in group]
        ccca = [c['ccca_archive_row'] for c in cases() if c['D'] == d]
        ccca_mean = statistics.mean(float(r.get('time_total(s)', r['time_total'])) for r in ccca)
        summary = dict(D=d, n_float64=len(group), n_float32=5,
            snr_float64_mean=s64[0], snr_float64_sd=s64[1], snr_float32_mean=s32[0], snr_float32_sd=s32[1],
            time_total_s_mean=t64[0], time_total_s_sd=t64[1], published_float32_time_total_s_mean=t32[0], published_float32_time_total_s_sd=t32[1],
            paired_snr_difference_mean=statistics.mean(delta), paired_snr_difference_sd=statistics.stdev(delta) if len(delta)>1 else None,
            paired_snr_positive_count=sum(x>0 for x in delta), paired_snr_zero_count=sum(x==0 for x in delta),
            paired_time_difference_mean_s=statistics.mean(dt), paired_time_difference_sd_s=statistics.stdev(dt) if len(dt)>1 else None,
            mean_paired_time_ratio_64_32=statistics.mean(ratios), ccca_time_total_s_mean=ccca_mean,
            ratio_mean_time_codine64_over_ccca64=t64[0]/ccca_mean,
            selected_epoch_changes_vs_archive=sum(int(c['archive_row']['meta.selected_epoch'])!=r['selected_epoch'] for c,r in group))
        summaries.append(summary)
    checkpoint_rows = []
    for c, r in done:
        k = r['checkpoint_selection_details']
        checkpoint_rows.append(dict(case_id=c['case_id'],D=c['D'],seed=c['seed'],selected_epoch=k['selected_epoch'],
            minimum_eligible_mmd2=k['minimum_eligible_mmd2'],minimum_mmd2_epochs=json.dumps(k['minimum_mmd2_epochs']),
            plateau_threshold_mmd2=k['plateau_threshold_mmd2'],earlier_admissible_epochs=json.dumps(k['earlier_admissible_epochs'])))
    campaign.write_csv(BASE / 'outputs/summary_exp6_float64.csv', summaries)
    campaign.write_csv(BASE / 'outputs/checkpoints_exp6.csv', checkpoint_rows)
    atomic_json(BASE / 'outputs/final_summary.json', dict(completed=len(done), total=10, dimensions=summaries))
    return states


def final_checks():
    for p, h in campaign.read_json(BACKUP / 'unchanged_artifacts_sha256.json').items():
        assert digest(p) == h, 'MISMATCH pre-existing artifact: ' + p
    for seed in range(3):
        rel = f'outputs/exp6_d2_n20000_seed{seed}.json'
        old = campaign.read_json(BACKUP / rel); new = campaign.read_json(BASE / rel)
        assert all(new[k] == v for k,v in old.items()), 'Prior result field changed'
    rows = []
    for c in cases():
        if not result_path(c).exists():
            continue
        r = campaign.read_json(result_path(c))
        if r['status'] != 'completed':
            rows.append(dict(case_id=c['case_id'],status=r['status'])); continue
        assert r['time_total_s'] == r['time_total(s)']
        assert r['checkpoint_selection_details'] == checkpoint_details(c,r)
        assert r['paired_float64_minus_float32_snr_db'] == r['SNR(dB)']-float(c['archive_row']['SNR(dB)'])
        assert r['paired_time_ratio_float64_over_float32'] == r['time_total_s']/float(c['archive_row']['time_total(s)'])
        assert r['counts'] == dict(batch_calls=7000,critic_updates=3000,separator_updates=1000)
        assert campaign.read_json(BASE/'validation'/(c['case_id']+'.json'))['status']=='PASS'
        p = r['pairing_details']
        assert p['X_max_abs_difference_fresh_vs_frozen'] == 0
        assert max(p['published_metadata_gaps'].values()) == 0
        rows.append(dict(case_id=c['case_id'],status='PASS',canonical_time_exact=True,checkpoint_verified=True,pairing_verified=True))
    atomic_json(BASE / 'validation/final_completion_check.json',dict(status='PASS',
        protected_files_unchanged=campaign.verify_integrity(),prior_three_results_unchanged=True,cases=rows))


def run_remaining():
    setup(); rebuild()
    completed_order = []
    for d, seed in ORDER:
        c = next(c for c in cases() if c['D']==d and c['seed']==seed)
        cid = c['case_id']
        atomic_json(BASE/'remaining_campaign_state.json',dict(status='running',current_case=cid,completed_in_order=completed_order))
        print('NEXT',cid,flush=True)
        try:
            preflight(c)
            campaign.run_one(cid)
            row = campaign.read_json(result_path(c))
            if row['status'] != 'completed' or row.get('process_returncode',0) != 0:
                raise RuntimeError('Non-completed case or nonzero worker return code')
            rebuild()
        except BaseException as exc:
            if result_path(c).exists():
                row = campaign.read_json(result_path(c))
            else:
                row = dict(case_id=cid,D=d,N=c['N'],seed=seed,status='MISMATCH' if 'MISMATCH' in str(exc) else 'failed')
            if row['status'] in ('completed','running'):
                row['status']='validation_failed'
            row['completion_dispatch_error']=repr(exc)
            atomic_json(result_path(c),row)
            canonicalize_times()
            atomic_json(BASE/'remaining_campaign_state.json',dict(status='stopped_on_failure',failed_case=cid,
                failed_status=row['status'],completed_in_order=completed_order,error=repr(exc)))
            try:rebuild()
            except Exception as report_exc:pass
            print('STOP',cid,row['status'],repr(exc),flush=True)
            return 2
        row = campaign.read_json(result_path(c))
        completed_order.append(cid)
        print('RECORDED',cid,'SNR',row['SNR(dB)'],'time_total_s',row['time_total_s'],flush=True)
    final_checks()
    atomic_json(BASE/'remaining_campaign_state.json',dict(status='completed',completed_in_order=completed_order))
    print('COMPLETE 10/10',flush=True)
    return 0


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--remaining',action='store_true')
    group.add_argument('--report',action='store_true')
    args=parser.parse_args()
    if args.report:
        setup();rebuild();final_checks()
    else:
        raise SystemExit(run_remaining())
