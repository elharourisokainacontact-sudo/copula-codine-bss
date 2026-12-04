import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json
from common import ROOT, atomic_json, digest
import run_exp6 as campaign
from exp6.reporting_details import preflight, enrich_case, checkpoint_details, published_reference

BASE = ROOT / 'exp6'


def check_reporting_sources():
    for path, expected in campaign.read_json(BASE / 'reporting_sha256.json').items():
        assert digest(path) == expected, 'MISMATCH reporting code or archive inventory'


def summarize_with_details():
    check_reporting_sources()
    for case in campaign.load_manifest()['cases']:
        path = BASE / 'outputs' / (case['case_id'] + '.json')
        if path.exists():
            old = campaign.read_json(path)
            if old['status'] == 'running':
                continue
            enrich_case(case)
            new = campaign.read_json(path)
            for key, value in old.items():
                assert new[key] == value, 'Existing result field changed: ' + key
            if new['status'] == 'completed':
                assert new['checkpoint_selection_details'] == checkpoint_details(case, new)
                assert new['published_float32_same_seed'] == published_reference(case)
                atomic_json(BASE / 'validation' / (case['case_id'] + '_details.json'), dict(
                    status='PASS', existing_result_fields_unchanged=True,
                    same_seed_reference_verified=True, plateau_recomputed_from_history=True,
                    paired_snr_difference_verified=True, historical_time_ratio_verified=True,
                    X_archive_comparison_available=new['pairing_details']['X_archived_comparison_available']))
    states = campaign.summarize()
    rows = []
    for case, row in states:
        if row['status'] != 'completed':
            continue
        ref = row['published_float32_same_seed']; selection = row['checkpoint_selection_details']
        rows.append(dict(case_id=case['case_id'], D=case['D'], seed=case['seed'],
            snr_float64_db=row['SNR(dB)'], snr_float32_published_db=ref['SNR(dB)'],
            snr_difference_db=row['paired_float64_minus_float32_snr_db'],
            time_float64_s=row['time_total(s)'], time_float32_published_s=ref['time_total(s)'],
            time_ratio=row['paired_time_ratio_float64_over_float32'], selected_epoch=row['selected_epoch'],
            earlier_admissible_epochs=json.dumps(selection['earlier_admissible_epochs']),
            X_max_abs_difference_vs_archives=row['pairing_details']['X_max_abs_difference_vs_available_archives']))
    campaign.write_csv(BASE / 'outputs/paired_precision_deltas.csv', rows)
    campaign.verify_integrity()
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--case')
    group.add_argument('--status', action='store_true')
    args = parser.parse_args()
    check_reporting_sources(); campaign.verify_integrity()
    if args.status:
        for case, row in summarize_with_details():
            print(case['case_id'], row['status'])
        return
    candidates = [c for c in campaign.load_manifest()['cases'] if c['case_id'] == args.case]
    if len(candidates) != 1:
        parser.error('Unknown case; select one manifest case only')
    case = candidates[0]
    preflight(case)

    campaign.run_one(args.case)
    states = summarize_with_details()
    row = next(r for c, r in states if c['case_id'] == args.case)
    print(json.dumps({k: row.get(k) for k in ['case_id', 'status', 'SNR(dB)', 'time_total(s)',
        'published_float32_same_seed', 'paired_float64_minus_float32_snr_db',
        'paired_time_ratio_float64_over_float32', 'checkpoint_selection_details']}, indent=2))


if __name__ == '__main__':
    main()
