from common import ROOT, PROJECT, atomic_json, array_digest, digest, project_path, resolve_records
import csv, json, math
import numpy as np

BASE = ROOT / 'exp6'


def read(path):
    return resolve_records(json.loads(path.read_text(encoding='utf-8')))


def published_reference(case):
    with open(case['archive_csv'], encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['Method'] == 'Copula-CODINE BSS'
                and int(r['D']) == case['D'] and int(r['seed']) == case['seed']]
    assert len(rows) == 1, 'MISMATCH published same-seed row'
    row = rows[0]
    assert row == case['archive_row'], 'MISMATCH published reference changed'
    if case['D'] == 2:

        snr, seconds = [(42.291, 30.47), (36.004, 31.75), (29.087, 29.00),
                        (40.040, 30.05), (29.170, 31.26)][case['seed']]
        assert abs(float(row['SNR(dB)']) - snr) <= .0005
        assert abs(float(row['time_total(s)']) - seconds) <= .005
    return dict(D=case['D'], seed=case['seed'], N=case['N'],
                source_csv=case['archive_csv'], source_sha256=digest(case['archive_csv']),
                **{k: float(row[k]) for k in ['SNR(dB)', '|r|', 'MSE', 'Amari', 'time_total(s)']})


def preflight(case):
    if not case.get('archive_artifact'):
        raise FileNotFoundError('Original pairing arrays are not redistributed; array validation is unavailable.')
    from experience_4.run_exp4_gumbel_tau_dimensionality import make_scenario
    path = BASE / 'inputs' / (case['case_id'] + '.npz')
    assert digest(path) == case['input_sha256'], 'MISMATCH frozen NPZ'
    s, x, a, meta = make_scenario(case['D'], case['seed'], case['N'], .30)
    fresh = dict(X=x, S=s, A=a)
    with np.load(path) as z:
        for k, value in fresh.items():
            assert array_digest(value) == array_digest(z[k]) == case['array_sha256'][k], 'MISMATCH regenerated ' + k
        gap_frozen = float(np.max(np.abs(x - z['X'])))
    with np.load(case['archive_artifact']) as z:
        for k in ['S', 'A']:
            assert array_digest(fresh[k]) == array_digest(z[k]), 'MISMATCH published ' + k
        published_has_x = 'X' in z.files
    gaps = {k: abs(float(meta[k]) - float(case['archive_row'][k]))
            for k in ['empirical_tau_mean', 'mixing_condition_number']}
    assert all(math.isfinite(v) and v <= 1e-9 for v in gaps.values()), 'MISMATCH pairing metadata'
    inventory = read(BASE / 'validation/archive_x_inventory.json')
    assert not inventory['errors'], 'Archive X inventory has unreadable files'
    matches = inventory['matches'][case['case_id']]
    for item in matches:
        assert digest(item['path']) == item['sha256'], 'MISMATCH archived X file'
    archived_gap = max((i['X_max_abs_difference'] for i in matches), default=None)
    result = dict(status='verified',
        X_origin='Regenerated with historical make_scenario, frozen locally, then loaded from that new NPZ for training; not read from a historical X archive.',
        generator=str(project_path('experiments/exp6/run_exp4_gumbel_tau_dimensionality.py')),
        generator_sha256=digest(project_path('experiments/exp6/run_exp4_gumbel_tau_dimensionality.py')),
        fresh_regeneration_matches_frozen_arrays_bitwise=True,
        X_max_abs_difference_fresh_vs_frozen=gap_frozen,
        published_S_bitwise=True, published_A_bitwise=True,
        published_metadata_gaps=gaps, published_metadata_tolerance=1e-9,
        published_evaluation_artifact_contains_X=published_has_x,
        X_archived_comparison_available=bool(matches),
        X_max_abs_difference_vs_available_archives=archived_gap,
        X_archive_comparisons=matches,
        X_archive_gap_explanation=('Maximum over matching archived X arrays.' if matches else
            'Not measurable: no matching historical X array found in the inspected project NPZ archives. '
            'A zero fresh-versus-frozen gap is not evidence of a zero gap against unretained historical X.'),
        inventory_file='validation/archive_x_inventory.json',
        inventory_npz_scanned=inventory['npz_scanned'])
    atomic_json(BASE / 'validation' / (case['case_id'] + '_pairing_details.json'), result)
    published_reference(case)
    return result


def checkpoint_details(case, row):
    h = read(BASE / 'outputs' / (case['case_id'] + '_history.json'))
    cfg = case['config']
    values = [(int(e), float(v)) for e, v in zip(h['snr_epochs'], h['checkpoint_mmd2'])]
    eligible = [(e, v) for e, v in values if e >= cfg['checkpoint_min_epoch']]
    minimum = min(v for _, v in eligible)
    multiplier = 1 + cfg['checkpoint_mmd_rel_tolerance']
    threshold = minimum * multiplier
    admissible = [e for e, v in eligible if v <= threshold]
    selected = max(admissible)
    assert selected == row['selected_epoch'], 'MISMATCH plateau choice'
    earlier = [e for e in admissible if e < selected]
    selected_value = dict(values)[selected]
    assert selected_value == row['selected_target_mmd2'], 'MISMATCH selected MMD'
    return dict(rule='latest checkpoint on target-copula MMD plateau',
        eligible_epoch_min=cfg['checkpoint_min_epoch'], eligible_epochs=[e for e, _ in eligible],
        minimum_eligible_mmd2=minimum, minimum_mmd2_epochs=[e for e, v in eligible if v == minimum],
        plateau_multiplier=multiplier, plateau_threshold_mmd2=threshold,
        admissible_epochs=admissible, selected_epoch=selected, selected_mmd2=selected_value,
        earlier_admissible=bool(earlier), earlier_admissible_epochs=earlier,
        selection_uses_reference_sources=False,
        reason=f'Epoch {selected} is the latest eligible checkpoint with target MMD2 <= {threshold:.17g} '
               f'(1.25 times the eligible minimum {minimum:.17g}). Earlier admissible epochs: {earlier}. '
               'The rule chooses the latest admissible epoch, not the smallest MMD2 or the highest SNR.',
        checkpoints=[dict(epoch=e, mmd2=v, eligible=e >= cfg['checkpoint_min_epoch'],
                          within_plateau=e in admissible) for e, v in values])


def enrich_case(case):
    path = BASE / 'outputs' / (case['case_id'] + '.json')
    if not path.exists():
        return
    row = read(path)
    pairing_path = BASE / 'validation' / (case['case_id'] + '_pairing_details.json')
    pairing = read(pairing_path) if pairing_path.exists() else preflight(case)
    reference = published_reference(case)
    row['pairing_details'] = pairing
    row['published_float32_same_seed'] = reference
    if row['status'] == 'completed':
        row['checkpoint_selection_details'] = checkpoint_details(case, row)
        row['paired_float64_minus_float32_snr_db'] = row['SNR(dB)'] - reference['SNR(dB)']
        row['paired_time_ratio_float64_over_float32'] = row['time_total(s)'] / reference['time_total(s)']
        row['paired_time_ratio_note'] = 'Float32 time is historical, measured in another session; no precision-effect inference.'
    atomic_json(path, row)


