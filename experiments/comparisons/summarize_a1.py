from __future__ import annotations
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
A1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(A1_DIR))
import a1_common as C
OUT = A1_DIR / 'outputs'
CODINE = 'Copula-CODINE BSS'
FAMILY_LABEL = {'gaussian': 'Gaussian', 'amh': 'AMH', 'gumbel': 'Gumbel'}

def load(exp: int) -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in (OUT / f'exp{exp}').glob('*/*.json') if not p.name.endswith('_history.json')]
    return pd.DataFrame(rows)

def sci(v: float) -> tuple[str, int]:
    e = int(math.floor(math.log10(abs(v)))) if v != 0 else 0
    return (f'{v / 10 ** e:.2f}', e)

def fmt(metric: str, mean: float, sd: float) -> str:
    if not np.isfinite(mean):
        return 'n/a'
    if metric == 'SNR(dB)' or metric == 'time_total(s)':
        return f'\\({mean:.2f}\\pm{sd:.2f}\\)'
    if metric == '|r|':
        return f'\\({mean:.6f}\\pm{sd:.6f}\\)'
    if metric == 'Amari':
        return f'\\({mean:.6f}\\pm{sd:.6f}\\)'
    (m, em) = sci(mean)
    (s, es) = sci(sd) if sd > 0 else ('0.00', 0)
    return f'\\({m}\\times 10^{{{em}}}\\pm{s}\\times 10^{{{es}}}\\)'
METRICS = ['SNR(dB)', '|r|', 'MSE', 'Amari', 'time_total(s)']
PAPER = {1: ['ccca_known', 'ecopica', 'corinfomax'], 2: ['ccca_known', 'ecopica', 'corinfomax'], 3: ['ccca_known'], 4: ['ccca_known'], 5: ['ccca_known']}
PAPER_LABEL = {'ccca_known': 'CCCA (known \\(\\theta\\))', 'ecopica': 'ECOPICA', 'corinfomax': 'CorInfoMax'}
PAPER_LABEL_EXP1 = {**PAPER_LABEL, 'ccca_known': 'CCCA (independence target)'}

def paper_groups(exp: int, df: pd.DataFrame):
    labels = PAPER_LABEL_EXP1 if exp == 1 else PAPER_LABEL
    for key in PAPER[exp]:
        g = df[df.method_key.eq(key)]
        if not g.empty:
            yield (labels[key], g)

def stats(group: pd.DataFrame, metric: str) -> tuple[float, float]:
    if not group['status'].eq('ok').all() or metric not in group:
        return (float('nan'), float('nan'))
    v = group[metric].astype(float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)

def latex_row(prefix: list[str], group: pd.DataFrame) -> str:
    cells = prefix + [fmt(m, *stats(group, m)) for m in METRICS]
    return ' &\n'.join(cells) + ' \\\\' + '\n'

def baseline_codine(exp: int) -> pd.DataFrame:
    df = pd.read_csv(C.BASELINE[exp])
    return df[df['Method'] == CODINE].copy()

def paired(exp: int, runs: pd.DataFrame) -> pd.DataFrame:
    base = baseline_codine(exp)
    keys = {1: ['seed'], 2: ['seed'], 3: ['seed', 'N'], 4: ['seed', 'ratio'], 5: ['seed', 'family', 'profile']}[exp]
    base = base.rename(columns={'source_copula_family': 'family', 'source_profile': 'profile', 'N_samples': 'N', 'theta_ratio_requested': 'ratio'})
    base = base[keys + ['SNR(dB)']].rename(columns={'SNR(dB)': 'SNR_codine'})
    sizes = C.EXP3_SIZES if exp == 3 else (C.N_SAMPLES,)
    runs = runs[runs['N'].isin(sizes)]
    m = runs[runs['status'].eq('ok')].merge(base, on=keys, how='left')
    m['delta_codine_minus_method'] = m['SNR_codine'] - m['SNR(dB)']
    return m

def main() -> None:
    for exp in (1, 2, 3, 4, 5):
        runs = load(exp)
        if runs.empty:
            continue
        sizes = C.EXP3_SIZES if exp == 3 else (C.N_SAMPLES,)
        runs = runs[runs['N'].isin(sizes)] if runs['N'].isin(sizes).any() else runs
        runs.to_csv(OUT / f'runs_exp{exp}.csv', index=False)
        expected = len(C.cases(exp))
        for (method, g) in runs.groupby('Method', sort=False):
            stops = g.get('meta.stop_reason', pd.Series(dtype=str)).value_counts().to_dict()
            pairs = pd.Series([json.loads(p)['status'] for p in g['pairing']]).value_counts().to_dict()
            gap = float(g['max_identity_gap'].max()) if 'max_identity_gap' in g else float('nan')
        if 'oracle_rotation_snr' in runs:
            o = runs.drop_duplicates('case_id')['oracle_rotation_snr'].astype(float)
        tex = []
        if exp in (1, 2):
            for (method, g) in runs.groupby('Method', sort=False):
                st = {m: stats(g, m) for m in METRICS}
            tex = [latex_row([f'\\revisiontext{{{lab}}}'], g) for (lab, g) in paper_groups(exp, runs)]
            (OUT / f'table{(5 if exp == 1 else 6)}_rows.tex').write_text('\n'.join(tex), encoding='utf-8')
        if exp == 4:
            for ratio in C.EXP4_RATIOS:
                for (method, g) in runs[np.isclose(runs.ratio.astype(float), ratio)].groupby('Method', sort=False):
                    st = {m: stats(g, m) for m in METRICS}
                sub = runs[np.isclose(runs.ratio.astype(float), ratio)]
                tex += [latex_row([f'{ratio:.2f}', f'\\revisiontext{{{lab}}}'], g) for (lab, g) in paper_groups(exp, sub)]
            (OUT / 'table8_rows.tex').write_text('\n'.join(tex), encoding='utf-8')
        if exp == 3:
            for n_obs in C.EXP3_SIZES:
                for (method, g) in runs[runs.N.eq(n_obs)].groupby('Method', sort=False):
                    st = {m: stats(g, m) for m in METRICS}
                    mem = g['peak_cuda_allocated_bytes'].astype(float).max() / 2 ** 30
                tex += [latex_row([str(n_obs), f'\\revisiontext{{{lab}}}'], g) for (lab, g) in paper_groups(exp, runs[runs.N.eq(n_obs)])]
            (OUT / 'table7_rows.tex').write_text('\n'.join(tex), encoding='utf-8')
        if exp == 2:
            t12 = []
            ok_runs = runs[runs.status.eq('ok')]
            paper_keys = set(PAPER[2])
            for (method, g) in ok_runs.groupby('Method', sort=False):
                (d, t, e) = (10000.0 * g.DC_aligned, g.tau_aligned, g.abs_tau_error)
                (dr, tr) = (10000.0 * g.DC_raw, g.tau_raw)
                if g.method_key.iloc[0] not in paper_keys:
                    continue
                lab = PAPER_LABEL[g.method_key.iloc[0]]
                t12.append(f'\\revisiontext{{{lab}}}' + '\n' + f'& \\({d.mean():.3f}\\pm{d.std():.3f}\\)' + '\n' + f'& \\({t.mean():.4f}\\pm{t.std():.4f}\\)' + '\n' + f'& \\({e.mean():.4f}\\pm{e.std():.4f}\\) \\\\' + '\n')
            (OUT / 'table12_rows.tex').write_text('\n'.join(t12), encoding='utf-8')
        if exp == 5:
            groups = [(FAMILY_LABEL[f], runs[runs.family.eq(f)]) for f in C.EXP5_FAMILIES]
            groups.append(('Overall mean', runs))
            for (label, gf) in groups:
                for (method, g) in gf.groupby('Method', sort=False):
                    st = {m: stats(g, m) for m in METRICS}
                tex += [latex_row([label, f'\\revisiontext{{{lab}}}'], g) for (lab, g) in paper_groups(exp, gf)]
            (OUT / 'table9_rows.tex').write_text('\n'.join(tex), encoding='utf-8')
        pr = paired(exp, runs)
        pr.to_csv(OUT / f'paired_vs_codine_exp{exp}.csv', index=False)
        level = 'ratio' if exp == 4 else 'N'
        for ((method, n_obs), g) in pr.groupby(['Method', level], sort=False):
            d = g.delta_codine_minus_method.dropna()
if __name__ == '__main__':
    main()
