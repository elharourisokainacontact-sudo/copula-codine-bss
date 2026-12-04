from __future__ import annotations
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
A5_DIR = Path(__file__).resolve().parent
OUT = A5_DIR / 'outputs'
FAMILY = {'gaussian': 'Gaussian', 'amh': 'AMH', 'gumbel': 'Gumbel'}
LOW = 25.0

def load():
    rows = []
    for p in OUT.glob('exp*/*.json'):
        r = json.loads(p.read_text(encoding='utf-8'))
        c = r.pop('case')
        r.pop('W', None)
        rows.append({**c, **r})
    return pd.DataFrame(rows)

def group_label(row):
    e = row['experiment']
    if e == 2:
        return 'Exp. 2 (N=4000)'
    if e == 3:
        return f"Exp. 3, N={row['N']}"
    if e == 4:
        return f"Exp. 4, θ/θmax={row['ratio']:.2f}"
    return f"Exp. 5, {FAMILY.get(row['family'], row['family'])}"

def main():
    df = load()
    if df.empty:
        print('No A5 results yet.')
        return
    df = df[df.status == 'ok']
    key = ['experiment', 'family', 'profile', 'seed', 'N'] + (['ratio'] if 'ratio' in df else [])
    df['ratio'] = df.get('ratio', np.nan)
    kmax = int(df.restart.max()) + 1
    ks = sorted({k for k in (3, kmax) if 2 <= k <= kmax})
    recs = []
    for (_, g) in df.groupby(key, dropna=False):
        g = g.sort_values('restart')
        r0 = g[g.restart == 0]
        if r0.empty:
            continue
        rec = {k: g.iloc[0][k] for k in key}
        rec.update(single=float(r0.snr.iloc[0]), published=float(r0.published_snr.iloc[0]), time_single=float(r0.time_total.iloc[0]), group=group_label(g.iloc[0]))
        for k in ks:
            sub = g[g.restart < k]
            if len(sub) < k:
                rec[f'multi{k}'] = rec[f'oracle{k}'] = np.nan
                continue
            best = sub.loc[sub.crit.idxmin()]
            rec[f'multi{k}'] = float(best.snr)
            rec[f'chosen{k}'] = int(best.restart)
            rec[f'oracle{k}'] = float(sub.snr.max())
            rec[f'time{k}'] = float(sub.time_total.sum())
            rec[f'spearman{k}'] = float(pd.Series(-sub.crit.values).corr(pd.Series(sub.snr.values), method='spearman'))
        recs.append(rec)
    pc = pd.DataFrame(recs)
    pc.to_csv(OUT / 'per_case.csv', index=False)
    rep = np.abs(pc.single - pc.published)
    tex = []
    for k in ks:
        order = list(dict.fromkeys(pc.sort_values(['experiment', 'N', 'family']).group))
        for grp in order:
            g = pc[pc.group == grp]
            g = g.dropna(subset=[f'multi{k}'])
            if g.empty:
                continue
            gain = g[f'multi{k}'] - g.single
            if k == max(ks):
                tex.append(f"\\revisiontext{{{grp}}} & \\({g.single.mean():.2f}\\pm{g.single.std():.2f}\\) & \\({g[f'multi{k}'].mean():.2f}\\pm{g[f'multi{k}'].std():.2f}\\) & \\({g[f'oracle{k}'].mean():.2f}\\) & {(g.single < LOW).sum()} \\(\\to\\) {(g[f'multi{k}'] < LOW).sum()} \\\\")
    (OUT / 'rows_a5.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
if __name__ == '__main__':
    sys.exit(main())
