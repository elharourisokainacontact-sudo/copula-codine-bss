
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from pathlib import Path
import json
import hashlib
import os
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLBACKEND'] = 'Agg'
for cache_name in ('MPLCONFIGDIR', 'NUMBA_CACHE_DIR', 'TORCH_HOME',
                   'TORCHINDUCTOR_CACHE_DIR', 'CUDA_CACHE_PATH', 'TEMP', 'TMP'):
    cache_path = HERE/'cache'/cache_name
    cache_path.mkdir(parents=True,exist_ok=True)
    os.environ[cache_name] = str(cache_path)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DIMS = [2, 3, 5, 8, 10]
TIMES = [100, 500, 900, 1000]
GRID = list(range(100, 1001, 100))
METRICS = ([f'relchg_eval_{t}' for t in TIMES]
           + [f'gradnorm_mean_{t}' for t in TIMES]
           + ['relchg_raw_per_update_last100', 'SNR_replay'])


def read_json(name):
    return json.loads((HERE/name).read_text(encoding='utf-8'))




def main():
    fidelity = read_json('fidelity_result.json')
    campaign = read_json('campaign_result.json')
    if not fidelity['passed']:
        raise RuntimeError('Analysis prohibited: the fidelity gate failed')
    resolved_letter_edit = False
    if not campaign['passed']:
        resolution = read_json('integrity_resolution.json')
        allowed = {str(HERE.parent/'response_R2/Response_R2_concise.tex'),
                   str(HERE.parent/'response_R2/Response_R2_concise.pdf')}
        if not (resolution.get('analysis_authorized') is True
                and resolution.get('campaign_result_sha256') == hashlib.sha256((HERE/'campaign_result.json').read_bytes()).hexdigest()
                and set(resolution.get('accepted_differences',[])) == allowed
                and set(campaign.get('protected_file_differences',[])) == allowed
                and campaign.get('returncode') == 0
                and len(campaign.get('checks',[])) == 25
                and not campaign.get('exceptions')
                and not campaign.get('error')
                and not campaign.get('end_power_error')):
            raise RuntimeError('Analysis prohibited: unresolved campaign failure')
        resolved_letter_edit = True
    summary = pd.read_csv(HERE/'stationarity_summary.csv', float_precision='round_trip')
    expected = {(d,s) for d in DIMS for s in range(5)}
    actual = set(zip(summary.D.astype(int), summary.seed.astype(int)))
    if len(summary) != 25 or actual != expected:
        raise RuntimeError(f'Unexpected summary cases: {actual}')
    if not (np.isfinite(summary.SNR_abs_diff).all() and (summary.SNR_abs_diff < 1e-6).all()):
        raise RuntimeError('At least one replay does not meet SNR_abs_diff < 1e-6 dB')
    summary = summary.sort_values(['D','seed']).reset_index(drop=True)
    arrays = {}
    window_curves = {}
    verification = []
    for row in summary.itertuples(index=False):
        d, seed = int(row.D), int(row.seed)
        with np.load(HERE/'outputs'/f'D{d}_seed{seed}.npz', allow_pickle=False) as z:
            raw, evaluated, grad = z['B_raw'].copy(), z['B_eval'].copy(), z['grad_norm'].copy()
        if raw.shape != (1000,d,d) or evaluated.shape != raw.shape or grad.shape != (1000,):
            raise RuntimeError(f'Invalid recorded array shapes: D={d}, seed={seed}')
        if not all(np.isfinite(a).all() for a in (raw,evaluated,grad)):
            raise RuntimeError(f'Non-finite recorded arrays: D={d}, seed={seed}')
        norms = np.linalg.norm(evaluated, axis=(1,2))
        raw_norms = np.linalg.norm(raw, axis=(1,2))
        if (norms <= 0).any() or (raw_norms <= 0).any():
            raise RuntimeError(f'Zero separator norm: D={d}, seed={seed}')

        earlier = np.concatenate([np.eye(d)[None,:,:], evaluated[:900]], axis=0)
        curve = np.linalg.norm(evaluated[99:] - earlier, axis=(1,2)) / norms[99:]
        errors = []
        for t in GRID:
            a = float(curve[t-100])
            b = float(getattr(row, f'relchg_eval_{t}'))
            errors.append(abs(a-b))
            if not np.isclose(a,b,rtol=2e-12,atol=1e-14):
                raise RuntimeError(f'CSV/NPZ relative-change mismatch at D={d}, seed={seed}, t={t}')
            a = float(grad[t-100:t].mean())
            b = float(getattr(row, f'gradnorm_mean_{t}'))
            errors.append(abs(a-b))
            if not np.isclose(a,b,rtol=2e-12,atol=1e-14):
                raise RuntimeError(f'CSV/NPZ gradient mismatch at D={d}, seed={seed}, t={t}')
        raw_last = np.linalg.norm(raw[900:]-raw[899:999],axis=(1,2))/raw_norms[900:]
        if not np.isclose(raw_last.mean(),row.relchg_raw_per_update_last100,rtol=2e-12,atol=1e-14):
            raise RuntimeError(f'CSV/NPZ raw-change mismatch at D={d}, seed={seed}')
        arrays[(d,seed)] = (raw,evaluated,grad)
        window_curves[(d,seed)] = curve
        verification.append(dict(D=d,seed=seed,max_absolute_CSV_NPZ_error=max(errors)))

    records = []

    def add_stats(kind, frame, d=None, group='all'):
        for metric in METRICS:
            values = frame[metric].to_numpy(dtype=float)
            t = int(metric.rsplit('_',1)[-1]) if metric.startswith(('relchg_eval_', 'gradnorm_mean_')) else (1000 if metric.endswith('last100') else None)
            records.append(dict(analysis=kind,D=d,group=group,metric=metric,update=t,window=100 if t else None,
                                n=len(values),median=float(np.median(values)),min=float(values.min()),max=float(values.max())))

    for d in DIMS:
        add_stats('per_dimension',summary[summary.D==d],d)
    add_stats('overall',summary)
    for group, seeds in [('weak_seeds_1_4',[1,4]),('other_seeds_0_2_3',[0,2,3])]:
        add_stats('D8_group',summary[(summary.D==8)&summary.seed.isin(seeds)],8,group)

    for row in summary.itertuples(index=False):
        d, seed = int(row.D), int(row.seed)
        for metric in METRICS+['SNR_published','SNR_abs_diff','selected_update']:
            records.append(dict(analysis='per_run',D=d,seed=seed,metric=metric,n=1,value=float(getattr(row,metric))))
        values = np.array([getattr(row,f'relchg_eval_{t}') for t in GRID])
        for threshold in (1e-2,1e-3):
            starts = [t for i,t in enumerate(GRID) if (values[i:] < threshold).all()]
            records.append(dict(analysis='threshold',D=d,seed=seed,metric='relchg_eval',threshold=threshold,
                                first_update=starts[0] if starts else None,
                                n=1,update=1000,window=100))

    for d in [None,*DIMS]:
        for threshold in (1e-2,1e-3):
            subset = [r for r in records if r['analysis']=='threshold' and r['threshold']==threshold and (d is None or r['D']==d)]
            records.append(dict(analysis='threshold_count',D=d,group='all',metric='relchg_eval',threshold=threshold,
                                value=sum(r['first_update'] is not None for r in subset),n=len(subset),update=1000,window=100))
    rho = float(spearmanr(summary.relchg_eval_1000,summary.SNR_replay).statistic)
    if not np.isfinite(rho):
        raise RuntimeError('Spearman correlation is not finite')
    records.append(dict(analysis='spearman',metric='relchg_eval_1000_vs_retained_SNR',value=rho,n=25,update=1000,window=100))
    records.append(dict(analysis='fidelity',metric='max_SNR_abs_diff',value=float(summary.SNR_abs_diff.max()),n=25,threshold=1e-6))
    analysis = pd.DataFrame(records)
    csv_path = HERE/'stationarity_analysis.csv'
    analysis.to_csv(csv_path,index=False,float_format='%.17g')

    analysis = pd.read_csv(csv_path,float_precision='round_trip')

    colors = ['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig, axes = plt.subplots(2,3,figsize=(11.7,6.5),sharex=True,sharey=True,layout='constrained')
    for ax,d in zip(axes.flat,DIMS):
        for seed in range(5):
            curve=window_curves[(d,seed)]
            if (curve <= 0).any():
                raise RuntimeError(f'Nonpositive relative change cannot be drawn on a log axis: D={d}, seed={seed}')
            ax.plot(np.arange(100,1001),curve,color=colors[seed],lw=1.25,
                    linestyle='--' if d==8 and seed in (1,4) else '-',label=f'Seed {seed}')
        for threshold,style in [(1e-2,':'),(1e-3,'-.')]:
            ax.axhline(threshold,color='#888888',lw=.75,ls=style,zorder=0)
        ax.set_yscale('log')
        ax.set_xlim(100,1000)
        ax.set_xticks([100,300,500,700,1000])
        if d == 5:
            ax.tick_params(axis='x', labelbottom=True)
            ax.set_xlabel('Separator update')
        ax.set_title(f'D = {d}',fontweight='bold')
        ax.grid(True,which='major',alpha=.2)
    axes.flat[-1].axis('off')
    handles=[Line2D([0],[0],color=colors[s],lw=1.6,label=f'Seed {s}') for s in range(5)]
    handles += [Line2D([0],[0],color='#555555',ls='--',label='D = 8: seeds 1 and 4'),
                Line2D([0],[0],color='#888888',ls=':',label=r'$10^{-2}$'),
                Line2D([0],[0],color='#888888',ls='-.',label=r'$10^{-3}$')]
    axes.flat[-1].legend(handles=handles,loc='center left',frameon=False)
    fig.supxlabel('Separator update')
    fig.supylabel(r'Relative change: $\|B_{\rm eval}(t)-B_{\rm eval}(t-100)\|_F/\|B_{\rm eval}(t)\|_F$')
    fig.suptitle('Exp. 6: evaluation separator change over a rolling 100-update window',fontsize=12)
    fig.savefig(HERE/'fig_stationarity.pdf',metadata={'Title':'Exp. 6 separator variation','Author':'ASOC-D-26-12196 diagnostic'})
    fig.savefig(HERE/'fig_stationarity.png',dpi=180)
    plt.close(fig)
    (HERE/'analysis_validation.json').write_text(json.dumps(dict(passed=True,cases=verification,
        definition='Frobenius norm, current-separator denominator, B_eval(0)=identity',
        fine_curve_updates=[100,1000],fine_curve_points_per_run=901),indent=2),encoding='utf-8')



if __name__ == '__main__':
    main()
