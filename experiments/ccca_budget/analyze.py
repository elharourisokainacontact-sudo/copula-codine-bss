
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from study_common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['SNR(dB)','MSE','|r|','Amari','objective','update_norm','training_time_s','updates']


def main():
    dirs=[HERE/'runs'/f'N{n}_float32_seed{s}' for n in (4000,7000) for s in range(5)]
    budgets=pd.concat([pd.read_csv(d/'budgets.csv') for d in dirs],ignore_index=True)
    trace=pd.concat([pd.read_csv(d/'trajectory.csv') for d in dirs],ignore_index=True)
    assert len(budgets)==80 and not budgets[METRICS].isna().any().any()
    save_csv(HERE/'results_by_seed.csv',budgets.to_dict('records'))
    save_csv(HERE/'trajectories.csv',trace.to_dict('records'))
    summaries=[]
    for (n,policy,b),g in budgets.groupby(['N','policy','budget']):
        assert sorted(g.seed)==list(range(5))
        row=dict(N=n,policy=policy,budget=b,n_seeds=5)
        for k in METRICS: row[k+'_mean']=g[k].mean();row[k+'_sd']=g[k].std(ddof=1)
        summaries.append(row)
    summary=pd.DataFrame(summaries);save_csv(HERE/'summary_mean_sd.csv',summaries)
    paired=[]
    for (n,policy),g in budgets.groupby(['N','policy']):
        base=g[g.budget==500].set_index('seed')
        for b in (750,1000):
            new=g[g.budget==b].set_index('seed')
            for seed in range(5):
                paired.append(dict(N=n,policy=policy,budget=b,seed=seed,
                    delta_snr_db=new.loc[seed,'SNR(dB)']-base.loc[seed,'SNR(dB)'],
                    delta_objective=new.loc[seed,'objective']-base.loc[seed,'objective'],
                    extra_training_s=new.loc[seed,'training_time_s']-base.loc[seed,'training_time_s'],
                    training_time_ratio=new.loc[seed,'training_time_s']/base.loc[seed,'training_time_s']))
    pair=pd.DataFrame(paired);save_csv(HERE/'paired_differences.csv',paired)
    ps=[]
    for (n,policy,b),g in pair.groupby(['N','policy','budget']):
        r=dict(N=n,policy=policy,budget=b,improved=int((g.delta_snr_db>0).sum()),degraded=int((g.delta_snr_db<0).sum()),unchanged=int((g.delta_snr_db==0).sum()),objective_decreased=int((g.delta_objective<0).sum()))
        for k in ('delta_snr_db','delta_objective','extra_training_s','training_time_ratio'):
            r[k+'_mean']=g[k].mean();r[k+'_sd']=g[k].std(ddof=1)
        ps.append(r)
    paired_summary=pd.DataFrame(ps);save_csv(HERE/'paired_summary.csv',ps)
    stops=[]
    dynamics=[]
    for d in dirs:
        meta=json.loads((d/'metadata.json').read_text());n=int(d.name.split('_')[0][1:]);seed=int(d.name.split('seed')[1])
        stops.append(dict(N=n,seed=seed,first_tolerance_update=meta['first_tolerance_update'],completed_updates=meta['attempted_updates'],stop_reason=meta['stop_reason']))
        h=json.loads((d/'history.json').read_text())

        objective=np.array([r['objective_before'] for r in h[500:]]+[float(trace[(trace.N==n)&(trace.seed==seed)&(trace.updates==1000)].objective.iloc[0])])
        differences=np.diff(objective)
        dynamics.append(dict(N=n,seed=seed,objective_500=objective[0],objective_1000=objective[-1],
            delta_objective_500_to_1000=objective[-1]-objective[0],min_objective_after_500=objective.min(),
            max_objective_after_500=objective.max(),increasing_steps=int((differences>0).sum()),
            decreasing_steps=int((differences<0).sum()),equal_steps=int((differences==0).sum()),
            max_abs_step_change=float(abs(differences).max())))
    save_csv(HERE/'stopping_summary.csv',stops)
    save_csv(HERE/'objective_dynamics.csv',dynamics)
    figures=HERE/'figures';figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors={4000:'#1764ab',7000:'#a84a14'}
    for metric,name,ylabel in [('SNR(dB)','snr_vs_updates','SNR (dB)'),('objective','objective_vs_updates','CCCA objective (lower is better)')]:
        if metric=='objective':
            fig,grid_axes=plt.subplots(2,2,figsize=(10,6.7),layout='constrained');axs=grid_axes[0]
        else:
            fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
        for panel,(ax,n) in enumerate(zip(axs,(4000,7000))):
            g=trace[(trace.N==n)&(trace.updates%10==0)]
            for seed,r in g.groupby('seed'):
                ax.plot(r.updates,r[metric],lw=.65,alpha=.3,color=colors[n])
            stop_points=trace[(trace.N==n)&(trace.updates==trace.first_tolerance_update)]
            if len(stop_points):
                ax.scatter(stop_points.updates,stop_points[metric],marker='v',facecolors='none',edgecolors=colors[n],s=28,zorder=4,label='First stopping-threshold crossing')
            stats=g.groupby('updates')[metric].agg(['mean','std'])
            x=stats.index.to_numpy();m=stats['mean'].to_numpy();sd=stats['std'].to_numpy()
            ax.fill_between(x,m-sd,m+sd,color=colors[n],alpha=.15,label='Sample SD')
            ax.plot(x,m,color=colors[n],lw=2,label='Mean (five seeds)')
            ax.axvline(500,color='black',ls='--',lw=1,label='Original update cap')
            ax.set(title=f'N = {n:,}',xlabel='Separator updates',ylabel=ylabel);ax.grid(alpha=.18);ax.legend(fontsize=8)
            if metric=='objective':
                zoom=grid_axes[1,panel];delta=[]
                for seed,r in g.groupby('seed'):
                    r=r[r.updates>=500];v=r.objective.to_numpy()-r[r.updates==500].objective.iloc[0]
                    zoom.plot(r.updates,v,lw=.65,alpha=.3,color=colors[n]);delta.append(v)
                delta=np.array(delta);m=delta.mean(0);sd=delta.std(0,ddof=1);xx=r.updates.to_numpy()
                zoom.plot(xx,m,color=colors[n],lw=2);zoom.fill_between(xx,m-sd,m+sd,color=colors[n],alpha=.15)
                zoom.axhline(0,color='black',ls=':',lw=1);zoom.axvline(500,color='black',ls='--',lw=1)
                zoom.set(title=f'N = {n:,}: change after update 500',xlabel='Separator updates',ylabel=r'$J(B_k)-J(B_{500})$')
                zoom.ticklabel_format(axis='y',style='sci',scilimits=(0,0));zoom.grid(alpha=.18)
        fig.savefig(figures/(name+'.png'),dpi=200);fig.savefig(figures/(name+'.pdf'));plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for ax,n in zip(axs,(4000,7000)):
        g=trace[trace.N==n];end=min(r.training_time_s.max() for _,r in g.groupby('seed'))
        grid=np.linspace(0,end,501);scores=[]
        for seed,r in g.groupby('seed'):
            r=r.sort_values('training_time_s')
            ax.plot(r.training_time_s,r['SNR(dB)'],lw=.65,alpha=.3,color=colors[n])
            idx=np.searchsorted(r.training_time_s.to_numpy(),grid,side='right')-1
            scores.append(r['SNR(dB)'].to_numpy()[idx])
            at=r[r.updates==500].iloc[0];ax.scatter(at.training_time_s,at['SNR(dB)'],marker='o',facecolors='none',edgecolors='black',s=24,zorder=4)
        scores=np.array(scores);m=scores.mean(0);sd=scores.std(0,ddof=1)
        ax.plot(grid,m,color=colors[n],lw=2,label='Mean (five seeds)');ax.fill_between(grid,m-sd,m+sd,color=colors[n],alpha=.15,label='Sample SD')
        t500=g[g.updates==500].training_time_s.median();ax.axvline(t500,color='black',ls='--',lw=1,label='Median time at update 500')
        ax.scatter([],[],marker='o',facecolors='none',edgecolors='black',label='Update 500, each seed')
        ax.set(title=f'N = {n:,}',xlabel='Cumulative training time (s)',ylabel='SNR (dB)');ax.grid(alpha=.18);ax.legend(fontsize=8)
    fig.savefig(figures/'snr_vs_time.png',dpi=200);fig.savefig(figures/'snr_vs_time.pdf');plt.close(fig)
    protected=json.loads((HERE/'protected_hashes.json').read_text())
    differences=[p for p,h in protected.items() if sha(p)!=h]
    save_json(HERE/'integrity_check.json',dict(protected_files_checked=len(protected),modified_files=differences))
    assert not differences,differences
    save_json(HERE/'study_script_hashes.json',{p.name:sha(p) for p in HERE.glob('*.py')})
    print(summary[summary.policy=='extended'][['N','budget','SNR(dB)_mean','SNR(dB)_sd','training_time_s_mean']].to_string(index=False))
    print(paired_summary.to_string(index=False))


if __name__=='__main__':main()
