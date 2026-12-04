import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import argparse, time, gc, inspect, traceback
import a1_common as C
import a2_methods

def main():
    p=argparse.ArgumentParser(); p.add_argument('--n',type=int,required=True); p.add_argument('--seed',type=int,required=True); a=p.parse_args()
    out=HERE/'results'/'equal_time'/f'N{a.n}'/f'seed{a.seed}'; out.mkdir(parents=True,exist_ok=False)
    torch=configure_torch(); sc=load_input(a.n,a.seed)
    src=inspect.getsource(a2_methods.run_ccca_traced)

    changes={
      'tolerance=1e-6):':'tolerance=1e-6, torch_dtype="float64"):',
      'torch.tensor(np.asarray(x_np, dtype=np.float64), device=device)':'torch.tensor(np.asarray(x_np, dtype=np.float64), dtype=getattr(torch, torch_dtype), device=device)',
      'torch.eye(2, dtype=torch.float64, device=device)':'torch.eye(2, dtype=getattr(torch, torch_dtype), device=device)',
      'return trace, np.asarray(x_np, dtype=np.float64)':'return trace, np.asarray(x_np, dtype=np.float64), dict(last_update_norm=change, attempted=k, stop_reason="nonfinite_failure" if trace[-1]["iteration"] != k else ("separator_tolerance" if change < tolerance else "update_cap"))',
    }
    for old,new in changes.items(): assert src.count(old)==1; src=src.replace(old,new)
    with (out/'traced_solver.py').open('x',encoding='utf-8') as f: f.write(src)
    env=dict(a2_methods.__dict__); exec(compile(src,str(out/'traced_solver.py'),'exec'),env)
    row=dict(N=a.n,seed=a.seed,method='CCCA float32',pid=os.getpid(),status='started')
    torch.manual_seed(a.seed); warm=torch.randn(256,256,device='cuda'); (warm@warm).sum().item(); torch.cuda.synchronize()
    del warm; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        trace,x,meta=env['run_ccca_traced'](sc['X'],.9,torch_dtype='float32')
        row.update(meta); row['updates']=trace[-1]['iteration']; row['time_train_s']=trace[-1]['time_train']
        weights=np.stack([point['W'] for point in trace]); save_npz(out/'separators.npz',W=weights)
        scored=[]
        for point in trace:
            w=point['W']; met=C.evaluate('CCCA float32',x@w.T,w,sc['S'],sc['A_eff'])
            scored.append(dict(iteration=point['iteration'],time_train=point['time_train'],snr=met['SNR(dB)'],mse=met['MSE'],abs_corr=met['|r|'],amari=met['Amari']))
        save_json(out/'trace.json',scored); save_csv(out/'trace.csv',scored)
        row['status']='ok' if meta['stop_reason'] in ('separator_tolerance','update_cap') else 'solver_failure'
        row['final_snr']=scored[-1]['snr']
        compare=HERE/'results'/'precision'/f'N{a.n}'/'float32'/f'seed{a.seed}'/'outputs.npz'
        if compare.exists():
            with np.load(compare) as z: row['same_separator_as_total_call']=bool(np.array_equal(weights[-1],z['W']))
            if not row['same_separator_as_total_call']: row['status']='trajectory_contradiction'
    except Exception as e: row.update(status='failed',error=repr(e),traceback=traceback.format_exc())
    save_json(out/'run.json',row); save_csv(out/'run.csv',[row]); print(json.dumps(row),flush=True)

if __name__=='__main__':main()
