import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from study_common import *
import argparse, time, subprocess, platform, traceback
import a1_common as C
import ccca_experimental as solver

def worker(n,seed,dtype,check=False):
    torch=configure(); torch.manual_seed(seed); np.random.seed(seed)
    data=load_input(n,seed)
    out=HERE/'runs'/f'N{n}_{dtype}_seed{seed}'
    out.mkdir(parents=True,exist_ok=False)
    warm=torch.randn(256,256,device='cuda'); (warm@warm).sum().item()
    del warm;torch.cuda.synchronize();torch.cuda.empty_cache()
    states=[];times=[]
    def observer(k,b,h,elapsed,first):
        states.append(b.detach().cpu().numpy().copy());times.append(elapsed)
    start=time.perf_counter()
    result=solver.run_ccca_variant(data['X'],'fgm',target_mode='known_parameter',theta=.9,
        max_updates=500 if check else 1000,device='cuda',torch_dtype=dtype,
        observer=observer,continue_after_tolerance=not check)
    wall=time.perf_counter()-start
    save_json(out/'history.json',result['history'])
    save_json(out/'metadata.json',dict(**result['meta'],training_time_s=result['elapsed'],instrumented_wall_s=wall))
    np.savez_compressed(out/'separators.npz',W=np.array(states),time_s=np.array(times),final_W=result['W'])
    if result['meta']['stop_reason'] not in ('update_cap','separator_tolerance'):
        raise RuntimeError(result['meta'])
    if check:
        with np.load(archive(n,seed)) as z:
            differences={k:dict(bit_identical=bool(np.array_equal(result[k],z[k])),max_abs_difference=float(np.max(np.abs(result[k]-z[k])))) for k in ('W','Y')}
            old=C.evaluate('CCCA',z['Y'],z['W'],data['S'],data['A_eff'])
        current=C.evaluate('CCCA',result['Y'],result['W'],data['S'],data['A_eff'])
        differences['metrics']={k:abs(current[k]-old[k]) for k in ('SNR(dB)','MSE','|r|','Amari')}
        save_json(out/'archive_regression.json',differences)
        assert all(differences[k]['bit_identical'] for k in ('W','Y')),differences
        old_meta=json.loads(archive(n,seed).with_suffix('.json').read_text())
        stopping=dict(archived_updates=old_meta['meta.attempted_updates'],new_updates=result['meta']['attempted_updates'],
            archived_stop_reason=old_meta['meta.stop_reason'],new_stop_reason=result['meta']['stop_reason'])
        assert stopping['archived_updates']==stopping['new_updates'] and stopping['archived_stop_reason']==stopping['new_stop_reason']
        save_json(out/'stopping_regression.json',stopping)
        print('Float64 archive regression passed:',differences,flush=True)
        return
    first=result['meta']['first_tolerance_update']

    xt=torch.tensor(data['X'],dtype=getattr(torch,dtype),device='cuda')
    bt=torch.tensor(states[-1],device='cuda')
    final_value,_=solver.loss_gradient(xt,bt,'fgm',.9,2048,'cdf','adaptive')
    final_value=float(final_value)
    hist=result['history']
    indices=sorted(set([0]+list(range(10,1001,10))+([first] if first else [])))
    records={}
    for k in indices:
        w=states[k-1] if k else np.eye(2,dtype=dtype)
        met=C.evaluate('CCCA '+dtype,data['X']@w.T,w,data['S'],data['A_eff'])
        records[k]=dict(N=n,seed=seed,dtype=dtype,updates=k,training_time_s=times[k-1] if k else 0.,
            objective=hist[k]['objective_before'] if k<1000 else final_value,
            update_norm=hist[k-1]['update_norm'] if k else None,
            criterion_satisfied=bool(k and hist[k-1]['update_norm']<1e-6),
            first_tolerance_update=first,continued_past_first_tolerance=bool(first and k>first),**met)
    save_csv(out/'trajectory.csv',records.values())
    budget_rows=[]
    for budget in (250,500,750,1000):
        for policy in ('extended','original_stopping_rule'):
            k=min(budget,first) if policy=='original_stopping_rule' and first else budget
            budget_rows.append(dict(budget=budget,policy=policy,**records[k]))
    save_csv(out/'budgets.csv',budget_rows)
    if n==7000:
        archive_path=REPO_ROOT/'experiments/precision_flops/results/precision_validated'/f'N{n}'/'float32'/f'seed{seed}'
        old=json.loads((archive_path/'run.json').read_text())
        k=min(500,first) if first else 500
        with np.load(archive_path/'outputs.npz') as z:
            regression=dict(archive=str(archive_path),new_updates=k,archived_updates=old['updates'],
                bit_identical_W=bool(np.array_equal(states[k-1],z['W'])),max_abs_W=float(np.max(np.abs(states[k-1]-z['W']))),
                SNR_abs_difference=abs(records[k]['SNR(dB)']-old['SNR(dB)']))
        save_json(out/'float32_archive_regression.json',regression)
        assert regression['bit_identical_W'] and k==old['updates'],regression
    print(json.dumps(dict(N=n,seed=seed,status='complete',first_tolerance=first,time_s=result['elapsed'],
        snr={k:records[k]['SNR(dB)'] for k in (250,500,750,1000)})),flush=True)

def campaign():
    torch=configure()
    import psutil
    inventory=[]
    for proc in psutil.process_iter(['pid','name','cmdline'],ad_value='unavailable'):
        if proc.info['name']=='python.exe': inventory.append(proc.info)
    save_json(HERE/'environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        gpu_bytes=torch.cuda.get_device_properties(0).total_memory,threads=6,tf32=False,
        process_inventory=inventory))
    jobs=[(4000,0,'float64',True)]+[(n,s,'float32',False) for n in (4000,7000) for s in range(5)]
    (HERE/'logs').mkdir(exist_ok=True)
    for n,s,dtype,check in jobs:
        cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--n',str(n),'--seed',str(s),'--dtype',dtype]
        if check:cmd.append('--check')
        print(f'Start N={n}, seed={s}, {dtype}, check={check}',flush=True)
        with (HERE/'logs'/f'N{n}_{dtype}_seed{s}.log').open('x',encoding='utf-8') as f:
            r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'Worker failed: N{n} {dtype} seed{s}; see log')
        print((HERE/'logs'/f'N{n}_{dtype}_seed{s}.log').read_text(),flush=True)
    print('All runs complete.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int);p.add_argument('--seed',type=int);p.add_argument('--dtype',default='float32');p.add_argument('--check',action='store_true');a=p.parse_args()
    if a.n:worker(a.n,a.seed,a.dtype,a.check)
    else:campaign()
