
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import argparse,time,gc,traceback
import a1_common as C
import ccca_precision as CP
from audit_metrics.profile_table7_resources import Monitor

def main():
    p=argparse.ArgumentParser(); p.add_argument('--n',type=int,required=True); p.add_argument('--seed',type=int,required=True)
    p.add_argument('--dtype',choices=['float64','float32'],required=True); a=p.parse_args()
    out=HERE/'results'/'precision_isolated'/f'N{a.n}'/a.dtype/f'seed{a.seed}'; out.mkdir(parents=True,exist_ok=False)
    torch=configure_torch(); sc=load_input(a.n,a.seed)
    row=dict(N=a.n,seed=a.seed,dtype=a.dtype,pid=os.getpid(),status='started',nonfinite=False,oom=False)
    import psutil
    active=[]
    for process in psutil.process_iter(['pid','name','cmdline']):
        info=process.info; cmd=info['cmdline'] or []
        if info['name']=='python.exe' and any(str(c).startswith(('run_precision','run_profile','run_equal_time')) and str(c).endswith('.py') for c in cmd):
            active.append(info)
    save_json(out/'worker_isolation.json',dict(pid=os.getpid(),active_workers=active))
    assert len(active)==1 and active[0]['pid']==os.getpid(),active
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    warm=torch.randn(256,256,device='cuda'); (warm@warm).sum().item(); torch.cuda.synchronize()

    del warm; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    row.update(allocated_before=torch.cuda.memory_allocated(),reserved_before=torch.cuda.memory_reserved())
    monitor=None; memory_captured=False
    def capture_memory():
        nonlocal memory_captured
        row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        row['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved()
        if monitor is not None:
            peaks=monitor.stop()
            row.update(peak_rss_bytes=peaks['rss'],peak_windows_dedicated_bytes=peaks['Dedicated Usage'],
                peak_windows_shared_bytes=peaks['Shared Usage'],monitor_errors=monitor.errors)
        memory_captured=True
    try:
        try: monitor=Monitor(); monitor.start()
        except Exception as e: row['monitor_error']=repr(e); monitor=None
        kw={} if a.dtype=='float64' else dict(torch_dtype='float32')
        torch.cuda.synchronize(); start=time.perf_counter()
        result=CP.run_ccca_variant(sc['X'],'fgm',target_mode='known_parameter',theta=.9,device='cuda',**kw)
        torch.cuda.synchronize(); end=time.perf_counter()
        row.update(time_total_s=end-start,measurement_start_perf_counter=start,measurement_end_perf_counter=end)
        capture_memory()  
        row.update(updates=result['meta']['attempted_updates'],stop_reason=result['meta']['stop_reason'],
                   time_core_s=result['elapsed'],separator_dtype=str(result['W'].dtype))
        row['nonfinite']=not(np.isfinite(result['Y']).all() and np.isfinite(result['W']).all())
        row['status']='ok' if not row['nonfinite'] and row['stop_reason'] in ('update_cap','separator_tolerance') else 'solver_failure'
        save_npz(out/'outputs.npz',Y=result['Y'],W=result['W'])
        save_json(out/'history.json',result['history']); save_json(out/'solver_metadata.json',result['meta'])
        row.update(C.evaluate('CCCA '+a.dtype,result['Y'],result['W'],sc['S'],sc['A_eff']))
        if a.dtype=='float64':
            with np.load(archive(a.n,a.seed)) as old: checks={k:differences(result[k],old[k]) for k in ('W','Y')}
            save_json(out/'regression.json',checks)
            row.update(default_regression_bit_identical=all(v['identical'] for v in checks.values()),
                       regression_max_abs_W=checks['W']['max_abs_difference'],regression_max_abs_Y=checks['Y']['max_abs_difference'])
            if not row['default_regression_bit_identical']: row['status']='archive_contradiction'
    except Exception as e:
        row.update(status='failed',error=repr(e),traceback=traceback.format_exc(),oom='out of memory' in str(e).lower())
    finally:
        if not memory_captured: capture_memory()
        if monitor is not None: save_json(out/'memory_samples.json',monitor.samples)
        save_json(out/'run.json',row); save_csv(out/'run.csv',[row])
        print(json.dumps({k:row.get(k) for k in ('N','seed','dtype','status','time_total_s','updates','SNR(dB)','error')},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
