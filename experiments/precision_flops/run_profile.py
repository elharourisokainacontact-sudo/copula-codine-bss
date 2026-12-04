import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import argparse,time,traceback,contextlib
import a1_common as C
import ccca_precision as CP
import methodes.keziou_method as K
import instrumentation_v2 as I
from analytical_counter import ArithmeticCounter

def main():
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=['keziou','ccca'],required=True)
    p.add_argument('--dtype',choices=['float64','float32'],required=True)
    p.add_argument('--mode',choices=['baseline','with_flops','without_flops','analytical'],required=True); a=p.parse_args()
    folder=HERE/'results'/'flops'/(a.method+'_'+a.dtype)/a.mode; folder.mkdir(parents=True,exist_ok=False)
    torch=configure_torch(); sc=load_input(4000,0)
    row=dict(method=a.method,dtype=a.dtype,mode=a.mode,pid=os.getpid(),N=4000,D=2,seed=0,theta=.9,status='started',
             input_hashes={k:array_info(sc[k]) for k in ('X','S','A_eff')})

    warm=torch.randn(256,256,device='cuda'); (warm@warm).sum().item(); torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(); row['driver_free_bytes_before'],row['driver_total_bytes_before']=torch.cuda.mem_get_info()
    collector=None; counter=None
    try:
        if a.mode in ('with_flops','without_flops'):
            collector=I.Collector(folder,a.mode=='with_flops')
            I.install(a.method,folder/'annotated_sources',collector.before_step,profile=True)
            collector.start()
        elif a.mode=='analytical':
            counter=ArithmeticCounter(); I.install(a.method,folder/'annotated_sources',counter.before_step)
        torch.cuda.synchronize(); start=time.perf_counter()
        with counter if counter is not None else contextlib.nullcontext():
            kw={} if a.dtype=='float64' else dict(torch_dtype='float32')
            if a.method=='ccca':
                result=CP.run_ccca_variant(sc['X'],'fgm',target_mode='known_parameter',theta=.9,device='cuda',**kw)
            else:
                result=K.run_keziou(sc['X'],theta_pair=.9,num_epochs=30,learning_rate=1.,schedule_power=.8,device='cuda',require_gpu=True,**kw)
        torch.cuda.synchronize(); row['time_total_s']=time.perf_counter()-start
        row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated(); row['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved()
        if collector:
            start=time.perf_counter(); collector.finish(); row['post_call_profiler_finish_s']=time.perf_counter()-start
            row['profile']=collector.result()
        if counter: row['analytical']=counter.result(folder)
        y,w=result['Y'],result['W']
        row.update(status='ok' if np.isfinite(y).all() and np.isfinite(w).all() else 'nonfinite_failure',
            updates=result['meta']['attempted_updates'] if a.method=='ccca' else 30,
            stop_reason=result['meta']['stop_reason'] if a.method=='ccca' else 'fixed_30_updates',
            output_hashes={k:array_info(result[k]) for k in ('Y','W')},solver_metadata=result['meta'],time_core_s=result['elapsed'])
        save_npz(folder/'outputs.npz',Y=y,W=w)
        if 'history' in result: save_json(folder/'history.json',result['history'])
        effective=sc['A_eff']
        if a.method=='keziou':
            from experience_6.run_exp6_multi_copula import _keziou_internal_effective_mixing
            effective=_keziou_internal_effective_mixing(sc['X'],effective)
        row['metrics']=C.evaluate(a.method+' '+a.dtype,y,w,sc['S'],effective)
        if a.mode=='baseline' and a.dtype=='float64' and a.method=='ccca':
            with np.load(archive(4000,0)) as z: row['archive_regression']={k:differences(result[k],z[k]) for k in ('W','Y')}
            if not all(v['identical'] for v in row['archive_regression'].values()): row['status']='archive_contradiction'
        if a.mode!='baseline':
            baseline=json.loads((folder.parent/'baseline'/'run.json').read_text(encoding='utf-8'))
            row['bit_identical_to_baseline']=row['output_hashes']==baseline['output_hashes']
            if not row['bit_identical_to_baseline']: row['status']='instrumentation_contradiction'
        if collector: assert row['profile']['updates']==row['updates']
        if counter: assert row['analytical']['updates']==row['updates']
    except Exception as e:
        row.update(status='failed',error=repr(e),traceback=traceback.format_exc(),oom='out of memory' in str(e).lower())
    save_json(folder/'run.json',row)
    save_csv(folder/'run.csv',[{k:v for k,v in row.items() if not isinstance(v,(dict,list))}])
    print(json.dumps({k:row.get(k) for k in ('method','dtype','mode','status','updates','time_total_s','error')}),flush=True)

if __name__=='__main__': main()
