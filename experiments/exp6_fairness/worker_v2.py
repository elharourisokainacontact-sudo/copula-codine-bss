import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from solvers import *
from audit_metrics.profile_table7_resources import Monitor
import argparse,traceback

if __name__ == "__main__":
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True);ap.add_argument('--cell',required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--method',required=True);ap.add_argument('--attempt',type=int,default=0);ap.add_argument('--block',type=int,required=True);a=ap.parse_args()
    tag=f'{a.task}_{a.cell}_{a.method}_seed{a.seed}_attempt{a.attempt}'
    dest=OUT/'runs'/tag;dest.mkdir(parents=True,exist_ok=False)
    assert json.loads((OUT/'replay_validation.json').read_text())['passed']
    wait_ac(tag)
    env0=environment();dump(dest/'environment_start.json',env0)
    data=dict(np.load(OUT/'data'/f'{a.cell}_seed{a.seed}.npz'))
    meta=json.loads((OUT/'data'/f'{a.cell}_seed{a.seed}.json').read_text())
    assert all(arrsha(data[k])==v for k,v in meta['hashes'].items())
    warm();mon=Monitor();mon.start()
    baseline=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
    modules_before=set(sys.modules)
    torch.cuda.synchronize();t0=time.perf_counter()
    try:
        r=codine(data,a.seed) if a.method=='codine' else ccca(data,budget=a.task=='B')
        torch.cuda.synchronize();t1=time.perf_counter()
        modules_after_timing=set(sys.modules)
    except Exception:
        torch.cuda.synchronize();mon.stop();dump(dest/'failure.json',dict(traceback=traceback.format_exc(),environment_end=environment()));raise
    peaks=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
    process_peaks=mon.stop();env1=environment()
    scores={k:score(v,data) for k,v in r['outputs'].items()}
    arrays={f'{k}_{name}':v for k,o in r['outputs'].items() for name,v in o.items()}
    npz(dest/'outputs.npz',**arrays)
    published={}
    if a.task=='A' and a.cell in ['C1','C2']:
        if a.method=='ccca':
            import pandas as pd
            refpath=REPO_ROOT/'analysis/inputs/ccca_precision_exp6.csv'
            references=pd.read_csv(refpath,float_precision='round_trip')
            rows=references[references.D.eq(data['X'].shape[1]) & references.seed.eq(a.seed) & references.dtype.eq('float32')]
            assert len(rows)==1
            ref=rows.iloc[0];difference=scores['final']['SNR']-float(ref['SNR(dB)'])
            published=dict(path=str(refpath),sha256=sha(refpath),SNR_difference=difference,within_1e_6=abs(difference)<=1e-6)
        else:
            import pandas as pd
            csv=ROOT/'artifacts/metrics/revision_20260917/experience_4/outputs/exp4_gumbel_tau030_runs.csv'
            frame=pd.read_csv(csv);rows=frame[(frame['seed']==a.seed)&(frame['D']==data['X'].shape[1])&frame.Method.str.startswith('Copula-CODINE')]
            if len(rows)==1:
                ref=rows.iloc[0];published=dict(path=str(csv),sha256=sha(csv),SNR_difference=scores['selected']['SNR']-float(ref['SNR(dB)']),archived_SNR=float(ref['SNR(dB)']),replay_config=ref.get('meta.replay_config_json'))
    milestones=[]
    if a.task=='B':
        xt=torch.tensor(data['X'],dtype=torch.float32,device='cuda')
        for k,state in r['states'].items():
            b=state['B'];o={'Y':data['X']@b.T,'W':b};ev=score(o,data)
            objective=float(loss(xt,torch.tensor(b,device='cuda'))[0]);sv=np.linalg.svd(b.astype(np.float64),compute_uv=False)
            milestones.append(dict(update=k,objective=objective,sigma_min=float(sv[-1]),condition=float(sv[0]/sv[-1]),relative_update=state['relative_update'],optimization_s=state['optimization_s'],**ev))
            npz(dest/f'state_{k}.npz',B=b,Y=o['Y'])
        dump(dest/'milestones.json',milestones)
    checkpoint_scores=[]
    if a.method=='codine':
        for index,(y,b) in enumerate(r['deferred']):
            checkpoint_scores.append(dict(update=100*(index+1),**score({'Y':y,'W':b@r['white']},data)))
        dump(dest/'checkpoint_scores_outside_timing.json',checkpoint_scores)
    record=dict(tag=tag,task=a.task,cell=a.cell,seed=a.seed,method=a.method,attempt=a.attempt,block=a.block,total_s=t1-t0,optimization_s=r['optimization_s'],updates=r['updates'],stop_reason=r['stop_reason'],first_tolerance_update=r.get('first_tolerance_update'),scores=scores,published_check=published,peak_cuda=peaks,baseline_cuda=baseline,process_peaks=process_peaks,memory_errors=mon.errors,input_hashes=meta['hashes'],output_hashes={k:arrsha(v) for k,v in arrays.items()},output_file_sha256=sha(dest/'outputs.npz'),protocol_sha256=sha(OUT/'protocol_frozen.json'),code_sha256={str(p):sha(p) for p in [Path(__file__),OUT/'solvers.py',OUT/'common.py',*list((OUT/'sources').glob('*.py'))]},environment_start=env0,environment_end=env1,imports_during_timing=sorted(modules_after_timing-modules_before))
    dump(dest/'memory_trace.json',mon.samples);dump(dest/'history.json',r['history']);dump(dest/'run.json',record)
    with (dest/'run.log').open('x',encoding='utf8') as f:f.write(json.dumps(record,indent=2,ensure_ascii=False))
    print(tag,'seconds',round(record['total_s'],2),'SNR',{k:round(v['SNR'],6) for k,v in scores.items()},flush=True)
