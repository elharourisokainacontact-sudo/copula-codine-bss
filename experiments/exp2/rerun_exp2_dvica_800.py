from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import argparse, ast, csv, gc, hashlib, importlib, inspect, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))
from audit_metrics.recalculate_article_tables import config_from_builder, scenario
from bss_metrics import METRIC_VERSION, evaluate_sources, metric_fields
from experience_2 import benchmark_utils as bu
from audit_metrics.evaluate_rank_copula import assess

REV = ROOT/'artifacts/metrics/revision_20260917'
OUT = REPO_ROOT/'experiments/exp2/outputs/dvica_800'
VERSION = 'dvica-exp2-800-v1'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def equal(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()

def dump(p,j):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(j,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

def old_rows():
    p=REPO_ROOT/'experiments/exp2/outputs/exp2_dependent_runs.csv'
    return {int(r['seed']):r for r in csv.DictReader(p.open(encoding='utf-8-sig')) if r['Method']=='DV-ICA'}

def pairing(seed, old):
    s,x,a,_=scenario(2,old)
    reference=REV/f'smoothing_sensitivity/alpha1_batch1024_seed{seed}.npz'
    archived=ROOT/old['meta.evaluation_artifact']
    xw,aw,_,_=bu.whiten_observations_np(x,a)
    with np.load(reference) as z, np.load(archived) as dv:
        checks={k:equal(v,z[k]) for k,v in [('X',x),('S',s),('A',a)]}
        checks.update(S_vs_DV_archive=equal(s,dv['S']), A_whitened_vs_DV_archive=equal(aw,dv['A']))

        proof=dict(checks=checks, hashes={k:array_hash(v) for k,v in [('X',x),('S',s),('A',a),('X_whitened',xw),('A_whitened',aw)]},
                   shared_input_archive=str(reference), shared_input_archive_sha256=sha(reference),
                   old_DV_archive=str(archived), old_DV_archive_sha256=sha(archived),
                   note='Old DV NPZ retains S,A_whitened,Y,W but not X; X,S,A are compared bytewise with the paired published Exp.2 input archive.')
    if not all(checks.values()): raise RuntimeError(f'MISMATCH seed {seed}: {checks}')
    assert old['meta.metric_version']==METRIC_VERSION=='centered-reference-ls-v1'
    return s,x,a,xw,aw,proof

def run(seed, old):
    destination=OUT/f'dvica_800_seed{seed}.json'
    if destination.exists():
        print(f'seed {seed}: existing result preserved',flush=True)
        return
    s,x,a,xw_ref,aw_ref,proof=pairing(seed,old)
    gc.collect(); torch.cuda.empty_cache()
    torch.cuda.synchronize()

    start=time.perf_counter()
    fn=getattr(importlib.import_module('methodes.standard_dv_method'),'run_standard_dv')
    cfg=config_from_builder(1)['STANDARD_DV_CONFIG'].copy()
    cfg.update(device='cuda',critic_steps=1,return_best=False,torch_seed=42)
    assert cfg['num_epochs']==800 and cfg['batch_size']==1024 and cfg['hidden_dim']==128 and cfg['lr']==1e-3
    xw,aw,whitener,evals=bu.whiten_observations_np(x,a)
    raw=fn(xw,s,**cfg)
    torch.cuda.synchronize()
    total=time.perf_counter()-start
    assert equal(xw,xw_ref) and equal(aw,aw_ref)
    assert raw['meta']['milestones']==[600] and raw['meta']['torch_seed']==42
    met=evaluate_sources(raw['Y'],s)
    result={'Method':'DV-ICA','seed':seed,'D':2,'N_samples':4000,
            'preprocess':'standardized+whitened','status':'ok',
            'SNR(dB)':met['mean_snr_db'],'|r|':met['mean_abs_corr'],'MSE':met['mean_mse'],
            'Amari':bu.amari_on(raw['W'],aw,perm=met['perm']),
            'perm':list(met['perm']),**metric_fields(met),
            'time_total(s)':total,'time_core(s)':float(raw['elapsed']),
            'meta.replay_config_json':json.dumps(cfg),**{f'meta.{k}':v for k,v in raw['meta'].items()}}
    copula,u,raw_u=assess(raw['Y'],s)
    arrays=OUT/f'dvica_800_seed{seed}.npz'
    with arrays.with_suffix('.npz.tmp').open('wb') as f:
        np.savez_compressed(f,X=x,S=s,A=a,X_whitened=xw,A_whitened=aw,W=raw['W'],Y=raw['Y'],
            whitener=whitener,aligned_ranks=u,raw_ranks=raw_u,loss_hist=raw['loss_hist'],
            mean_snr_hist=raw['mean_snr_hist'],snr_hists=raw['snr_hists'])
    arrays.with_suffix('.npz.tmp').replace(arrays)
    record=dict(version=VERSION,seed=seed,status='completed',config=cfg,
        effective_defaults={k:p.default for k,p in inspect.signature(fn).parameters.items() if p.default is not inspect.Parameter.empty},
        effective_milestones=[600],effective_final_lr=1e-4,metric_version=METRIC_VERSION,
        pairing=proof,result=result,copula=copula,per_source=met['per_source'],
        arrays=str(arrays),arrays_sha256=sha(arrays),
        provenance={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),REPO_ROOT/'comparators/methodes/standard_dv_method.py',ROOT/'src/bss_metrics.py',
          REPO_ROOT/'analysis/inputs/method_configs.json',ROOT/'analysis/recalculate_article_tables.py',ROOT/'experiments/exp7/evaluate_rank_copula.py']})
    dump(destination,record)
    (OUT/f'dvica_800_seed{seed}.log').write_text(json.dumps(dict(seed=seed,status='completed',pairing=proof['checks'],result=result,copula=copula),indent=2),encoding='utf-8')
    print(f"seed {seed}: SNR={result['SNR(dB)']:.9f} dB; total={total:.6f}s; paired PASS",flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=range(5))
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    old=old_rows()
    seeds=[args.seed] if args.seed is not None else list(range(5))

    proofs={seed:pairing(seed,old[seed])[-1] for seed in seeds}
    dump(OUT/'pairing_checks.json',proofs)
    if args.check_only:
        print('All requested data pairs verified bit for bit.');return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU fallback prohibited')
    for seed in seeds:run(seed,old[seed])
    records=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(OUT.glob('dvica_800_seed*.json'))]
    flat=[{**r['result'],**r['copula']} for r in records]
    with (OUT/'exp2_dvica_800_runs.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)

if __name__=='__main__':main()
