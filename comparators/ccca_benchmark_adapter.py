
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
from repo_bootstrap import REPO_ROOT

from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch
from methodes.ccca_article_bivariate import run_ccca_article
from experience_3.benchmark_utils import evaluate_method

DEFAULT_CCCA_CONFIG = dict(max_updates=500,step=.01,tolerance=1e-6,
    orientation='paper_survival',bandwidth_gradient='adaptive',block_size=2048,device='cuda')


def evaluate_ccca_case(x,s,a,family,context,config=None):
    cfg=dict(DEFAULT_CCCA_CONFIG)
    if config is not None:
        cfg.update(config)
    forbidden={'theta_pair','copula_param','true_theta','family','target_mode'} & cfg.keys()
    if forbidden:
        raise ValueError('CCCA estimates its parameter; forbidden config keys: '+str(sorted(forbidden)))
    history_dir=cfg.pop('history_dir',None)
    name='CCCA (CoS, fixed GD)'
    row=dict(context,Method=name,D=int(x.shape[1]),N_samples=len(x),preprocess='standardized',
             method_N_samples=len(x),model_copula_family=family,model_copula_param=None,
             model_copula_kendall_tau=None,estimated_keziou_internal_gb=np.nan,
             error_type=None,error_message=None)
    if x.shape[1]!=2:
        return dict(row,status='skipped_dim_guard',error_type='DimSkip',
                    error_message='Bivariate CCCA reconstruction only',
                    **{k:np.nan for k in ['SNR(dB)','|r|','MSE','Amari','time_total(s)','time_core(s)']})
    if str(cfg['device']).startswith('cuda'):
        torch.cuda.synchronize()
    started=time.perf_counter()
    try:
        fit=run_ccca_article(x,family=family,**cfg)
        if str(cfg['device']).startswith('cuda'):
            torch.cuda.synchronize()
        total=time.perf_counter()-started
        row.update(evaluate_method(name,fit['Y'],fit['W'],s,a))
        row.update({'meta.'+k:v for k,v in fit['meta'].items()})
        row.update(status='numerical_failure' if fit['meta']['stop_reason'].endswith('_failure') else 'ok',
                   converged=fit['meta']['converged'],**{'time_total(s)':total,'time_core(s)':fit['elapsed'],
                   'time_preprocess(s)':total-fit['elapsed']})
        if history_dir is not None:
            dest=Path(history_dir); dest.mkdir(parents=True,exist_ok=True)
            key=hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()[:20]
            path=dest/(key+'.json')
            path.write_text(json.dumps(fit['history'],indent=2),encoding='utf-8')
            row['meta.history_artifact']=str(path)
    except Exception as exc:
        row.update(status='error',error_type=type(exc).__name__,error_message=str(exc),
                   **{'time_total(s)':time.perf_counter()-started,'time_core(s)':np.nan,
                   'SNR(dB)':np.nan,'|r|':np.nan,'MSE':np.nan,'Amari':np.nan})
    return row
