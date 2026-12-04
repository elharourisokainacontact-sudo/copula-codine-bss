import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import torch._dynamo,torch.nested._internal.nested_tensor
import ccca_precision_original as c2
import ccca_blocked_nd_precision as c3
import codine_instrumented as ci
import copula_codine_bss_demo as demo
from codine_experiment_utils import pca_whiten
from copula_target_samplers import sample_target_copula
from experience_4.run_exp4_gumbel_tau_dimensionality import gumbel_dimension_config
def codine(data,seed,instrumented=True,trace=None):
    x=data['X'];s=data['S'];ae=data['A_eff'];d=x.shape[1]
    cfg=gumbel_dimension_config(seed,len(x),1000,d)
    xw,white=pca_whiten(x);aw=white@ae
    uv,_=sample_target_copula(size=max(4096,len(x)),n_src=d,family='gumbel',param=10/7,seed=100000+seed)
    ci.DEFERRED.clear()
    if instrumented:y,b,h=ci.train_codine_bss(xw,s,aw,cfg,reference_uv_np=uv)
    else:
        import contextlib,io
        def capture(frame,event,arg):
            if event=='return' and frame.f_code is demo.train_codine_bss.__code__:
                z=frame.f_locals
                with torch.no_grad():
                    trace['raw']=( (z['x_data']@z['b_matrix'].T).detach().cpu().numpy().astype(np.float64),z['b_matrix'].detach().cpu().numpy().astype(np.float64))
                    trace['ema']=(z['final_y'].copy(),z['final_b'].copy())
        sys.setprofile(capture)
        try:
            with contextlib.redirect_stdout(io.StringIO()):y,b,h=demo.train_codine_bss(xw,s,aw,cfg,reference_uv_np=uv)
        finally:sys.setprofile(None)
    final=h.pop('final_outputs') if instrumented else trace
    outputs={key:{'Y':yy,'W':bb@white,'B':bb} for key,(yy,bb) in final.items()}
    outputs['selected']={'Y':y,'W':b@white,'B':b}
    return dict(outputs=outputs,history=h,optimization_s=h['elapsed_sec'],updates=1000,stop_reason='update_cap',white=white,deferred=list(ci.DEFERRED))
def loss(xt,b):
    if xt.shape[1]==2:return c2.loss_gradient(xt,b,'gumbel',10/7,2048,'cdf','adaptive')
    return c3.loss_gradient(xt,b,10/7,2048)
def ccca(data,budget=False):
    x=np.asarray(data['X'],dtype=np.float64);xt=torch.tensor(x,dtype=torch.float32,device='cuda');b=torch.eye(x.shape[1],dtype=xt.dtype,device=xt.device)
    history=[];states={};stop='update_cap';first_tol=None;elapsed=0.;last=0
    torch.cuda.synchronize();start=time.perf_counter()
    for k in range(1,(1000 if budget else 500)+1):
        value,gradient=loss(xt,b);candidate=b-.01*gradient
        if not torch.isfinite(candidate).all() or not torch.isfinite(value):stop='nonfinite_failure';break
        condition=float(torch.linalg.cond(candidate));change=float(torch.linalg.vector_norm(candidate-b))
        history.append(dict(update=k,objective_before=float(value),update_norm=change,condition=condition,gradient_norm=float(torch.linalg.vector_norm(gradient))))
        if not np.isfinite(condition) or condition>1e10:stop='singular_failure';break
        prev=b;b=candidate;last=k
        if change<1e-6 and first_tol is None:first_tol=k
        if budget and k in [250,500,750,1000]:
            torch.cuda.synchronize();elapsed+=time.perf_counter()-start
            states[k]=dict(B=b.cpu().numpy().copy(),relative_update=change/float(torch.linalg.vector_norm(prev)),optimization_s=elapsed)
            torch.cuda.synchronize();start=time.perf_counter()
        if change<1e-6 and not budget:stop='separator_tolerance';break
    torch.cuda.synchronize();elapsed+=time.perf_counter()-start
    w=b.cpu().numpy()
    return dict(outputs={'final':{'Y':x@w.T,'W':w,'B':w}},history=history,optimization_s=elapsed,updates=last,stop_reason=stop,first_tolerance_update=first_tol,states=states)
def score(output,data):
    ev=demo.evaluate_demixing(output['Y'],data['S'],output['W'],data['A_eff'])
    return dict(SNR=ev['mean_snr_db'],MSE=ev['mean_mse'],corr=ev['mean_abs_corr'],Amari=ev['amari'],worst_SNR=min(ev['snrs']),per_source=ev['per_source'],perm=ev['perm'])
