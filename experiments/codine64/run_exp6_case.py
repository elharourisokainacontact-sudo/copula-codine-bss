import argparse, gc, json, time, traceback, platform, os
from common import *
from run_exp6 import load_manifest, verify_integrity
EXP6 = ROOT / "exp6"
import numpy as np
import torch
from copula_target_samplers import sample_target_copula
from bss_metrics import METRIC_VERSION, metric_fields

class Audit:
    def __init__(self, module, precision):
        self.module, self.precision = module, precision
        self.counts = dict(batch_calls=0, critic_updates=0, separator_updates=0)
        self.dtypes = {}
        self.initial_weights = None
        self.optimizers = []
    def install(self):
        m = self.module
        sample, objective, gradient, step = m.sample_batch, m.codine_kl_objective, m.explicit_b_gradient, torch.optim.Adam.step
        expected = torch.float64 if self.precision==64 else torch.float32
        def check(name, t):
            assert t.dtype == expected, (name,t.dtype,expected)
            self.dtypes[name] = str(t.dtype)
        def batch(x, n):
            check('training_or_target_data', x)
            self.counts['batch_calls'] += 1
            return sample(x,n)
        def obj(net, u, ref):
            check('pseudo_observations',u);check('target_batch',ref)
            if self.initial_weights is None:
                self.initial_weights = hashlib.sha256(b''.join(p.detach().cpu().numpy().astype(np.float64).tobytes() for p in net.parameters())).hexdigest()
                for p in net.parameters():check('critic_parameters',p)
            result=objective(net,u,ref);check('objective',result)
            return result
        def grad(net,x,b):
            check('separator',b)
            value,g=gradient(net,x,b);check('explicit_gradient',g)
            return value,g
        def adam(opt,*args,**kw):
            params=opt.param_groups[0]['params']
            key='separator_updates' if len(params)==1 else 'critic_updates'
            if self.counts[key]==0:
                for p in params:
                    if p.grad is not None:check(key+'_gradient',p.grad)
            ret=step(opt,*args,**kw)
            if self.counts[key]==0:
                for state in opt.state.values():
                    for name,v in state.items():
                        if name in ('exp_avg','exp_avg_sq'):check(key+'_'+name,v)
                        elif isinstance(v,torch.Tensor):self.dtypes[key+'_'+name]=str(v.dtype)
            self.counts[key]+=1
            return ret
        m.sample_batch,m.codine_kl_objective,m.explicit_b_gradient=batch,obj,grad
        torch.optim.Adam.step=adam
        self.restore=lambda: (setattr(m,'sample_batch',sample),setattr(m,'codine_kl_objective',objective),setattr(m,'explicit_b_gradient',gradient),setattr(torch.optim.Adam,'step',step))

def run(cid,precision=64,validation=False):
    info=load_manifest();case=next(c for c in info['cases'] if c['case_id']==cid)
    if validation and not case.get('archive_artifact'):
        raise FileNotFoundError('Original replay arrays are not redistributed; array validation is unavailable.')
    out=EXP6/('validation' if validation else 'outputs')
    stem=cid+('_replay32' if validation else '')
    dest=out/(stem+'.json')
    if dest.exists():
        old=json.loads(dest.read_text(encoding='utf-8'))
        if old.get('status')!='running':print('SKIP',stem,old.get('status'));return
    verify_integrity()
    torch.set_num_threads(info['threads'])
    torch.set_default_dtype(torch.float32) 
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; CPU substitution is not permitted')
    path=EXP6/'inputs'/(cid+'.npz')
    assert digest(path)==case['input_sha256'], 'MISMATCH frozen input'
    with np.load(path) as z: x,s,a,target=[z[k].copy() for k in ('X','S','A','target')]
    for name,v in dict(X=x,S=s,A=a,target=target).items():assert array_digest(v)==case['array_sha256'][name]
    m=load_module(precision);cfg=m.TrainConfig(**case['config'])
    audit=Audit(m,precision);audit.install()
    warm=torch.ones((32,32),device='cuda');warm=warm@warm;torch.cuda.synchronize();del warm
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    free,total=torch.cuda.mem_get_info()
    row=dict(case_id=cid,experiment=case['experiment'],D=case['D'],N=case['N'],seed=case['seed'],precision=precision,
        Method=f'Copula-CODINE float{precision}',status='running',pid=os.getpid(),metric_version=METRIC_VERSION,
        config=case['config'],pairing=case['pairing'],input_sha256=case['input_sha256'],
        cuda_baseline=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),driver_free=free,driver_total=total),
        environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),threads=torch.get_num_threads(),allow_tf32=False),
        target_size=case['target_size'],target_family=case['target_family'],target_param=case['target_param'])
    atomic_json(dest,row)
    print('START',cid,'float'+str(precision),flush=True)
    y=b=history=None
    torch.cuda.synchronize();start=time.perf_counter()
    try:
        xw,white=m.pca_whiten(x);aw=white@a
        uv,meta=sample_target_copula(case['target_size'],case['D'],case['target_family'],param=case['target_param'],seed=100000+case['seed'])
        y,b,history=m.train_codine_bss(xw,s,aw,cfg,reference_uv_np=uv)
        torch.cuda.synchronize()
        row['time_total(s)']=time.perf_counter()-start
        row['status']='completed'
    except Exception as exc:
        row['time_total(s)']=time.perf_counter()-start
        row['status']='out_of_memory' if isinstance(exc,torch.cuda.OutOfMemoryError) else 'failed'
        row['error']=repr(exc);row['traceback']=traceback.format_exc()
    finally:
        row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        row['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved()
        row['dtype_audit']=audit.dtypes;row['counts']=audit.counts;row['initial_weights_sha256']=audit.initial_weights
        audit.restore()
    try:
        if row['status']=='completed':
            assert np.array_equal(uv,target), 'MISMATCH target pool'
            assert np.isfinite(y).all() and np.isfinite(b).all(), 'nonfinite estimates'
            assert np.isfinite(history['kl']).all() and np.isfinite(history['checkpoint_mmd2']).all(), 'nonfinite history'
            assert audit.counts['critic_updates']==cfg.num_epochs*cfg.t_steps_per_epoch
            assert audit.counts['separator_updates']==cfg.num_epochs
            assert audit.counts['batch_calls']==cfg.num_epochs*(cfg.t_steps_per_epoch*2+1)
            w=b@white
            met=m.evaluate_demixing(y,s,w,a)
            row.update({'SNR(dB)':met['mean_snr_db'],'|r|':met['mean_abs_corr'],'MSE':met['mean_mse'],
                'Amari':met['amari'],'perm':met['perm'],'per_source':met['per_source'],
                'signs':[1 if t['beta']>=0 else -1 for t in met['per_source']],
                'time_core(s)':history['elapsed_sec'],'selected_epoch':history['selected_epoch'],
                'selected_target_mmd2':history['selected_mmd2'],'selection_rule':history['selection_rule'],
                'stop_reason':'fixed_update_budget','target_pool_sha256':array_digest(uv), **case['scenario_meta']})
            row.update(metric_fields(met))
            if case['experiment']==2:
                from audit_metrics.evaluate_rank_copula import assess
                rec,_,_=assess(y,s)
                row['copula_diagnostics']=rec
            if validation:
                with np.load(case['archive_artifact']) as z:
                    diff=float(np.max(np.abs(y-z['Y'])))
                row['replay_Y_max_abs']=diff;row['replay_tolerance']=1e-8
                assert diff<=1e-8, ('MISMATCH original float32 replay',diff)
                for key in ['SNR(dB)','|r|','MSE','Amari']:
                    assert abs(row[key]-float(case['archive_row'][key]))<=1e-8,(key,row[key],case['archive_row'][key])
            np.savez_compressed(out/(stem+'.npz'),Y=y,W=w,B_whitened=b,S=s,A=a,X=x)
            atomic_json(out/(stem+'_history.json'),history)
    except Exception as exc:
        row['status']='MISMATCH' if 'MISMATCH' in str(exc) else 'validation_failed'
        row['error']=repr(exc);row['traceback']=traceback.format_exc()
    atomic_json(dest,row)
    print('DONE',cid,row['status'],'SNR',row.get('SNR(dB)'),'seconds',row['time_total(s)'],flush=True)
    if row['status'] in ('MISMATCH','validation_failed'):raise SystemExit(2)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--replay32',action='store_true');args=p.parse_args()
    run(args.case,32 if args.replay32 else 64,args.replay32)
