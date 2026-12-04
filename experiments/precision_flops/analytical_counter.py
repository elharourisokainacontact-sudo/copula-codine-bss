
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import math, collections
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import instrumentation_v2 as I

def tensors(v):
    if isinstance(v,torch.Tensor): return [v]
    if isinstance(v,(tuple,list)): return [t for x in v for t in tensors(x)]
    if isinstance(v,dict): return [t for x in v.values() for t in tensors(x)]
    return []

class ArithmeticCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.step=0; self.rows=collections.defaultdict(lambda:dict(calls=0,arithmetic=0,exp=0,erf=0,log=0,log1p=0,Phi=0,sqrt=0,pow_other=0,opaque_svd=0,unmodelled=0))
    def before_step(self): self.step+=1
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}; result=func(*args,**kwargs)
        tin=tensors(args); tout=tensors(result)
        name=str(func); op=name.split('.')[1]
        if not tin and not tout: return result
        sizes=[list(t.shape) for t in tin]; outs=[list(t.shape) for t in tout]
        label=I.COMPONENT_STACK[-1] if I.COMPONENT_STACK else 'separator_update'
        key=json.dumps([self.step,label,name,sizes,outs],separators=(',',':'))
        row=self.rows[key]; row['calls']+=1
        n=tin[0].numel() if tin else 0
        m=tout[0].numel() if tout else 0
        floating=bool(tin and (tin[0].is_floating_point() or tin[0].is_complex()))
        arithmetic=0; handled=True
        if op in ('add','add_','sub','sub_','rsub','mul','mul_','div','div_','true_divide','neg','neg_','reciprocal','reciprocal_'):
            arithmetic=m if floating else 0
        elif op in ('mm','bmm'):
            a,b=tin[:2]; arithmetic=2*math.prod(a.shape[:-1])*a.shape[-1]*b.shape[-1]
        elif op=='mv': arithmetic=2*tin[0].numel()
        elif op=='dot': arithmetic=2*n
        elif op in ('addmm','baddbmm'):
            a,b=tin[1:3]; arithmetic=2*math.prod(a.shape[:-1])*a.shape[-1]*b.shape[-1]+m
        elif op=='addmv': arithmetic=2*tin[1].numel()+m
        elif op in ('sum','prod'): arithmetic=max(0,n-m) if floating else 0
        elif op=='mean': arithmetic=n
        elif op in ('std','var'):
            arithmetic=4*n
            if op=='std': row['sqrt']+=m
        elif op in ('cumsum','cumprod'):
            dim=int(args[1]); length=tin[0].shape[dim]; arithmetic=(length-1)*(n//length) if floating and length else 0
        elif op=='pow':
            exponent=args[1] if len(args)>1 else None
            if isinstance(exponent,(int,float)) and exponent in (2,-1): arithmetic=m
            elif exponent==.5: row['sqrt']+=m
            elif isinstance(exponent,(int,float)) and exponent in (0,1): arithmetic=0
            else: row['pow_other']+=m
        elif op=='square': arithmetic=m
        elif op in ('sqrt','rsqrt'):
            row['sqrt']+=m
            if op=='rsqrt': arithmetic=m
        elif op in ('exp','expm1'): row['exp']+=m
        elif op in ('erf','erfc'): row['erf']+=m
        elif op in ('log','log2','log10'): row['log']+=m
        elif op=='log1p': row['log1p']+=m
        elif op=='special_ndtr': row['Phi']+=m
        elif op=='linalg_vector_norm':
            order=args[1] if len(args)>1 else 2
            if order==2: arithmetic=2*n-m; row['sqrt']+=m
            elif order==1: arithmetic=n-m
            else: row['unmodelled']+=1
        elif op=='_linalg_svd': row['opaque_svd']+=1
        elif op in ('addcdiv','addcdiv_','addcmul','addcmul_'): arithmetic=3*m
        elif op in ('clone','detach','alias','view','_unsafe_view','reshape','as_strided','as_strided_','transpose','t',
            'permute','slice','select','select_scatter','slice_scatter','unsqueeze','squeeze','expand','expand_as',
            'copy_','_to_copy','to','empty','empty_like','empty_strided','zeros','zeros_like','ones','ones_like',
            'full','full_like','new_zeros','new_empty','fill_','zero_','eye','cat','stack','split','unbind','flip',
            'isnan','isinf','isfinite','abs','eq','ne','lt','le','gt','ge','any','all','clamp','clamp_min','clamp_max',
            'maximum','minimum','max','min','amax','amin','where','masked_fill','masked_fill_','logical_and',
            'logical_or','bitwise_and','bitwise_or','bitwise_not','_local_scalar_dense','lift_fresh','lift_fresh_copy',
            'index','index_put_','gather','scatter_','scatter','arange','sort','topk','nonzero','is_nonzero'):
            pass
        else: handled=False
        if not handled: row['unmodelled']+=1
        row['arithmetic']+=int(arithmetic)
        return result
    def result(self,folder):
        rows=[dict(update=json.loads(k)[0],component=json.loads(k)[1],operator=json.loads(k)[2],
                   input_shapes=json.loads(k)[3],output_shapes=json.loads(k)[4],**v) for k,v in self.rows.items()]
        totals=collections.Counter(); comps=collections.defaultdict(collections.Counter); steps=collections.defaultdict(collections.Counter)
        fields=('arithmetic','exp','erf','log','log1p','Phi','sqrt','pow_other','opaque_svd','unmodelled')
        for r in rows:
            for k in fields: totals[k]+=r[k]; comps[r['component']][k]+=r[k]; steps[r['update']][k]+=r[k]
        save_csv(folder/'analytical_operators.csv',rows)
        save_csv(folder/'analytical_per_update.csv',[dict(update=s,**c) for s,c in sorted(steps.items())])
        save_csv(folder/'analytical_components.csv',[dict(component=s,**c) for s,c in comps.items()])
        return dict(updates=self.step,totals=dict(totals),components={k:dict(v) for k,v in comps.items()},
            per_update={k:dict(v) for k,v in steps.items()},unmodelled_operators=sorted(set(r['operator'] for r in rows if r['unmodelled'])),
            opaque_operators=sorted(set(r['operator'] for r in rows if r['opaque_svd'])),
            model='Actual full-run dispatched shapes; 2mnk matrix products, one arithmetic operation per element, reduction L-1, mean L, two-pass variance/std 4L; special functions separate; comparisons, memory movement and indexing excluded.')
