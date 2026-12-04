
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import math

def formulas(method,n=4000,block_size=2048):
    p=n*n; blocks=math.ceil(n/block_size)
    if method=='keziou':
        arithmetic=dict(pairwise_differences=18*p,marginal_smoothing=20*p,copula_density=10*p+2,
            gradient_contractions=51*p+20*n+6,target_density_score=26*n,bandwidths=16*n+8,
            separator_update=8*n+8)
        initial=dict(initial_preprocessing=14*n,separator_update=8*n)
        instrumented=dict(pairwise_differences=0,marginal_smoothing=8*p,copula_density=6*p+1,
            gradient_contractions=30*p+1,target_density_score=16*n,bandwidths=8,separator_update=8*n+4)
        instrumented_initial=dict(initial_preprocessing=0,separator_update=8*n)
        trans=dict(exp=8*p,erf=4*p,log=0,log1p=0,sqrt=4,opaque_svd=0)
    elif method=='ccca':
        arithmetic=dict(pairwise_differences=20*p,marginal_smoothing=14*p,copula_density=9*p+4,
            gradient_contractions=21*p+(48+2*blocks)*n+4+12*blocks,target_density_score=25*n,
            bandwidths=16*n+4,separation=8*n,separator_update=27)
        initial={}
        instrumented=dict(pairwise_differences=4*p,marginal_smoothing=8*p,copula_density=2*p,
            gradient_contractions=8*p+(19+blocks)*n+6+8*blocks,target_density_score=11*n,
            bandwidths=4,separation=8*n,separator_update=4)
        instrumented_initial={}
        trans=dict(exp=4*p,erf=2*p,log=n+2,log1p=n,sqrt=6,opaque_svd=1)
    else: raise ValueError(method)
    return dict(method=method,N=n,D=2,blocks=blocks,arithmetic_per_update=arithmetic,initial=initial,
        predicted_instrumented_per_update=instrumented,predicted_instrumented_initial=instrumented_initial,
        transcendental_per_update=trans,total_per_update=sum(arithmetic.values()),total_initial=sum(initial.values()),
        predicted_instrumented_total_per_update=sum(instrumented.values()),
        cpu_final_separation=8*n if method=='ccca' else 0)
