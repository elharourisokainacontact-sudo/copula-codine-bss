from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from repo_bootstrap import REPO_ROOT

from dataclasses import dataclass
import math,time
import numpy as np
import torch
from gumbel_density_nd_precision import log_density

def loss_gradient(x,b,theta,block_size=512):
    if x.ndim!=2 or x.shape[1]<2 or b.shape!=(x.shape[1],x.shape[1]):
        raise ValueError("Require N x d observations and d x d separator")
    if x.dtype not in (torch.float64,torch.float32) or b.dtype!=x.dtype or block_size<1:
        raise ValueError("Require matching float64/float32 tensors and positive block_size")
    n,d=x.shape
    with torch.no_grad():
        y=x@b.T
        h=(4/3)**.2*n**(-.2)*y.std(0,correction=1)
        if torch.any(h<=1e-12):
            raise ArithmeticError("Vanishing marginal bandwidth")
        u=torch.empty_like(y)
        for a in range(0,n,block_size):
            z=slice(a,min(a+block_size,n))
            for j in range(d):
                delta=(y[z,j,None]-y[None,:,j])/h[j]
                u[z,j]=torch.special.ndtr(delta).mean(1)
                del delta
        H=(4/(d+2))**(1/(d+4))*n**(-1/(d+4))*u.std(0,correction=1)
        sums=torch.empty(n,device=x.device,dtype=x.dtype)
        for a in range(0,n,block_size):
            z=slice(a,min(a+block_size,n))
            delta=(u[z,None,:]-u[None,:,:])/H
            sums[z]=torch.exp(-.5*delta.square().sum(2)).sum(1)
            del delta
        value=sums.log().mean()-math.log(n)-d/2*math.log(2*math.pi)-H.log().sum()
        gu=torch.empty_like(u)
        gH=-1/H
        for a in range(0,n,block_size):
            z=slice(a,min(a+block_size,n))
            delta=(u[z,None,:]-u[None,:,:])/H
            square=delta.square()
            kernel=torch.exp(-.5*square.sum(2))
            weight=kernel*(1/sums[z,None]+1/sums[None,:])
            gu[z]=-(weight[:,:,None]*delta).sum(1)/(n*H)
            gH+=((kernel/sums[z,None])[:,:,None]*square).sum((0,1))/(n*H)
            del delta,square,kernel,weight
    with torch.enable_grad():
        ut=u.detach().requires_grad_(True)
        target=log_density(ut.clamp(1e-12,1-1e-12),theta)
        target_score,=torch.autograd.grad(target.sum(),ut)
    with torch.no_grad():
        value-=target.detach().mean()
        gu-=target_score/n
        uc=u-u.mean(0)
        gu+=gH*H*uc/uc.square().sum(0)
        gy=torch.empty_like(y)
        gh=torch.zeros_like(h)
        for a in range(0,n,block_size):
            z=slice(a,min(a+block_size,n))
            for j in range(d):
                delta=(y[z,j,None]-y[None,:,j])/h[j]
                kernel=torch.exp(-.5*delta.square())/math.sqrt(2*math.pi)
                gy[z,j]=(gu[z,j]*kernel.sum(1)-kernel@gu[:,j])/(n*h[j])
                gh[j]-=(gu[z,j]*(kernel*delta).sum(1)).sum()/(n*h[j])
                del delta,kernel
        yc=y-y.mean(0)
        gy+=gh*h*yc/yc.square().sum(0)
        return value,gy.T@x

@dataclass(frozen=True)
class Settings:
    step:float=.01
    max_updates:int=500
    tolerance:float=1e-6
    block_size:int=512
    orientation:str="cdf"
    bandwidth_gradient:str="adaptive"
    dtype:str="float64"
    selection:str="last iterate"
    initialization:str="identity"
    whitening:bool=False
    device:str="cuda"

def solve_known_gumbel(x,theta,settings=Settings()):
    if (settings.orientation!="cdf" or settings.bandwidth_gradient!="adaptive"
        or settings.dtype not in ("float64","float32") or settings.selection!="last iterate"
        or settings.initialization!="identity" or settings.whitening):
        raise ValueError("A8 preserves the declared A6 comparison protocol")
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all():
        raise ValueError("Finite N x d observations required")
    if settings.max_updates<1 or settings.max_updates>500 or settings.step!=.01 or settings.tolerance!=1e-6:
        raise ValueError("Keep A6 step/tolerance and at most500 updates")
    xt=torch.tensor(x,dtype=getattr(torch,settings.dtype),device=settings.device)
    b=torch.eye(x.shape[1],dtype=xt.dtype,device=xt.device)
    history=[]
    stop="update_cap"
    started=time.perf_counter()
    for k in range(1,settings.max_updates+1):
        value,gradient=loss_gradient(xt,b,theta,settings.block_size)
        candidate=b-settings.step*gradient
        if not torch.isfinite(candidate).all() or not torch.isfinite(value):
            stop="nonfinite_failure"
            break
        condition=float(torch.linalg.cond(candidate))
        change=float(torch.linalg.vector_norm(candidate-b))
        history.append({"update":k,"objective_before":float(value),"parameter":float(theta),
                        "update_norm":change,"condition":condition,
                        "gradient_norm":float(torch.linalg.vector_norm(gradient))})
        if not np.isfinite(condition) or condition>1e10:
            stop="singular_failure"
            break
        b=candidate
        if change<settings.tolerance:
            stop="separator_tolerance"
            break
    if xt.is_cuda:
        torch.cuda.synchronize()
    w=b.cpu().numpy()
    return {"W":w,"Y":x@w.T,"history":history,
            "meta":{"attempted_updates":len(history),"stop_reason":stop,
                    "block_size":settings.block_size,"elapsed":time.perf_counter()-started}}
