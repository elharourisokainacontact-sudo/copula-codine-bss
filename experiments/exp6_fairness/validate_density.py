import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import os,sys,json,hashlib,itertools,math,time
from pathlib import Path
OUT=Path(__file__).resolve().parent; ROOT=REPO_ROOT
sys.dont_write_bytecode=True
sys.path.insert(0,str(REPO_ROOT/'experiments/ccca_d3'))
import numpy as np
import torch
import sympy as sp
import mpmath as mp
from scipy.stats import qmc
from gumbel_density_nd import log_density
if __name__ == "__main__":
    torch.set_num_threads(6)
    P=json.loads((OUT/'protocol_frozen.json').read_text())
    assert hashlib.sha256((OUT/'protocol_frozen.json').read_bytes()).hexdigest()==(OUT/'protocol_frozen.sha256').read_text().split()[0]
    mp.mp.dps=80
    u=sp.symbols('u0:3',positive=True); th=sp.symbols('theta',positive=True)
    cdf=sp.exp(-sum((-sp.log(z))**th for z in u)**(1/th))
    expr=sp.diff(cdf,*u)
    ref=sp.lambdify((*u,th),expr,'mpmath',cse=True)
    scores=[sp.lambdify((*u,th),sp.diff(expr,z)/expr,'mpmath',cse=True) for z in u]
    with (OUT/'gumbel_d3_symbolic_expression.txt').open('x') as f:f.write(str(expr))
    grid=P['density_validation']['grid']; results=[]; start=time.time()
    def record_errors(actual,expected,atol,rtol):
        a=np.asarray(actual);e=np.asarray(expected);err=np.abs(a-e)
        rel=np.divide(err,np.abs(e),out=np.zeros_like(err),where=e!=0)
        return dict(max_abs=float(err.max()),max_rel=float(rel.max()),passed=bool(np.all(np.isfinite(a)) and np.all(err<=atol+rtol*np.abs(e))),max_scaled=float(np.max(err/(atol+rtol*np.abs(e)))))
    for theta in P['density_validation']['theta']:
        print('Checking theta',theta,flush=True)
        for d in [2,3]:
            points=np.asarray(list(itertools.product(grid,repeat=d)))
            ut=torch.tensor(points,dtype=torch.float64,requires_grad=True)
            ld=log_density(ut,theta);actual=torch.exp(ld).detach().numpy()
            expected=[];rs=[]
            for pt in points:
                z=[mp.mpf(float(x)) for x in pt];t=mp.mpf(float(theta))
                if d==2:
                    x=[-mp.log(v) for v in z];r=sum(v**t for v in x)**(1/t)
                    val=mp.exp(-r)*mp.fprod(v**(t-1) for v in x)/mp.fprod(z)*(r**(2-2*t)+(t-1)*r**(1-2*t))
                else:
                    val=ref(*z,t);rs.append([float(fn(*z,t)) for fn in scores])
                expected.append(float(val))
            item=dict(D=d,theta=theta,n=len(points),density=record_errors(actual,expected,1e-10,1e-9))
            if d==3:
                score=torch.autograd.grad(ld.sum(),ut)[0].detach().numpy()
                item['score']=record_errors(score,rs,1e-8,2e-8)
            results.append(item)
            print(item,flush=True)
    means=[]
    theta=10/7
    for seed in range(31000,31008):
        points=qmc.Sobol(3,scramble=True,seed=seed).random_base2(17)
        values=[]
        for v in np.array_split(points,16):
            r=-np.log1p(-v[:,0]);q=np.sqrt(v[:,1])
            w=np.stack([1-q,q*(1-v[:,2]),q*v[:,2]],axis=1)
            y=r[:,None]**theta*w
            logu=-y**(1/theta);uu=np.exp(logu)
            logjac=np.sum(logu-math.log(theta)+(1/theta-1)*np.log(y),axis=1)+2*theta*np.log(r)+math.log(theta)+(theta-1)*np.log(r)-math.log(2)+r
            ld=log_density(torch.tensor(uu,dtype=torch.float64),theta).numpy()
            values.extend(np.exp(ld+logjac).tolist())
        means.append(float(np.mean(values)))
    mean=float(np.mean(means));se=float(np.std(means,ddof=1)/np.sqrt(8))
    norm=dict(scramble_means=means,mean=mean,standard_error=se,abs_error=abs(mean-1),passed=abs(mean-1)<=max(.002,6*se) and se<=.002)
    passed=all(x['density']['passed'] and x.get('score',{'passed':True})['passed'] for x in results) and norm['passed']
    report=dict(passed=passed,grid_results=results,normalization=norm,elapsed_seconds=time.time()-start,tolerances=P['density_validation'],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'density_validation.json').open('x') as f:json.dump(report,f,indent=2)
    print('DENSITY VALIDATION',passed,norm,flush=True)
    sys.exit(0 if passed else 2)
