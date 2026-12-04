
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from repo_bootstrap import REPO_ROOT
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))

import a8_env as E
import math,itertools
import numpy as np
import torch
import mpmath as mp
from scipy.special import roots_laguerre,roots_legendre,logsumexp
from scipy.stats import t as student_t,chi2
from gumbel_density_nd import log_density
from methods_a1.copulas_torch import log_density as bivariate_log_density
from copula_target_samplers import sample_target_copula
PLAN=E.read(E.HERE/"validation_plan.json")
torch.set_num_threads(6)

class ValidationFailure(AssertionError):
    def __init__(self,message,details):
        super().__init__(message)
        self.details=details
def require(condition,message,details):
    if not bool(condition):
        raise ValidationFailure(message,details)
def evaluate_log(u):
    raise RuntimeError("Pass theta explicitly")
def log_values(u,theta):
    parts=[]
    with torch.no_grad():
        for start in range(0,len(u),65536):
            parts.append(log_density(torch.tensor(u[start:start+65536],dtype=torch.float64),theta).numpy())
    return np.concatenate(parts)
def cdf_mp(u,theta):
    if any(v<=0 for v in u):
        return mp.mpf("0")
    t=mp.mpf(str(theta))
    return mp.exp(-mp.fsum([(-mp.log(v))**t for v in u])**(1/t))
def t1():
    p=PLAN["T1"]
    u=np.random.default_rng(p["seed"]).uniform(0.,1.,(p["n_points"],2))
    a=torch.tensor(u,dtype=torch.float64)
    result={"test":"T1","n_points":len(u),"seed":p["seed"],"quantity":"log-density","absolute_tolerance":p["absolute_tolerance"],"cases":[]}
    for theta in p["thetas"]:
        with torch.no_grad():
            actual=log_density(a,theta)
            expected=bivariate_log_density(a,"gumbel",theta)
            diff=(actual-expected).abs()
            row={"theta":theta,"max_absolute_error":float(diff.max()),
                "mean_absolute_error":float(diff.mean()),
                "max_absolute_density_error_informative":float((actual.exp()-expected.exp()).abs().max())}
        result["cases"].append(row)
        require(row["max_absolute_error"]<=p["absolute_tolerance"],"T1 absolute log-density mismatch",result)
    return result
def t2():
    p=PLAN["T2"]
    mp.mp.dps=p["mp_dps"]
    rng=np.random.default_rng(p["seed"])
    result={"test":"T2","relative_tolerance":p["max_final_relative_error"],"steps":p["steps"],"mp_dps":mp.mp.dps,"cases":[]}
    for d in p["dimensions"]:
        points=rng.uniform(*p["point_range"],size=(p["points_per_dimension"],d))
        vertices=list(itertools.product((-1,1),repeat=d))
        for theta in p["thetas"]:
            analytic=np.exp(log_values(points,theta))
            errors=[]
            point_errors=[]
            for h0 in p["steps"]:
                h=mp.mpf(str(h0))
                err=[]
                for i,point in enumerate(points):
                    point=[mp.mpf(str(v)) for v in point]
                    value=mp.fsum([math.prod(sign)*cdf_mp([x+h*s for x,s in zip(point,sign)],theta) for sign in vertices])/(2*h)**d
                    err.append(float(abs(value-mp.mpf(float(analytic[i])))/abs(value)))
                errors.append(max(err))
                point_errors.append(err)
            row={"d":d,"theta":theta,"max_relative_errors":errors,
                 "point_relative_errors":point_errors,"points":points.tolist(),
                 "strictly_decreasing":all(b<a for a,b in zip(errors,errors[1:]))}
            result["cases"].append(row)
            require(row["strictly_decreasing"],"T2 errors do not strictly decrease",result)
            require(errors[-1]<=p["max_final_relative_error"],"T2 final finite-difference mismatch",result)
    return result
def transformed_points(r,w,theta):
    alpha=1/theta
    logx=theta*np.log(r)[:,None]+np.log(w)
    z=r[:,None]*w**alpha
    u=np.exp(-z)
    logjac=(len(w[0])*math.log(alpha)+(alpha-1)*logx.sum(1)-z.sum(1)
            +(theta*len(w[0])-1)*np.log(r)+math.log(theta))
    return u,logjac
def tensor_integral(d,theta,order):
    r,wr=roots_laguerre(order)
    v,wv=roots_legendre(order)
    v=(v+1)/2
    wv=wv/2
    grid=np.meshgrid(r,*([v]*(d-1)),indexing="ij")
    wg=np.meshgrid(wr,*([wv]*(d-1)),indexing="ij")
    rr=grid[0].ravel()
    remaining=np.ones(len(rr))
    cols=[]
    logstick=np.zeros(len(rr))
    for j in range(d-1):
        z=grid[j+1].ravel()
        cols.append(remaining*z)
        remaining=remaining*(1-z)
        logstick+=(d-2-j)*np.log1p(-z)
    cols.append(remaining)
    ww=np.column_stack(cols)
    u,jac=transformed_points(rr,ww,theta)
    logweights=sum(np.log(w.ravel()) for w in wg)
    total=log_values(u,theta)+jac+logstick+rr+logweights
    return float(np.exp(logsumexp(total)))
def t3():
    p=PLAN["T3"]
    result={"test":"T3","absolute_tolerance":p["absolute_tolerance"],"quadrature":[]}
    for d in p["quadrature_dimensions"]:
        for theta in p["thetas"]:
            vals=[tensor_integral(d,theta,n) for n in p["tensor_orders"]]
            row={"d":d,"theta":theta,"orders":p["tensor_orders"],"integrals":vals,
                "absolute_error":abs(vals[-1]-1),"successive_order_difference":abs(vals[1]-vals[0])}
            result["quadrature"].append(row)
            require(row["absolute_error"]<=p["absolute_tolerance"] and row["successive_order_difference"]<=p["successive_order_tolerance"],"T3 tensor normalization failed",result)
    rng=np.random.default_rng(p["mc_seed"])
    d,theta=p["mc_dimension"],p["mc_theta"]
    batches=[]
    for batch in range(p["mc_batches"]):
        n=p["mc_samples"]//p["mc_batches"]
        r=rng.exponential(size=n)
        w=rng.dirichlet(np.ones(d),size=n)
        u,jac=transformed_points(r,w,theta)
        logweight=log_values(u,theta)+jac+r-math.lgamma(d)
        batches.append(float(np.exp(logsumexp(logweight)-math.log(n))))
    estimate=float(np.mean(batches))
    se=float(np.std(batches,ddof=1)/math.sqrt(len(batches)))
    half=float(student_t.ppf((1+p["mc_confidence"])/2,len(batches)-1)*se)
    result["monte_carlo"]={"d":d,"theta":theta,"samples":p["mc_samples"],"batches":len(batches),
        "proposal":p["mc_proposal"],"seed":p["mc_seed"],"estimate":estimate,"standard_error":se,
        "confidence":p["mc_confidence"],"df":len(batches)-1,"interval":[estimate-half,estimate+half],
        "halfwidth":half,"max_halfwidth":p["mc_max_halfwidth"],"batch_means":batches}
    require(estimate-half<=1<=estimate+half and half<=p["mc_max_halfwidth"],"T3 Monte Carlo normalization failed",result)
    return result
def cell_integral(lower,upper,theta,order):
    node,weight=roots_legendre(order)
    coords=[(a+b)/2+(b-a)*node/2 for a,b in zip(lower,upper)]
    weights=[weight*(b-a)/2 for a,b in zip(lower,upper)]
    grid=np.meshgrid(*coords,indexing="ij")
    wg=np.meshgrid(*weights,indexing="ij")
    points=np.column_stack([g.ravel() for g in grid])
    return float(np.exp(logsumexp(log_values(points,theta)+sum(np.log(w.ravel()) for w in wg))))
def cell_cdf(lower,upper,theta):
    mp.mp.dps=90
    total=[]
    for bits in itertools.product((0,1),repeat=len(lower)):
        v=[mp.mpf(str(upper[j] if bit else lower[j])) for j,bit in enumerate(bits)]
        total.append((-1)**(len(lower)-sum(bits))*cdf_mp(v,theta))
    return float(mp.fsum(total))
def t4():
    p=PLAN["T4"]
    sample,meta=sample_target_copula(size=p["n_samples"],n_src=p["dimension"],family="gumbel",param=p["theta"],seed=p["seed"])
    edges=p["edges"]
    result={"test":"T4","probability_tolerance":p["probability_tolerance"],"alpha":p["alpha"],
        "n_samples":len(sample),"seed":p["seed"],"sampler_metadata":meta,"cells":[]}
    observed=[]
    expected=[]
    for bits in itertools.product((0,1),repeat=3):
        lo=np.array([edges[b] for b in bits])
        hi=np.array([edges[b+1] for b in bits])
        prob=[cell_integral(lo,hi,p["theta"],order) for order in p["quadrature_orders"]]
        exact=cell_cdf(lo,hi,p["theta"])
        count=int(np.all((sample>=lo)&(sample<hi),axis=1).sum())
        row={"lower":lo.tolist(),"upper":hi.tolist(),"probabilities":prob,"cdf_probability":exact,"observed":count}
        result["cells"].append(row)
        require(abs(prob[0]-prob[1])<=p["probability_tolerance"] and abs(prob[-1]-exact)<=p["probability_tolerance"],"T4 cell integration mismatch",result)
        observed.append(count)
        expected.append(prob[-1]*len(sample))
    observed.append(len(sample)-sum(observed))
    expected.append(len(sample)-sum(expected))
    stat=float(np.sum((np.array(observed)-expected)**2/np.array(expected)))
    probability=float(chi2.sf(stat,p["df"]))
    result.update(chi_square=stat,df=p["df"],p_value=probability,observed=observed,expected=expected,min_expected=min(expected))
    require(min(expected)>=p["min_expected_count"] and probability>=p["alpha"],"T4 sampler compatibility rejected",result)
    return result
def b2():
    from ccca_blocked_nd import loss_gradient
    from methodes.ccca_paper import kernel_coordinates,objective
    from experience_4.run_exp4_gumbel_tau_dimensionality import make_scenario
    p=PLAN["B2"]
    result={"test":"B2","N":p["N"],"theta":p["theta"],"relative_tolerance":p["relative_tolerance"],"cases":[]}
    for d in p["dimensions"]:
        _,x,_,_=make_scenario(d,p["seed"],n_samples=p["N"],kendall_tau=1-1/p["theta"])
        xt=torch.tensor(x,dtype=torch.float64)
        matrices=[np.eye(d),np.eye(d)+.05*np.random.default_rng(8106+d).normal(size=(d,d))]
        for which,matrix in zip(p["separators"],matrices):
            b=torch.tensor(matrix,dtype=torch.float64,requires_grad=True)
            u,_,H=kernel_coordinates(xt,b,orientation="cdf")
            delta=(u[:,None,:]-u[None,:,:])/H
            logk=-.5*delta.square().sum(2)
            dense=(torch.logsumexp(logk,dim=1)-math.log(len(x))-d/2*math.log(2*math.pi)-H.log().sum()-log_density(u.clamp(1e-12,1-1e-12),p["theta"])).mean()
            gradient,=torch.autograd.grad(dense,b)
            if d==2:
                original,_,_=objective(xt,b,"gumbel",p["theta"],orientation="cdf")
                oldgrad,=torch.autograd.grad(original,b)
                errv=abs(float(original)-float(dense))/abs(float(original))
                errg=float(torch.linalg.norm(oldgrad-gradient)/torch.linalg.norm(oldgrad))
                row={"d":d,"separator":which,"reference":"original bivariate objective","relative_value_error":errv,"relative_gradient_error":errg}
                result["cases"].append(row)
                require(errv<=p["relative_tolerance"] and errg<=p["relative_tolerance"],"B2 original bivariate mismatch",result)
            for block in p["block_sizes"]:
                value,grad=loss_gradient(xt,b.detach(),p["theta"],block_size=block)
                errv=abs(float(value)-float(dense))/abs(float(dense))
                errg=float(torch.linalg.norm(grad-gradient)/torch.linalg.norm(gradient))
                row={"d":d,"separator":which,"block_size":block,"reference":"dense autodiff",
                    "dense_value":float(dense),"blocked_value":float(value),"dense_gradient_norm":float(torch.linalg.norm(gradient)),
                    "relative_value_error":errv,"relative_gradient_error":errg}
                result["cases"].append(row)
                require(errv<=p["relative_tolerance"] and errg<=p["relative_tolerance"],"B2 blocked loss/gradient mismatch",result)
    return result
