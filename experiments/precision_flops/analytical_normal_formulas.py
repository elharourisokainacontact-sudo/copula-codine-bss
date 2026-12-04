
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from analytical_formulas import formulas as dispatch_formulas

def formulas(method,n=4000,block_size=2048):
    f=dispatch_formulas(method,n,block_size)
    if method=='ccca':
        f['arithmetic_per_update']['target_density_score']-=2*n
        f['total_per_update']-=2*n
        f['ordinary_prod_backward']='zero-free result/input path; every update verified in ordinary traces'
    return f
