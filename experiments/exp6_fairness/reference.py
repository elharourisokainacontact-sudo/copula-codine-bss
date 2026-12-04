import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

from common import *
import argparse

if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument('--block',type=int,required=True);a=p.parse_args()
    wait_ac(f'block{a.block}');env0=environment()
    c=torch.ones((512,512),device='cpu');g=torch.ones((512,512),device='cuda');cc=c@c;gg=g@g;torch.cuda.synchronize()
    t0=time.perf_counter()
    for _ in range(20):cc=c@c
    t_cpu=time.perf_counter()-t0
    t1=time.perf_counter()
    for _ in range(100):gg=g@g
    torch.cuda.synchronize();t_gpu=time.perf_counter()-t1
    dump(OUT/'blocks'/f'block_{a.block:04}.json',dict(block=a.block,cpu_s=t_cpu,gpu_s=t_gpu,total_s=t_cpu+t_gpu,environment_start=env0,environment_end=environment(),script_sha256=sha(__file__)))
    print('Reference',a.block,t_cpu+t_gpu,flush=True)
