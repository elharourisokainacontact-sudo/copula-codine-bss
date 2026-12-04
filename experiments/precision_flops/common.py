
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import os, sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
ARTICLE = REPO_ROOT
ROOT = REPO_ROOT
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE/'cache')
os.environ['TEMP'] = str(HERE/'tmp')
os.environ['TMP'] = str(HERE/'tmp')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '6'
for p in (ROOT, REPO_ROOT/'experiments/comparisons', REPO_ROOT/'experiments/scaling'):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import json, hashlib, csv, datetime, platform, subprocess
import numpy as np

def output_path(path):
    p = Path(path).resolve()
    if not p.is_relative_to(HERE): raise ValueError('Write outside A7: '+str(p))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def save_json(path, value):
    with output_path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if isinstance(o,np.generic) else str(o))

def save_npz(path, **arrays):
    with output_path(path).open('xb') as f: np.savez_compressed(f, **arrays)

def save_csv(path, rows):
    rows=list(rows)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with output_path(path).open('x', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def array_info(a):
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())

def configure_torch():
    import torch
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    return torch

def environment():
    import scipy, psutil
    torch=configure_torch()
    return dict(timestamp=datetime.datetime.now().astimezone().isoformat(),python=sys.version,
        executable=sys.executable,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
        torch=torch.__version__,cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        gpu_bytes=torch.cuda.get_device_properties(0).total_memory,torch_threads=torch.get_num_threads(),
        tf32=torch.backends.cuda.matmul.allow_tf32,ram_bytes=psutil.virtual_memory().total,
        nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True).strip())

def case(n,seed):
    return dict(experiment=2 if n==4000 else 3, family='fgm',profile='laplace_tanh',seed=seed,N=n)

def archive(n,seed):
    import a1_common as C
    c=case(n,seed)
    return REPO_ROOT/'experiments/comparisons'/'outputs'/f"exp{c['experiment']}"/'ccca_known'/(C.case_id(c)+'.npz')

def input_path(n,seed): return HERE/'inputs'/f'N{n}_seed{seed}.npz'

def load_input(n,seed):
    with np.load(input_path(n,seed)) as z: return {k:z[k] for k in z.files}

def differences(a,b):
    return dict(identical=bool(np.array_equal(a,b)),max_abs_difference=float(np.max(np.abs(a-b))),
                left=array_info(a),right=array_info(b))

