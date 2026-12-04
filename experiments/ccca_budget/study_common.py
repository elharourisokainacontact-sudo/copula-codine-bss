
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ARTICLE = REPO_ROOT
ROOT = REPO_ROOT
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for name in ('NUMBA_CACHE_DIR', 'MPLCONFIGDIR', 'TEMP', 'TMP'):
    folder = HERE / 'cache' / name.lower()
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(folder)
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '6'
sys.path.extend([str(ROOT), str(REPO_ROOT / 'experiments/comparisons')])
import json, csv, hashlib
import numpy as np

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))

def save_csv(p, rows):
    rows = list(rows); p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)

def archive(n, seed):
    exp = 2 if n == 4000 else 3
    return REPO_ROOT/'experiments/comparisons'/'outputs'/f'exp{exp}'/'ccca_known'/f'exp{exp}_fgm_laplace_tanh_seed{seed}_N{n}.npz'

def configure():
    import torch
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch

def load_input(n, seed):
    with np.load(HERE/'inputs'/f'N{n}_seed{seed}.npz') as z:
        return {k:z[k] for k in z.files}
