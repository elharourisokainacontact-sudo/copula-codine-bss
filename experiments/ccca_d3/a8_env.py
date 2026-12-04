from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=REPO_ROOT
OUT=HERE/"outputs"
OUT.mkdir(exist_ok=True)
sys.dont_write_bytecode=True
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["PYTHONIOENCODING"]="utf-8"
for key,sub in (("MPLCONFIGDIR","cache/matplotlib"),("NUMBA_CACHE_DIR","cache/numba"),("TEMP","tmp"),("TMP","tmp")):
    p=HERE/sub
    p.mkdir(parents=True,exist_ok=True)
    os.environ[key]=str(p)
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="6"
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(REPO_ROOT/'experiments/comparisons'))
sys.path.insert(0,str(HERE))
def inside(path):
    if isinstance(path,int) or path is None or os.fsdecode(path).lower() in ("nul",os.devnull.lower()):
        return True
    return Path(os.fsdecode(path)).resolve().is_relative_to(HERE)
def audit(event,args):
    if event=="open":
        path,mode,flags=args
        write=isinstance(mode,str) and any(c in mode for c in "wax+")
        write=write or isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if write and not inside(path):
            raise PermissionError("A8 forbids external writes: "+str(path))
    elif event in ("os.mkdir","os.remove","os.rmdir") and not inside(args[0]):
        raise PermissionError("A8 forbids external mutation")
    elif event in ("os.rename","os.replace") and not all(inside(p) for p in args[:2]):
        raise PermissionError("A8 forbids external moves")
sys.addaudithook(audit)
import json,hashlib
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj,exclusive=False):
    with Path(p).open("x" if exclusive else "w",encoding="utf-8",newline="\n") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))
