import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import os,sys,json,hashlib,time,subprocess,ctypes,platform,gc
from pathlib import Path
OUT=Path(__file__).resolve().parent; WORK=OUT.parent; ROOT=REPO_ROOT
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ['MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCH_HOME','TORCHINDUCTOR_CACHE_DIR']:
    os.environ.setdefault(k,str(OUT/'cache'/k))
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OUT/'sources'))
import numpy as np
import torch
torch.set_num_threads(6)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
P=json.loads((OUT/'protocol_frozen.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(OUT/'protocol_frozen.json')==(OUT/'protocol_frozen.sha256').read_text().split()[0]
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=2,ensure_ascii=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))
def npz(p,**x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez_compressed(f,**x)
def power():
    class Status(ctypes.Structure):
        _fields_=[('ACLineStatus',ctypes.c_ubyte),('BatteryFlag',ctypes.c_ubyte),('BatteryLifePercent',ctypes.c_ubyte),('SystemStatusFlag',ctypes.c_ubyte),('BatteryLifeTime',ctypes.c_ulong),('BatteryFullLifeTime',ctypes.c_ulong)]
    s=Status();ok=ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return {'ok':bool(ok),'AC':int(s.ACLineStatus) if ok else None,'battery_percent':int(s.BatteryLifePercent) if ok else None}
def command(args):
    r=subprocess.run(args,capture_output=True,text=True,creationflags=0x08000000)
    return dict(returncode=r.returncode,stdout=r.stdout.strip(),stderr=r.stderr.strip())
def environment():
    locked=None
    try:
        user=ctypes.windll.user32;user.OpenInputDesktop.restype=ctypes.c_void_p
        handle=user.OpenInputDesktop(0,False,0x0100)
        if handle:
            user.SwitchDesktop.argtypes=[ctypes.c_void_p];user.CloseDesktop.argtypes=[ctypes.c_void_p]
            locked=not bool(user.SwitchDesktop(handle));user.CloseDesktop(handle)
    except Exception:pass
    return dict(utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),pid=os.getpid(),power=power(),power_plan=command(['powercfg','/getactivescheme']),locked=locked,gpu=command(['nvidia-smi','--query-gpu=name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used','--format=csv']),python=sys.version,numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),threads=torch.get_num_threads())
def wait_ac(tag):
    i=0
    while power()['AC']!=1:
        dump(OUT/'environment'/f'{tag}_wait_{i:05}.json',environment());i+=1;time.sleep(30)
def warm():
    a=torch.ones((256,256),device='cuda');b=a@a;torch.cuda.synchronize();del a,b;gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
