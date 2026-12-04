from pathlib import Path
from paths import REPO_ROOT, project_path, resolve_records
import os, sys, json, hashlib, importlib.util
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
ROOT = Path(__file__).resolve().parent
SUBMISSION = REPO_ROOT
PROJECT = REPO_ROOT
sys.path.insert(0, str(PROJECT))
REV = project_path('artifacts/metrics/revision_20260917')

def digest(path):
    return hashlib.sha256(project_path(path).read_bytes()).hexdigest()

def array_digest(a):
    import numpy as np
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.shape).encode() + a.dtype.str.encode() + a.tobytes()).hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if hasattr(x, 'tolist'): return x.tolist()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=convert) + '\n', encoding='utf-8')
    temporary.replace(path)

def load_module(precision):
    path = ROOT / ('solver_float64.py' if precision == 64 else 'source_snapshot/copula_codine_bss_demo.py')
    name = 'codine_precision_' + str(precision)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def manifest():
    return resolve_records(json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8')))

def verify_protected():
    old = json.loads((ROOT / 'release_checksums.json').read_text(encoding='utf-8'))
    changed = [p for p, h in old.items() if digest(p) != h]
    if changed: raise RuntimeError('MISMATCH protected files: ' + repr(changed))
    return len(old)
