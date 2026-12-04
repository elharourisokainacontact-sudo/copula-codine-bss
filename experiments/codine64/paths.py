from pathlib import Path
import json
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from repo_bootstrap import REPO_ROOT
_HERE = Path(__file__).resolve().parent
_CONFIG = json.loads((_HERE / "path_map.json").read_text(encoding="utf-8"))

def project_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    name = str(value).replace("\\", "/")
    if name.startswith("@repo/"):
        return REPO_ROOT / name[6:]
    if name in _CONFIG["exact"]:
        return REPO_ROOT / _CONFIG["exact"][name]
    for old, new in _CONFIG["prefixes"].items():
        if name == old or name.startswith(old + "/"):
            return REPO_ROOT / (new + name[len(old):])
    return REPO_ROOT / name

def resolve_records(value):
    if isinstance(value, dict):
        return {k: resolve_records(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_records(v) for v in value]
    if isinstance(value, str) and value.startswith("@repo/"):
        return str(project_path(value))
    return value

import importlib.util
_legacy_name = "run_copula_codine_main_experiments"
if _legacy_name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_legacy_name, REPO_ROOT / "src/run_copula_codine_main_experiments.py")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_legacy_name] = _module
    _spec.loader.exec_module(_module)
