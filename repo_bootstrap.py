import os
import sys
import types
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for folder in ["src", "comparators", "experiments/comparisons", "experiments/scaling"]:
    value = str(REPO_ROOT / folder)
    if value not in sys.path:
        sys.path.append(value)
aliases = {
    "experience_0": ["experiments/exp0"], "experience_1": ["experiments/exp1"],
    "experience_2": ["experiments/exp2"], "experience_3": ["experiments/exp3"],
    "experience_4": ["experiments/exp6"], "experience_5": ["experiments/exp4"],
    "experience_6": ["experiments/exp5"],
    "audit_metrics": ["analysis", "experiments/exp7"],
}
for name, folders in aliases.items():
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [str(REPO_ROOT / folder) for folder in folders]
        sys.modules[name] = module
