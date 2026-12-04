
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


from .anica_method import run_anica
from .copula_dv_method import run_copula_dv
from .ddica_method import run_ddica
from .dv_ica_method import run_dv_ica
from .fastica_method import run_fastica
from .gb_ica_method import run_gb_ica
from .jade_method import run_jade
from .keziou_method import run_keziou
from .radical_method import run_radical
from .standard_dv_method import run_standard_dv

METHOD_REGISTRY = {
    "anica": run_anica,
    "anica_linear": run_anica,
    "an_linear": run_anica,
    "copula_dv": run_copula_dv,
    "ddica": run_ddica,
    "dv_ica": run_dv_ica,
    "fenchel_ica": run_dv_ica,
    "fastica": run_fastica,
    "gb_ica": run_gb_ica,
    "jade": run_jade,
    "keziou": run_keziou,
    "keziou_2014": run_keziou,
    "radical": run_radical,
    "standard_dv": run_standard_dv,
}


def normalize_method_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def get_method(name: str):
    key = normalize_method_name(name)
    if key not in METHOD_REGISTRY:
        available = ", ".join(sorted(METHOD_REGISTRY))
        raise KeyError(f"Unknown method '{name}'. Available methods: {available}")
    return METHOD_REGISTRY[key]


__all__ = [
    "METHOD_REGISTRY",
    "get_method",
    "normalize_method_name",
    "run_anica",
    "run_copula_dv",
    "run_ddica",
    "run_dv_ica",
    "run_fastica",
    "run_gb_ica",
    "run_jade",
    "run_keziou",
    "run_radical",
    "run_standard_dv",
]
