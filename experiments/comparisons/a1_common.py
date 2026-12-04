from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A1_DIR = Path(__file__).resolve().parent
ROOT = REPO_ROOT
for p in (str(ROOT), str(A1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bss_metrics import METRIC_VERSION, evaluate_sources, metric_fields  
from experience_2.benchmark_utils import amari_error                     

N_SAMPLES = 4000
SEEDS = (0, 1, 2, 3, 4)
COND_MAX = 15.0
EXP2_THETA = 0.90
EXP5_TAU = 0.30
EXP5_FAMILIES = ("gaussian", "amh", "gumbel")
EXP5_PROFILES = ("laplace_tanh", "student_bpsk", "uniform_saw", "logistic_bimodal")
EXP3_SIZES = (1000, 2000, 5000, 7000)
EXP4_RATIOS = (0.0, 0.4, 0.8, 0.95, 1.0)
EXP4_ENDPOINT_EPS = 1e-3            

BASELINE = {
    1: ROOT / 'artifacts/metrics/revision_20260917/experience_1/outputs/exp1_independent_runs.csv',
    3: ROOT / 'artifacts/metrics/revision_20260917/experience_3/outputs/exp3_scalability_runs.csv',
    4: ROOT / 'artifacts/metrics/revision_20260917/experience_5/outputs/exp5_theta_sensitivity_runs.csv',
    2: ROOT / 'artifacts/metrics/revision_20260917/experience_2/outputs/exp2_dependent_runs.csv',
    5: ROOT / 'artifacts/metrics/revision_20260917/experience_6/outputs/exp6_multi_copula_runs.csv',
}


METHODS = {'ccca_known': 'CCCA 2024 (known theta)', 'corinfomax': 'CorInfoMax 2023 (antisparse domain prior)', 'ecopica': 'ECOPICA 2024 (empirical-copula independence)'}


METHODS_EXP1 = {'ccca_known': 'CCCA 2024 (independence copula)', 'corinfomax': METHODS['corinfomax'], 'ecopica': METHODS['ecopica']}


DEFAULT_METHODS = {1: ['ecopica', 'corinfomax', 'ccca_known'], 2: ['ecopica', 'corinfomax', 'ccca_known'], 3: ['ccca_known'], 4: ['ccca_known'], 5: ['ecopica', 'corinfomax', 'ccca_known']}


def method_label(experiment: int, key: str) -> str:
    return METHODS_EXP1[key] if experiment == 1 else METHODS[key]


def available_methods(experiment: int) -> list[str]:
    extra = []
    return DEFAULT_METHODS[experiment] + extra


def cases(experiment: int, development: bool = False) -> list[dict]:
    n = 256 if development else N_SAMPLES
    seeds = (0,) if development else SEEDS
    if experiment == 1:
        return [dict(experiment=1, family="independence", profile="laplace_tanh", seed=s, N=n) for s in seeds]
    if experiment == 2:
        return [dict(experiment=2, family="fgm", profile="laplace_tanh", seed=s, N=n) for s in seeds]
    if experiment == 3:
        sizes = (256,) if development else EXP3_SIZES
        return [dict(experiment=3, family="fgm", profile="laplace_tanh", seed=s, N=m)
                for m in sizes for s in seeds]
    if experiment == 4:
        ratios = (0.0, 1.0) if development else EXP4_RATIOS
        return [dict(experiment=4, family="fgm", profile="laplace_tanh", seed=s, N=n, ratio=r)
                for r in ratios for s in seeds]
    if experiment == 5:
        fams = ("gumbel",) if development else EXP5_FAMILIES
        profs = ("laplace_tanh",) if development else EXP5_PROFILES
        return [dict(experiment=5, family=f, profile=p, seed=s, N=n)
                for f in fams for p in profs for s in seeds]
    raise ValueError(experiment)


def case_id(case: dict) -> str:
    cid = f"exp{case['experiment']}_{case['family']}_{case['profile']}_seed{case['seed']}_N{case['N']}"
    if case["experiment"] == 4:
        cid += f"_ratio{case['ratio']:.2f}"
    return cid


def exp4_theta(ratio: float) -> float:
    effective = (1.0 - EXP4_ENDPOINT_EPS) if ratio >= 1.0 else ratio
    return float(effective * 1.0)


def _standardize_columns(x_raw: np.ndarray, a_true: np.ndarray):
    from experience_2.benchmark_utils import standardize_with_params
    cols, sds = [], []
    for j in range(x_raw.shape[1]):
        xj, _, sdj = standardize_with_params(x_raw[:, j])
        cols.append(xj)
        sds.append(sdj)
    x = np.column_stack(cols).astype(np.float64)
    a_eff = (np.diag([1.0 / sd for sd in sds]) @ a_true).astype(np.float64)
    return x, a_eff


def make_scenario(case: dict) -> dict:
    rng = np.random.default_rng(case["seed"])
    if case["experiment"] == 1:
        from experience_2.benchmark_utils import build_base_sources, make_dense_mixing_matrix
        s = build_base_sources(case["N"], 2, rng)          
        a_true = make_dense_mixing_matrix(2, rng, cond_max=COND_MAX)
        param = 0.0
    elif case["experiment"] == 4:
        from experience_5.benchmark_utils import build_dependent_sources, make_dense_mixing_matrix
        param = exp4_theta(case["ratio"])
        s = build_dependent_sources(case["N"], 2, rng, copula_theta=param)
        a_true = make_dense_mixing_matrix(2, rng, cond_max=COND_MAX)
    elif case["experiment"] in (2, 3):
        from experience_2.benchmark_utils import build_dependent_sources, make_dense_mixing_matrix
        s = build_dependent_sources(case["N"], 2, rng, copula_theta=EXP2_THETA)
        a_true = make_dense_mixing_matrix(2, rng, cond_max=COND_MAX)
        param = EXP2_THETA
    else:
        from experience_6.benchmark_utils import build_dependent_sources, make_dense_mixing_matrix
        s, meta = build_dependent_sources(case["N"], case["profile"], rng,
                                          copula_family=case["family"], copula_param=None,
                                          copula_kendall_tau=EXP5_TAU)
        a_true = make_dense_mixing_matrix(2, rng, cond_max=COND_MAX)
        param = float(meta["param"])
    x, a_eff = _standardize_columns((s @ a_true.T).astype(np.float64), a_true)
    return dict(S=s.astype(np.float64), X=x, A_eff=a_eff, A_true=a_true, param=param)


def verify_pairing(case: dict, scenario: dict) -> dict:
    path = BASELINE[case["experiment"]]
    published_sizes = EXP3_SIZES if case["experiment"] == 3 else (N_SAMPLES,)
    if not path.exists() or case["N"] not in published_sizes:
        return dict(status="not_checked", reason="baseline file missing or development size")
    df = pd.read_csv(path)
    m = df[df["seed"] == case["seed"]]
    if case["experiment"] == 3:
        m = m[m["N_samples"] == case["N"]]
    if case["experiment"] == 4:
        m = m[np.isclose(m["theta_ratio_requested"], case["ratio"])]
    if case["experiment"] == 5:
        fam_col = "source_copula_family" if "source_copula_family" in m else "model_copula_family"
        m = m[m[fam_col] == case["family"]]
        if "source_profile" in m:
            m = m[m["source_profile"] == case["profile"]]
    checked, max_s, max_a, missing = 0, 0.0, 0.0, 0
    for _, row in m.iterrows():
        art = ROOT / str(row["meta.evaluation_artifact"]).replace("\\", "/")
        if not art.exists():
            missing += 1
            continue
        with np.load(art) as d:
            max_s = max(max_s, float(np.max(np.abs(d["S"] - scenario["S"]))))
            if str(row.get("preprocess", "")) == "standardized":
                max_a = max(max_a, float(np.max(np.abs(d["A"] - scenario["A_eff"]))))
        checked += 1
    ok = checked > 0 and max_s <= 1e-13 and max_a <= 2e-12
    return dict(status="ok" if ok else ("no_artifact" if checked == 0 else "MISMATCH"),
                rows_checked=checked, artifacts_missing=missing,
                max_abs_diff_S=max_s, max_abs_diff_A=max_a)


def whiten(x: np.ndarray, a_eff: np.ndarray):
    from experience_2.benchmark_utils import whiten_observations_np
    xw, aw, w, _ = whiten_observations_np(x, a_eff)
    return xw, aw, w


def evaluate(name: str, y: np.ndarray, w: np.ndarray, s: np.ndarray, a: np.ndarray) -> dict:
    met = evaluate_sources(y, s)
    perm = met["perm"]
    row = {"Method": name, "SNR(dB)": met["mean_snr_db"], "|r|": met["mean_abs_corr"],
           "MSE": met["mean_mse"], "Amari": amari_error(w[np.array(perm), :], a),
           "perm": json.dumps(list(perm))}
    row.update(metric_fields(met))

    row["max_identity_gap"] = max(abs(p["mse"] - p["mse_identity"]) for p in met["per_source"])
    return row


def rank_copula_fgm(y: np.ndarray, s: np.ndarray) -> dict:
    from audit_metrics.evaluate_rank_copula import assess
    rec, _, _ = assess(y, s)
    return {"DC_aligned": rec["copula_ISE"], "tau_aligned": rec["kendall_tau"],
            "abs_tau_error": rec["abs_tau_error"], "DC_raw": rec["raw_copula_ISE"],
            "tau_raw": rec["raw_kendall_tau"], "signs": rec["signs"]}


def output_dir(case: dict) -> Path:
    d = A1_DIR / "outputs" / f"exp{case['experiment']}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def oracle_rotation_snr(x: np.ndarray, s: np.ndarray, grid: int=721) -> float:
    xc = x - x.mean(0, keepdims=True)
    (evals, evecs) = np.linalg.eigh(np.cov(xc, rowvar=False))
    w = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    (best_mse, best_snr) = (np.inf, np.nan)
    for p in np.linspace(0.0, np.pi / 2, grid, endpoint=False):
        r = np.array([[np.cos(p), -np.sin(p)], [np.sin(p), np.cos(p)]])
        m = evaluate_sources(xc @ (r @ w).T, s)
        if m['mean_mse'] < best_mse:
            (best_mse, best_snr) = (m['mean_mse'], m['mean_snr_db'])
    return float(best_snr)
