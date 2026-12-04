
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    import sys

    ROOT = REPO_ROOT
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from experience_6.benchmark_utils import (
        SOURCE_PROFILE_TO_INDICES,
        build_dependent_sources,
        evaluate_method,
        make_dense_mixing_matrix,
        standardize_with_params,
        summarize_source_dependence,
        whiten_observations_np,
    )
else:
    from .benchmark_utils import (
        SOURCE_PROFILE_TO_INDICES,
        build_dependent_sources,
        evaluate_method,
        make_dense_mixing_matrix,
        standardize_with_params,
        summarize_source_dependence,
        whiten_observations_np,
    )

from bss_metrics import require_consistent_metric_versions, summary_metric_version

from methodes._copula_utils import resolve_copula_parameter
from methodes.copula_dv_method import run_copula_dv
from methodes.keziou_method import run_keziou
from methodes.standard_dv_method import run_standard_dv
from ccca_benchmark_adapter import DEFAULT_CCCA_CONFIG, evaluate_ccca_case

DEFAULT_COPULA_FAMILIES = ("gaussian", "amh", "gumbel")
DEFAULT_SOURCE_PROFILES = tuple(SOURCE_PROFILE_TO_INDICES.keys())
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_N_SAMPLES = 4000
DEFAULT_N_SRC = 2
DEFAULT_COND_MAX = 15.0
DEFAULT_COPULA_KENDALL_TAU = 0.30
DEFAULT_SCENARIO = "dependent_multi_copula_d2"
DEFAULT_INCLUDE_KEZIOU = True
DEFAULT_KEZIOU_METHOD_NAME = "Keziou 2014 (matched copula)"
DEFAULT_KEZIOU_N_SAMPLES = None
DEFAULT_WHITEN_KEZIOU_INPUT = True

DEFAULT_STANDARD_DV_CONFIG = {
    "num_epochs": 1000,
    "lr": 1e-3,
    "batch_size": 1024,
    "hidden_dim": 128,
    "log_every": 200,
    "verbose": False,
}

DEFAULT_COPULA_DV_CONFIG = {
    "num_epochs": 1000,
    "lr": 1e-3,
    "batch_size": 1024,
    "hidden_dim": 128,
    "log_every": 200,
    "verbose": False,
}

DEFAULT_KEZIOU_CONFIG = {
    "num_epochs": 30,
    "learning_rate": 1.0,
    "schedule_power": 0.8,
    "device": "cuda",
    "require_gpu": True,
    "torch_dtype": "float64",
}


def copula_grid_table(
    copula_families: list[str] | tuple[str, ...] = DEFAULT_COPULA_FAMILIES,
    copula_kendall_tau: float = DEFAULT_COPULA_KENDALL_TAU,
    n_src: int = DEFAULT_N_SRC,
) -> pd.DataFrame:
    rows = []
    for family in copula_families:
        param, tau = resolve_copula_parameter(
            family,
            int(n_src),
            kendall_tau=float(copula_kendall_tau),
        )
        rows.append(
            {
                "D": int(n_src),
                "source_copula_family": str(family),
                "source_copula_param": float(param),
                "source_copula_kendall_tau": float(tau),
            }
        )
    return pd.DataFrame(rows)


def average_curve(curves: list[list[float] | np.ndarray]) -> np.ndarray:
    valid = [np.asarray(curve, dtype=np.float64) for curve in curves if curve is not None and len(curve) > 0]
    if not valid:
        return np.array([], dtype=np.float64)
    min_len = min(len(curve) for curve in valid)
    stacked = np.vstack([curve[:min_len] for curve in valid])
    return stacked.mean(axis=0)


def estimate_keziou_internal_gb(n_samples: int, n_src: int = DEFAULT_N_SRC) -> float:
    approx_bytes = 8.0 * float(n_samples) * float(n_samples) * float(2 * n_src + 1)
    return approx_bytes / 1e9


def _even_subsample_indices(n_total: int, n_keep: int) -> np.ndarray:
    n_total = int(n_total)
    n_keep = int(n_keep)
    if n_keep >= n_total:
        return np.arange(n_total, dtype=int)
    if n_keep <= 1:
        raise ValueError("n_keep must be at least 2.")
    return np.linspace(0, n_total - 1, n_keep, dtype=int)


def _keziou_internal_effective_mixing(x_np: np.ndarray, a_np: np.ndarray) -> np.ndarray:
    sig = np.std(np.asarray(x_np, dtype=np.float64), axis=0)
    sig = np.where(sig < 1e-8, 1e-8, sig)
    return (np.diag(1.0 / sig) @ a_np).astype(np.float64)


def make_multi_copula_scenario_d2(
    n_samples: int = DEFAULT_N_SAMPLES,
    source_profile: str = DEFAULT_SOURCE_PROFILES[0],
    seed: int = 0,
    cond_max: float = DEFAULT_COND_MAX,
    copula_family: str = DEFAULT_COPULA_FAMILIES[0],
    copula_param: float | None = None,
    copula_kendall_tau: float = DEFAULT_COPULA_KENDALL_TAU,
) -> dict[str, object]:
    if int(DEFAULT_N_SRC) != 2:
        raise RuntimeError("Experiment 6 is designed for D=2.")

    rng = np.random.default_rng(seed)
    s_np, copula_meta = build_dependent_sources(
        n_samples=int(n_samples),
        source_profile=source_profile,
        rng=rng,
        copula_family=copula_family,
        copula_param=copula_param,
        copula_kendall_tau=float(copula_kendall_tau),
    )
    a_true_np = make_dense_mixing_matrix(DEFAULT_N_SRC, rng, cond_max=cond_max)
    x_raw = (s_np @ a_true_np.T).astype(np.float64)

    x_cols = []
    sds = []
    mus = []
    for j in range(DEFAULT_N_SRC):
        xj, muj, sdj = standardize_with_params(x_raw[:, j])
        x_cols.append(xj)
        mus.append(muj)
        sds.append(sdj)

    x_np = np.column_stack(x_cols).astype(np.float64)
    d_mat = np.diag([1.0 / sd for sd in sds]).astype(np.float64)
    a_eff_np = (d_mat @ a_true_np).astype(np.float64)

    return {
        "S_np": s_np,
        "X_np": x_np,
        "A_true_np": a_true_np,
        "A_eff_np": a_eff_np,
        "mus": np.array(mus, dtype=np.float64),
        "sds": np.array(sds, dtype=np.float64),
        "copula_meta": copula_meta,
    }


def _warmup_methods(
    n_samples: int,
    cond_max: float,
    copula_family: str,
    copula_kendall_tau: float,
) -> None:
    scenario = make_multi_copula_scenario_d2(
        n_samples=min(128, int(n_samples)),
        source_profile=DEFAULT_SOURCE_PROFILES[0],
        seed=123456,
        cond_max=float(cond_max),
        copula_family=copula_family,
        copula_kendall_tau=float(copula_kendall_tau),
    )
    x_dv_np, _, _, _ = whiten_observations_np(scenario["X_np"], scenario["A_eff_np"])
    run_standard_dv(
        x_dv_np,
        scenario["S_np"],
        num_epochs=1,
        batch_size=64,
        hidden_dim=16,
        lr=1e-3,
        verbose=False,
    )
    run_copula_dv(
        x_dv_np,
        scenario["S_np"],
        copula_family=str(scenario["copula_meta"]["family"]),
        copula_param=float(scenario["copula_meta"]["param"]),
        num_epochs=1,
        batch_size=64,
        hidden_dim=16,
        lr=1e-3,
        verbose=False,
    )


def _build_result_row(
    method_name: str,
    source_profile: str,
    source_copula_meta: dict[str, float | str],
    model_copula_family: str,
    model_copula_param: float | None,
    model_copula_kendall_tau: float | None,
    n_samples: int,
    seed: int,
    preprocess: str,
    status: str,
    dependence_summary: dict[str, float],
    method_n_samples: int | None = None,
    estimated_keziou_internal_gb: float | None = None,
    total_elapsed: float | None = None,
    core_elapsed: float | None = None,
    preprocess_elapsed: float | None = None,
    metrics: dict[str, object] | None = None,
    extra_meta: dict[str, object] | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
) -> dict[str, object]:
    row = {
        "Method": method_name,
        "D": int(DEFAULT_N_SRC),
        "N_samples": int(n_samples),
        "method_N_samples": int(n_samples if method_n_samples is None else method_n_samples),
        "seed": int(seed),
        "scenario": DEFAULT_SCENARIO,
        "source_profile": str(source_profile),
        "source_copula_family": str(source_copula_meta["family"]),
        "source_copula_param_name": str(source_copula_meta["param_name"]),
        "source_copula_param": float(source_copula_meta["param"]),
        "source_copula_kendall_tau": float(source_copula_meta["kendall_tau"]),
        "model_copula_family": str(model_copula_family),
        "model_copula_param": np.nan if model_copula_param is None else float(model_copula_param),
        "model_copula_kendall_tau": (
            np.nan if model_copula_kendall_tau is None else float(model_copula_kendall_tau)
        ),
        "preprocess": preprocess,
        "status": status,
        "time_total(s)": np.nan if total_elapsed is None else float(total_elapsed),
        "time_core(s)": np.nan if core_elapsed is None else float(core_elapsed),
        "time_preprocess(s)": np.nan if preprocess_elapsed is None else float(preprocess_elapsed),
        "estimated_keziou_internal_gb": (
            np.nan if estimated_keziou_internal_gb is None else float(estimated_keziou_internal_gb)
        ),
        "error_type": error_type,
        "error_message": error_message,
    }
    row.update(dependence_summary)
    if metrics is not None:
        row.update(metrics)
    else:
        row.update(
            {
                "SNR(dB)": np.nan,
                "|r|": np.nan,
                "MSE": np.nan,
                "Amari": np.nan,
                "perm": None,
            }
        )
    if extra_meta is not None:
        for key, value in extra_meta.items():
            row[f"meta.{key}"] = value
    return row


def run_single_multi_copula_case(
    copula_family: str,
    source_profile: str,
    seed: int,
    n_samples: int = DEFAULT_N_SAMPLES,
    cond_max: float = DEFAULT_COND_MAX,
    copula_kendall_tau: float = DEFAULT_COPULA_KENDALL_TAU,
    standard_dv_config: dict[str, object] | None = None,
    copula_dv_config: dict[str, object] | None = None,
    keziou_config: dict[str, object] | None = None,
    include_ccca: bool = False,
    ccca_config: dict[str, object] | None = None,
    include_standard_dv: bool = True,
    include_copula_dv: bool = True,
    include_keziou: bool = DEFAULT_INCLUDE_KEZIOU,
    keziou_n_samples: int | None = DEFAULT_KEZIOU_N_SAMPLES,
    whiten_keziou_input: bool = DEFAULT_WHITEN_KEZIOU_INPUT,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    scenario = make_multi_copula_scenario_d2(
        n_samples=int(n_samples),
        source_profile=source_profile,
        seed=int(seed),
        cond_max=float(cond_max),
        copula_family=copula_family,
        copula_kendall_tau=float(copula_kendall_tau),
    )

    s_np = scenario["S_np"]
    x_np = scenario["X_np"]
    a_eff_np = scenario["A_eff_np"]
    source_copula_meta = dict(scenario["copula_meta"])
    dependence_summary = summarize_source_dependence(s_np)

    rows: list[dict[str, object]] = []
    curve_payload: dict[str, object] | None = None

    standard_cfg = dict(DEFAULT_STANDARD_DV_CONFIG if standard_dv_config is None else standard_dv_config)
    copula_cfg = dict(DEFAULT_COPULA_DV_CONFIG if copula_dv_config is None else copula_dv_config)
    keziou_cfg = dict(DEFAULT_KEZIOU_CONFIG if keziou_config is None else keziou_config)

    total_t0 = time.perf_counter()
    x_dv_np, a_dv_np, _, _ = whiten_observations_np(x_np, a_eff_np)
    preprocess_elapsed = time.perf_counter() - total_t0

    if include_ccca:
        context=dict(seed=int(seed),scenario=DEFAULT_SCENARIO,source_profile=source_profile,
            source_copula_family=str(source_copula_meta['family']),
            source_copula_param=float(source_copula_meta['param']),
            source_copula_param_name=str(source_copula_meta['param_name']),
            source_copula_kendall_tau=float(source_copula_meta['kendall_tau']),**dependence_summary)
        rows.append(evaluate_ccca_case(x_np,s_np,a_eff_np,copula_family,context,ccca_config))

    if include_standard_dv:
        try:
            standard_run = run_standard_dv(
                x_dv_np,
                s_np,
                **standard_cfg,
            )
            total_elapsed = time.perf_counter() - total_t0
            standard_metrics = evaluate_method(
                "Standard DV",
                standard_run["Y"],
                standard_run["W"],
                s_np,
                a_dv_np,
            )
            rows.append(
                _build_result_row(
                    "Standard DV",
                    source_profile,
                    source_copula_meta,
                    model_copula_family="independence",
                    model_copula_param=None,
                    model_copula_kendall_tau=None,
                    n_samples=n_samples,
                    seed=seed,
                    preprocess="standardized+whitened",
                    status="ok",
                    dependence_summary=dependence_summary,
                    total_elapsed=total_elapsed,
                    core_elapsed=float(standard_run["elapsed"]),
                    preprocess_elapsed=preprocess_elapsed,
                    metrics=standard_metrics,
                    extra_meta=standard_run.get("meta"),
                )
            )
        except Exception as exc:  
            total_elapsed = time.perf_counter() - total_t0
            rows.append(
                _build_result_row(
                    "Standard DV",
                    source_profile,
                    source_copula_meta,
                    model_copula_family="independence",
                    model_copula_param=None,
                    model_copula_kendall_tau=None,
                    n_samples=n_samples,
                    seed=seed,
                    preprocess="standardized+whitened",
                    status="error",
                    dependence_summary=dependence_summary,
                    total_elapsed=total_elapsed,
                    preprocess_elapsed=preprocess_elapsed,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            )

    if include_copula_dv:
        total_t0 = time.perf_counter()
        x_cop_np, a_cop_np, _, _ = whiten_observations_np(x_np, a_eff_np)
        preprocess_elapsed = time.perf_counter() - total_t0
        try:
            copula_run = run_copula_dv(
                x_cop_np,
                s_np,
                copula_family=str(source_copula_meta["family"]),
                copula_param=float(source_copula_meta["param"]),
                **copula_cfg,
            )
            total_elapsed = time.perf_counter() - total_t0
            copula_metrics = evaluate_method(
                "Copula DV",
                copula_run["Y"],
                copula_run["W"],
                s_np,
                a_cop_np,
            )
            rows.append(
                _build_result_row(
                    "Copula DV",
                    source_profile,
                    source_copula_meta,
                    model_copula_family=str(source_copula_meta["family"]),
                    model_copula_param=float(source_copula_meta["param"]),
                    model_copula_kendall_tau=float(source_copula_meta["kendall_tau"]),
                    n_samples=n_samples,
                    seed=seed,
                    preprocess="standardized+whitened",
                    status="ok",
                    dependence_summary=dependence_summary,
                    total_elapsed=total_elapsed,
                    core_elapsed=float(copula_run["elapsed"]),
                    preprocess_elapsed=preprocess_elapsed,
                    metrics=copula_metrics,
                    extra_meta=copula_run.get("meta"),
                )
            )
            curve_payload = {
                "source_copula_family": str(source_copula_meta["family"]),
                "source_profile": str(source_profile),
                "source_copula_param": float(source_copula_meta["param"]),
                "source_copula_kendall_tau": float(source_copula_meta["kendall_tau"]),
                "seed": int(seed),
                "status": "ok",
                "mean_snr_hist": [float(v) for v in copula_run.get("mean_snr_hist", [])],
                "snr_hists": [[float(v) for v in src_hist] for src_hist in copula_run.get("snr_hists", [])],
                "loss_hist": [float(v) for v in copula_run.get("loss_hist", [])],
            }
        except Exception as exc:  
            total_elapsed = time.perf_counter() - total_t0
            rows.append(
                _build_result_row(
                    "Copula DV",
                    source_profile,
                    source_copula_meta,
                    model_copula_family=str(source_copula_meta["family"]),
                    model_copula_param=float(source_copula_meta["param"]),
                    model_copula_kendall_tau=float(source_copula_meta["kendall_tau"]),
                    n_samples=n_samples,
                    seed=seed,
                    preprocess="standardized+whitened",
                    status="error",
                    dependence_summary=dependence_summary,
                    total_elapsed=total_elapsed,
                    preprocess_elapsed=preprocess_elapsed,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            )

    if include_keziou:
        total_t0 = time.perf_counter()
        method_n_samples = int(n_samples if keziou_n_samples is None else min(int(keziou_n_samples), int(n_samples)))
        subsample_idx = _even_subsample_indices(int(n_samples), method_n_samples)
        s_kez_np = s_np[subsample_idx]
        keziou_preprocess_elapsed = 0.0
        estimated_gb = estimate_keziou_internal_gb(method_n_samples, DEFAULT_N_SRC)
        keziou_family = str(source_copula_meta["family"])
        keziou_param = float(source_copula_meta["param"])
        keziou_tau = float(source_copula_meta["kendall_tau"])
        keziou_preprocess = (
            "standardized+whitened+matched_copula"
            if whiten_keziou_input
            else "standardized+matched_copula"
        )
        try:
            if whiten_keziou_input:
                x_keziou_full_np, a_kez_np, _, _ = whiten_observations_np(x_np, a_eff_np)
                keziou_preprocess_elapsed = time.perf_counter() - total_t0
            else:
                x_keziou_full_np, a_kez_np = x_np, a_eff_np
            x_kez_np = x_keziou_full_np[subsample_idx]
            a_kez_eval_np = _keziou_internal_effective_mixing(x_kez_np, a_kez_np)
            keziou_run = run_keziou(
                x_kez_np,
                copula_family=keziou_family,
                copula_param=keziou_param,
                **keziou_cfg,
            )
            total_elapsed = time.perf_counter() - total_t0
            keziou_metrics = evaluate_method(
                DEFAULT_KEZIOU_METHOD_NAME,
                keziou_run["Y"],
                keziou_run["W"],
                s_kez_np,
                a_kez_eval_np,
            )
            core_elapsed = float(keziou_run["elapsed"])
            rows.append(
                _build_result_row(
                    DEFAULT_KEZIOU_METHOD_NAME,
                    source_profile,
                    source_copula_meta,
                    model_copula_family=keziou_family,
                    model_copula_param=keziou_param,
                    model_copula_kendall_tau=keziou_tau,
                    n_samples=n_samples,
                    seed=seed,
                    preprocess=keziou_preprocess,
                    status="ok",
                    dependence_summary=dependence_summary,
                    method_n_samples=method_n_samples,
                    estimated_keziou_internal_gb=estimated_gb,
                    total_elapsed=total_elapsed,
                    core_elapsed=core_elapsed,
                    preprocess_elapsed=max(keziou_preprocess_elapsed, total_elapsed - core_elapsed),
                    metrics=keziou_metrics,
                    extra_meta={
                        **dict(keziou_run.get("meta") or {}),
                        "source_copula_family": str(source_copula_meta["family"]),
                        "matched_reference": True,
                        "whitened_input": bool(whiten_keziou_input),
                    },
                )
            )
        except Exception as exc:  
            total_elapsed = time.perf_counter() - total_t0
            rows.append(
                _build_result_row(
                    DEFAULT_KEZIOU_METHOD_NAME,
                    source_profile,
                    source_copula_meta,
                    model_copula_family=keziou_family,
                    model_copula_param=keziou_param,
                    model_copula_kendall_tau=keziou_tau,
                    n_samples=n_samples,
                    seed=seed,
                    preprocess=keziou_preprocess,
                    status="error",
                    dependence_summary=dependence_summary,
                    method_n_samples=method_n_samples,
                    estimated_keziou_internal_gb=estimated_gb,
                    total_elapsed=total_elapsed,
                    preprocess_elapsed=keziou_preprocess_elapsed,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    extra_meta={
                        "copula_family": keziou_family,
                        "copula_param": keziou_param,
                        "matched_reference": True,
                        "whitened_input": bool(whiten_keziou_input),
                    },
                )
            )

    return rows, curve_payload


def aggregate_copula_curves(curve_payloads: list[dict[str, object]]) -> list[dict[str, object]]:
    aggregated: list[dict[str, object]] = []
    group_keys = sorted(
        {
            (str(payload["source_copula_family"]), str(payload["source_profile"]))
            for payload in curve_payloads
        }
    )

    for family, source_profile in group_keys:
        valid = [
            payload
            for payload in curve_payloads
            if str(payload["source_copula_family"]) == family
            and str(payload["source_profile"]) == source_profile
            and payload.get("status") == "ok"
        ]
        if not valid:
            continue

        mean_curve = average_curve([payload.get("mean_snr_hist", []) for payload in valid])
        loss_curve = average_curve([payload.get("loss_hist", []) for payload in valid])

        snr_hists: list[list[float]] = []
        for src_idx in range(DEFAULT_N_SRC):
            src_curve = average_curve(
                [
                    payload["snr_hists"][src_idx]
                    for payload in valid
                    if src_idx < len(payload.get("snr_hists", []))
                ]
            )
            snr_hists.append([float(v) for v in src_curve.tolist()])

        aggregated.append(
            {
                "source_copula_family": family,
                "source_profile": source_profile,
                "source_copula_param": float(valid[0]["source_copula_param"]),
                "source_copula_kendall_tau": float(valid[0]["source_copula_kendall_tau"]),
                "num_runs": int(len(valid)),
                "mean_snr_hist": [float(v) for v in mean_curve.tolist()],
                "loss_hist": [float(v) for v in loss_curve.tolist()],
                "snr_hists": snr_hists,
            }
        )

    return aggregated


def summarize_multi_copula_benchmark(results_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["Method", "source_copula_family", "source_profile"]
    metric_cols = [
        "SNR(dB)",
        "|r|",
        "MSE",
        "Amari",
        "time_total(s)",
        "time_core(s)",
        "time_preprocess(s)",
        "src_pair_corr_mean",
        "src_pair_spearman_mean",
        "src_pair_kendall_mean",
    ]

    ok_df = results_df.loc[results_df["status"] == "ok"].copy()
    require_consistent_metric_versions(ok_df)
    if ok_df.empty:
        summary_df = pd.DataFrame(columns=group_cols)
    else:
        summary_df = ok_df.groupby(group_cols)[metric_cols].agg(["mean", "std", "median"])
        summary_df.columns = [f"{metric}_{stat}" for metric, stat in summary_df.columns]
        summary_df = summary_df.reset_index()

    meta_cols = [
        "Method",
        "source_copula_family",
        "source_profile",
        "source_copula_param_name",
        "source_copula_param",
        "source_copula_kendall_tau",
        "model_copula_family",
        "model_copula_param",
        "model_copula_kendall_tau",
        "N_samples",
        "method_N_samples",
        "estimated_keziou_internal_gb",
    ]
    meta_df = results_df[meta_cols].drop_duplicates().reset_index(drop=True)

    summary_df["meta.metric_version"] = summary_metric_version(ok_df)

    status_df = (
        results_df.groupby(group_cols + ["status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    if summary_df.empty:
        return meta_df.merge(status_df, on=group_cols, how="left")

    return summary_df.merge(meta_df, on=group_cols, how="left").merge(status_df, on=group_cols, how="left")


def summarize_table8_matched_benchmark(
    results_df: pd.DataFrame,
    required_n_samples: int = DEFAULT_N_SAMPLES,
    required_method_n_samples: int | None = DEFAULT_N_SAMPLES,
) -> pd.DataFrame:
    methods = ("Copula DV", DEFAULT_KEZIOU_METHOD_NAME)
    if "CCCA (CoS, fixed GD)" in set(results_df["Method"]):
        methods += ("CCCA (CoS, fixed GD)",)
    families = ("gaussian", "amh", "gumbel")
    family_labels = {"gaussian": "Gaussian", "amh": "AMH", "gumbel": "Gumbel"}
    metric_cols = ["SNR(dB)", "|r|", "MSE", "Amari", "time_total(s)"]

    ok_df = results_df.loc[results_df["status"] == "ok"].copy()
    require_consistent_metric_versions(ok_df)
    ok_df = ok_df.loc[
        (ok_df["Method"].isin(methods))
        & (ok_df["source_copula_family"].isin(families))
        & (ok_df["N_samples"].astype(int) == int(required_n_samples))
    ].copy()
    if required_method_n_samples is not None:
        ok_df = ok_df.loc[ok_df["method_N_samples"].astype(int) == int(required_method_n_samples)].copy()

    expected_profiles = set(DEFAULT_SOURCE_PROFILES)
    expected_seeds = set(int(seed) for seed in DEFAULT_SEEDS)
    expected_n = len(expected_profiles) * len(expected_seeds)
    rows: list[dict[str, object]] = []
    missing_groups: list[str] = []

    for family in families:
        for method in methods:
            group = ok_df.loc[(ok_df["source_copula_family"] == family) & (ok_df["Method"] == method)].copy()
            observed_profiles = set(group["source_profile"].astype(str))
            observed_seeds = set(int(seed) for seed in group["seed"].dropna().astype(int))
            if len(group) != expected_n or observed_profiles != expected_profiles or observed_seeds != expected_seeds:
                missing_groups.append(f"{family}/{method}: {len(group)} rows")

            row: dict[str, object] = {
                "Source copula": family_labels[family],
                "Method": method,
                "n": int(len(group)),
                "meta.metric_version": summary_metric_version(group),
            }
            for metric in metric_cols:
                values = pd.to_numeric(group[metric], errors="coerce")
                row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
                row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            rows.append(row)

    for method in methods:
        group = ok_df.loc[ok_df["Method"] == method].copy()
        expected_overall_n = expected_n * len(families)
        if len(group) != expected_overall_n:
            missing_groups.append(f"overall/{method}: {len(group)} rows")

        row = {
            "Source copula": "Overall mean",
            "Method": method,
            "n": int(len(group)),
                "meta.metric_version": summary_metric_version(group),
        }
        for metric in metric_cols:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        rows.append(row)

    if missing_groups:
        details = "; ".join(missing_groups)
        raise ValueError(
            "Table 8 aggregation is incomplete for the configured protocol "
            f"(N={int(required_n_samples)}, method_N={required_method_n_samples}): {details}"
        )

    return pd.DataFrame(rows)


def run_multi_copula_benchmark(
    copula_families: list[str] | tuple[str, ...] = DEFAULT_COPULA_FAMILIES,
    source_profiles: list[str] | tuple[str, ...] = DEFAULT_SOURCE_PROFILES,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
    n_samples: int = DEFAULT_N_SAMPLES,
    cond_max: float = DEFAULT_COND_MAX,
    copula_kendall_tau: float = DEFAULT_COPULA_KENDALL_TAU,
    standard_dv_config: dict[str, object] | None = None,
    copula_dv_config: dict[str, object] | None = None,
    keziou_config: dict[str, object] | None = None,
    include_ccca: bool = False,
    ccca_config: dict[str, object] | None = None,
    include_standard_dv: bool = True,
    include_copula_dv: bool = True,
    include_keziou: bool = DEFAULT_INCLUDE_KEZIOU,
    keziou_n_samples: int | None = DEFAULT_KEZIOU_N_SAMPLES,
    whiten_keziou_input: bool = DEFAULT_WHITEN_KEZIOU_INPUT,
    warmup_methods: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    families = [str(family) for family in copula_families]
    profiles = [str(profile) for profile in source_profiles]

    if warmup_methods and (include_standard_dv or include_copula_dv):
        if verbose:
            print("Running untimed Standard DV / Copula DV warm-up...")
        _warmup_methods(
            n_samples=int(n_samples),
            cond_max=float(cond_max),
            copula_family=families[0],
            copula_kendall_tau=float(copula_kendall_tau),
        )

    all_rows: list[dict[str, object]] = []
    raw_curve_payloads: list[dict[str, object]] = []

    for family in families:
        param_use, tau_use = resolve_copula_parameter(
            family,
            DEFAULT_N_SRC,
            kendall_tau=float(copula_kendall_tau),
        )
        if verbose:
            print(
                f"Running family={family} | D={DEFAULT_N_SRC} | "
                f"kendall_tau={tau_use:.4f} | param={param_use:.6f}"
            )
        for source_profile in profiles:
            if verbose:
                print(f"  source_profile={source_profile}")
            for seed in seeds:
                rows, curve_payload = run_single_multi_copula_case(
                    copula_family=family,
                    source_profile=source_profile,
                    seed=int(seed),
                    n_samples=int(n_samples),
                    cond_max=float(cond_max),
                    copula_kendall_tau=float(copula_kendall_tau),
                    standard_dv_config=standard_dv_config,
                    copula_dv_config=copula_dv_config,
                    keziou_config=keziou_config,
                    include_ccca=bool(include_ccca),
                    ccca_config=ccca_config,
                    include_standard_dv=bool(include_standard_dv),
                    include_copula_dv=bool(include_copula_dv),
                    include_keziou=bool(include_keziou),
                    keziou_n_samples=keziou_n_samples,
                    whiten_keziou_input=bool(whiten_keziou_input),
                )
                all_rows.extend(rows)
                if curve_payload is not None:
                    raw_curve_payloads.append(curve_payload)

    results_df = pd.DataFrame(all_rows)
    if not results_df.empty:
        results_df = results_df.sort_values(["source_copula_family", "source_profile", "Method", "seed"]).reset_index(
            drop=True
        )

    summary_df = summarize_multi_copula_benchmark(results_df)
    curves_payload = aggregate_copula_curves(raw_curve_payloads)
    return results_df, summary_df, curves_payload


def save_multi_copula_outputs(
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    curves_payload: list[dict[str, object]],
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    runs_csv = output_path / "exp6_multi_copula_runs.csv"
    summary_csv = output_path / "exp6_multi_copula_summary.csv"
    table8_summary_csv = output_path / "exp6_table8_matched_n4000_summary.csv"
    curves_json = output_path / "exp6_multi_copula_curves.json"

    results_df.to_csv(runs_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    summarize_table8_matched_benchmark(results_df).to_csv(table8_summary_csv, index=False)
    with curves_json.open("w", encoding="utf-8") as f:
        json.dump(curves_payload, f, indent=2)

    return runs_csv, summary_csv, curves_json


def main() -> None:
    experience_dir = Path(__file__).resolve().parent
    output_dir = experience_dir / "outputs"

    results_df, summary_df, curves_payload = run_multi_copula_benchmark(include_ccca=True)
    runs_csv, summary_csv, curves_json = save_multi_copula_outputs(
        results_df,
        summary_df,
        curves_payload,
        output_dir=output_dir,
    )

    print()
    print("Results saved to:", runs_csv)
    print("Summary saved to:", summary_csv)
    print("Copula DV curves saved to:", curves_json)


if __name__ == "__main__":
    main()
