
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

if __package__ in (None, ""):
    import sys

    ROOT = REPO_ROOT
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from experience_5.benchmark_utils import (
        build_dependent_sources,
        evaluate_method,
        fgm_theta_limit,
        make_dense_mixing_matrix,
        standardize_with_params,
        whiten_observations_np,
    )
else:
    from .benchmark_utils import (
        build_dependent_sources,
        evaluate_method,
        fgm_theta_limit,
        make_dense_mixing_matrix,
        standardize_with_params,
        whiten_observations_np,
    )

from bss_metrics import require_consistent_metric_versions, summary_metric_version

from methodes.copula_dv_method import run_copula_dv
from methodes.keziou_method import run_keziou
from ccca_benchmark_adapter import DEFAULT_CCCA_CONFIG, evaluate_ccca_case

DEFAULT_THETA_RATIO_GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_N_SAMPLES = 4000
DEFAULT_N_SRC = 2
DEFAULT_COND_MAX = 15.0
DEFAULT_SCENARIO = "dependent_fgm_theta_sensitivity"
DEFAULT_ENDPOINT_EPS = 1e-3
DEFAULT_MAX_KEZIOU_DIM = 3
DEFAULT_WHITEN_KEZIOU_INPUT = False

DEFAULT_KEZIOU_CONFIG = {
    "num_epochs": 30,
    "learning_rate": 1.0,
    "schedule_power": 0.8,
    "device": "cuda",
    "require_gpu": True,
    "torch_dtype": "float64",
}

DEFAULT_COPULA_DV_CONFIG = {
    "num_epochs": 800,
    "lr": 1e-3,
    "batch_size": 1024,
    "hidden_dim": 128,
    "log_every": 200,
    "verbose": False,
}


def theta_from_ratio(
    n_src: int,
    theta_ratio: float,
    endpoint_eps: float = DEFAULT_ENDPOINT_EPS,
) -> tuple[float, float, float, bool]:
    ratio_requested = float(theta_ratio)
    endpoint_eps = float(endpoint_eps)
    if not (0.0 <= ratio_requested <= 1.0):
        raise ValueError("theta_ratio must satisfy 0 <= theta_ratio <= 1.")
    if not (0.0 < endpoint_eps < 1.0):
        raise ValueError("endpoint_eps must satisfy 0 < endpoint_eps < 1.")

    theta_limit = float(fgm_theta_limit(n_src))
    clipped = ratio_requested >= 1.0
    ratio_effective = (1.0 - endpoint_eps) if clipped else ratio_requested
    theta_pair = ratio_effective * theta_limit
    return float(theta_pair), theta_limit, float(ratio_effective), bool(clipped)


def theta_table_for_ratios(
    theta_ratio_grid: list[float] | tuple[float, ...] = DEFAULT_THETA_RATIO_GRID,
    n_src: int = DEFAULT_N_SRC,
    endpoint_eps: float = DEFAULT_ENDPOINT_EPS,
) -> pd.DataFrame:
    rows = []
    for theta_ratio in theta_ratio_grid:
        theta_pair, theta_limit, ratio_effective, clipped = theta_from_ratio(
            int(n_src),
            float(theta_ratio),
            endpoint_eps=float(endpoint_eps),
        )
        rows.append(
            {
                "D": int(n_src),
                "theta_ratio_requested": float(theta_ratio),
                "theta_ratio_effective": float(ratio_effective),
                "theta_pair": float(theta_pair),
                "theta_limit": float(theta_limit),
                "theta_clipped_to_boundary": bool(clipped),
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


def summarize_source_dependence(s_np: np.ndarray) -> dict[str, float]:
    n_src = int(s_np.shape[1])
    pair_corrs: list[float] = []
    pair_spearmans: list[float] = []
    pair_kendalls: list[float] = []

    for i, j in combinations(range(n_src), 2):
        corr_ij = float(np.corrcoef(s_np[:, i], s_np[:, j])[0, 1])
        spear_ij = float(spearmanr(s_np[:, i], s_np[:, j]).statistic)
        kend_ij = float(kendalltau(s_np[:, i], s_np[:, j]).statistic)
        pair_corrs.append(corr_ij)
        pair_spearmans.append(spear_ij)
        pair_kendalls.append(kend_ij)

    if not pair_corrs:
        pair_corrs = [0.0]
        pair_spearmans = [0.0]
        pair_kendalls = [0.0]

    corr_arr = np.asarray(pair_corrs, dtype=np.float64)
    spear_arr = np.asarray(pair_spearmans, dtype=np.float64)
    kend_arr = np.asarray(pair_kendalls, dtype=np.float64)

    return {
        "src_num_pairs": float(len(pair_corrs)),
        "src_pair_corr_mean": float(np.mean(corr_arr)),
        "src_pair_corr_abs_mean": float(np.mean(np.abs(corr_arr))),
        "src_pair_corr_max_abs": float(np.max(np.abs(corr_arr))),
        "src_pair_spearman_mean": float(np.mean(spear_arr)),
        "src_pair_spearman_abs_mean": float(np.mean(np.abs(spear_arr))),
        "src_pair_kendall_mean": float(np.mean(kend_arr)),
        "src_pair_kendall_abs_mean": float(np.mean(np.abs(kend_arr))),
    }


def make_dependent_scenario_nd(
    n_samples: int = DEFAULT_N_SAMPLES,
    n_src: int = DEFAULT_N_SRC,
    seed: int = 0,
    cond_max: float = DEFAULT_COND_MAX,
    copula_theta: float = 0.3,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    s_np = build_dependent_sources(n_samples, n_src, rng, copula_theta=copula_theta)
    a_true_np = make_dense_mixing_matrix(n_src, rng, cond_max=cond_max)
    x_raw = (s_np @ a_true_np.T).astype(np.float64)

    x_cols = []
    sds = []
    mus = []
    for j in range(n_src):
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
    }


def estimate_keziou_internal_gb(n_samples: int, n_src: int) -> float:
    approx_bytes = 8.0 * float(n_samples) * float(n_samples) * float(2 * n_src + 1)
    return approx_bytes / 1e9


def _warmup_copula_dv(
    n_samples: int,
    n_src: int,
    cond_max: float,
    endpoint_eps: float,
) -> None:
    theta_pair, _, _, _ = theta_from_ratio(n_src, 0.5, endpoint_eps=endpoint_eps)
    scenario = make_dependent_scenario_nd(
        n_samples=min(128, int(n_samples)),
        n_src=n_src,
        seed=123456,
        cond_max=cond_max,
        copula_theta=theta_pair,
    )
    x_dv_np, _, _, _ = whiten_observations_np(scenario["X_np"], scenario["A_eff_np"])
    run_copula_dv(
        x_dv_np,
        scenario["S_np"],
        theta_pair=float(theta_pair),
        copula_theta_pair=float(theta_pair),
        num_epochs=1,
        batch_size=64,
        hidden_dim=16,
        lr=1e-3,
        verbose=False,
    )


def _build_result_row(
    method_name: str,
    n_src: int,
    n_samples: int,
    seed: int,
    preprocess: str,
    status: str,
    theta_ratio_requested: float,
    theta_ratio_effective: float,
    theta_pair: float,
    theta_limit: float,
    theta_clipped_to_boundary: bool,
    dependence_summary: dict[str, float],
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
        "D": int(n_src),
        "N_samples": int(n_samples),
        "seed": int(seed),
        "scenario": DEFAULT_SCENARIO,
        "preprocess": preprocess,
        "status": status,
        "theta_ratio_requested": float(theta_ratio_requested),
        "theta_ratio_effective": float(theta_ratio_effective),
        "theta_pair": float(theta_pair),
        "theta_limit": float(theta_limit),
        "theta_clipped_to_boundary": bool(theta_clipped_to_boundary),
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


def run_single_theta_case(
    theta_ratio: float,
    seed: int,
    n_samples: int = DEFAULT_N_SAMPLES,
    n_src: int = DEFAULT_N_SRC,
    cond_max: float = DEFAULT_COND_MAX,
    endpoint_eps: float = DEFAULT_ENDPOINT_EPS,
    keziou_config: dict[str, object] | None = None,
    copula_dv_config: dict[str, object] | None = None,
    keziou_max_supported_dim: int = DEFAULT_MAX_KEZIOU_DIM,
    keziou_max_internal_gb: float | None = 2.0,
    attempt_unsafe_keziou: bool = False,
    whiten_keziou_input: bool = DEFAULT_WHITEN_KEZIOU_INPUT,
    include_keziou: bool = True,
    include_copula_dv: bool = True,
    include_ccca: bool = False,
    ccca_config: dict[str, object] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    theta_pair, theta_limit, ratio_effective, clipped = theta_from_ratio(
        n_src,
        theta_ratio,
        endpoint_eps=endpoint_eps,
    )
    scenario = make_dependent_scenario_nd(
        n_samples=n_samples,
        n_src=n_src,
        seed=seed,
        cond_max=cond_max,
        copula_theta=theta_pair,
    )

    s_np = scenario["S_np"]
    x_np = scenario["X_np"]
    a_eff_np = scenario["A_eff_np"]
    dependence_summary = summarize_source_dependence(s_np)

    rows: list[dict[str, object]] = []
    curve_payload: dict[str, object] | None = None

    keziou_cfg = dict(DEFAULT_KEZIOU_CONFIG if keziou_config is None else keziou_config)
    copula_dv_cfg = dict(DEFAULT_COPULA_DV_CONFIG if copula_dv_config is None else copula_dv_config)

    estimated_gb = estimate_keziou_internal_gb(n_samples, n_src)
    keziou_preprocess = "standardized+whitened" if whiten_keziou_input else "standardized"
    skip_for_dim = int(n_src) > int(keziou_max_supported_dim) and not attempt_unsafe_keziou
    skip_for_memory = (
        keziou_max_internal_gb is not None
        and estimated_gb > float(keziou_max_internal_gb)
        and not attempt_unsafe_keziou
    )

    if include_keziou and skip_for_dim:
        rows.append(
            _build_result_row(
                "Keziou 2014 (FGM theta>0)",
                n_src,
                n_samples,
                seed,
                preprocess=keziou_preprocess,
                status="skipped_dim_guard",
                theta_ratio_requested=theta_ratio,
                theta_ratio_effective=ratio_effective,
                theta_pair=theta_pair,
                theta_limit=theta_limit,
                theta_clipped_to_boundary=clipped,
                dependence_summary=dependence_summary,
                estimated_keziou_internal_gb=estimated_gb,
                error_type="DimSkip",
                error_message=(
                    f"Configured guard: Keziou 2014 is only benchmarked up to D={int(keziou_max_supported_dim)}."
                ),
                extra_meta={
                    "max_supported_dim": int(keziou_max_supported_dim),
                },
            )
        )
    elif include_keziou and skip_for_memory:
        rows.append(
            _build_result_row(
                "Keziou 2014 (FGM theta>0)",
                n_src,
                n_samples,
                seed,
                preprocess=keziou_preprocess,
                status="skipped_memory_guard",
                theta_ratio_requested=theta_ratio,
                theta_ratio_effective=ratio_effective,
                theta_pair=theta_pair,
                theta_limit=theta_limit,
                theta_clipped_to_boundary=clipped,
                dependence_summary=dependence_summary,
                estimated_keziou_internal_gb=estimated_gb,
                error_type="MemorySkip",
                error_message=(
                    f"Estimated dense temporary footprint {estimated_gb:.2f} GB exceeds "
                    f"guard {float(keziou_max_internal_gb):.2f} GB."
                ),
                extra_meta={
                    "guard_gb": None if keziou_max_internal_gb is None else float(keziou_max_internal_gb),
                },
            )
        )
    elif include_keziou:
        total_t0 = time.perf_counter()
        keziou_preprocess_elapsed = 0.0
        try:
            if whiten_keziou_input:
                x_kez_np, a_kez_np, _, _ = whiten_observations_np(x_np, a_eff_np)
                keziou_preprocess_elapsed = time.perf_counter() - total_t0
            else:
                x_kez_np, a_kez_np = x_np, a_eff_np
            keziou_run = run_keziou(
                x_kez_np,
                theta_pair=float(theta_pair),
                **keziou_cfg,
            )
            total_elapsed = time.perf_counter() - total_t0
            metrics = evaluate_method(
                "Keziou 2014 (FGM theta>0)",
                keziou_run["Y"],
                keziou_run["W"],
                s_np,
                a_kez_np,
            )
            core_elapsed = float(keziou_run["elapsed"])
            rows.append(
                _build_result_row(
                    "Keziou 2014 (FGM theta>0)",
                    n_src,
                    n_samples,
                    seed,
                    preprocess=keziou_preprocess,
                    status="ok",
                    theta_ratio_requested=theta_ratio,
                    theta_ratio_effective=ratio_effective,
                    theta_pair=theta_pair,
                    theta_limit=theta_limit,
                    theta_clipped_to_boundary=clipped,
                    dependence_summary=dependence_summary,
                    estimated_keziou_internal_gb=estimated_gb,
                    total_elapsed=total_elapsed,
                    core_elapsed=core_elapsed,
                    preprocess_elapsed=max(keziou_preprocess_elapsed, total_elapsed - core_elapsed),
                    metrics=metrics,
                    extra_meta=keziou_run.get("meta"),
                )
            )
        except Exception as exc:  
            total_elapsed = time.perf_counter() - total_t0
            rows.append(
                _build_result_row(
                    "Keziou 2014 (FGM theta>0)",
                    n_src,
                    n_samples,
                    seed,
                    preprocess=keziou_preprocess,
                    status="error",
                    theta_ratio_requested=theta_ratio,
                    theta_ratio_effective=ratio_effective,
                    theta_pair=theta_pair,
                    theta_limit=theta_limit,
                    theta_clipped_to_boundary=clipped,
                    dependence_summary=dependence_summary,
                    estimated_keziou_internal_gb=estimated_gb,
                    total_elapsed=total_elapsed,
                    preprocess_elapsed=keziou_preprocess_elapsed,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    extra_meta={
                        "theta_pair": float(theta_pair),
                    },
                )
            )

    if include_ccca:
        context=dict(seed=int(seed),scenario=DEFAULT_SCENARIO,
            theta_ratio_requested=float(theta_ratio),theta_ratio_effective=float(ratio_effective),
            theta_pair=float(theta_pair),theta_limit=float(theta_limit),
            theta_clipped_to_boundary=bool(clipped),**dependence_summary)
        rows.append(evaluate_ccca_case(x_np,s_np,a_eff_np,'fgm',context,ccca_config))

    if not include_copula_dv:
        return rows, curve_payload

    total_t0 = time.perf_counter()
    x_dv_np, a_dv_np, _, _ = whiten_observations_np(x_np, a_eff_np)
    preprocess_elapsed = time.perf_counter() - total_t0
    try:
        copula_run = run_copula_dv(
            x_dv_np,
            s_np,
            theta_pair=float(theta_pair),
            copula_theta_pair=float(theta_pair),
            **copula_dv_cfg,
        )
        total_elapsed = time.perf_counter() - total_t0
        metrics = evaluate_method(
            "Copula DV (FGM theta>0)",
            copula_run["Y"],
            copula_run["W"],
            s_np,
            a_dv_np,
        )
        rows.append(
            _build_result_row(
                "Copula DV (FGM theta>0)",
                n_src,
                n_samples,
                seed,
                preprocess="standardized+whitened",
                status="ok",
                theta_ratio_requested=theta_ratio,
                theta_ratio_effective=ratio_effective,
                theta_pair=theta_pair,
                theta_limit=theta_limit,
                theta_clipped_to_boundary=clipped,
                dependence_summary=dependence_summary,
                total_elapsed=total_elapsed,
                core_elapsed=float(copula_run["elapsed"]),
                preprocess_elapsed=preprocess_elapsed,
                metrics=metrics,
                extra_meta=copula_run.get("meta"),
            )
        )
        curve_payload = {
            "theta_ratio_requested": float(theta_ratio),
            "theta_ratio_effective": float(ratio_effective),
            "theta_pair": float(theta_pair),
            "theta_limit": float(theta_limit),
            "theta_clipped_to_boundary": bool(clipped),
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
                "Copula DV (FGM theta>0)",
                n_src,
                n_samples,
                seed,
                preprocess="standardized+whitened",
                status="error",
                theta_ratio_requested=theta_ratio,
                theta_ratio_effective=ratio_effective,
                theta_pair=theta_pair,
                theta_limit=theta_limit,
                theta_clipped_to_boundary=clipped,
                dependence_summary=dependence_summary,
                total_elapsed=total_elapsed,
                preprocess_elapsed=preprocess_elapsed,
                error_type=type(exc).__name__,
                error_message=str(exc),
                extra_meta={
                    "theta_pair": float(theta_pair),
                    "copula_theta_pair": float(theta_pair),
                },
            )
        )

    return rows, curve_payload


def aggregate_copula_curves(curve_payloads: list[dict[str, object]]) -> list[dict[str, object]]:
    aggregated: list[dict[str, object]] = []
    requested_values = sorted({float(payload["theta_ratio_requested"]) for payload in curve_payloads})

    for theta_ratio_requested in requested_values:
        valid = [
            payload
            for payload in curve_payloads
            if float(payload["theta_ratio_requested"]) == float(theta_ratio_requested)
            and payload.get("status") == "ok"
        ]
        if not valid:
            continue

        mean_curve = average_curve([payload.get("mean_snr_hist", []) for payload in valid])
        loss_curve = average_curve([payload.get("loss_hist", []) for payload in valid])

        n_src = len(valid[0].get("snr_hists", []))
        snr_hists: list[list[float]] = []
        for src_idx in range(n_src):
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
                "theta_ratio_requested": float(theta_ratio_requested),
                "theta_ratio_effective": float(valid[0]["theta_ratio_effective"]),
                "theta_pair": float(valid[0]["theta_pair"]),
                "theta_limit": float(valid[0]["theta_limit"]),
                "theta_clipped_to_boundary": bool(valid[0]["theta_clipped_to_boundary"]),
                "num_runs": int(len(valid)),
                "mean_snr_hist": [float(v) for v in mean_curve.tolist()],
                "loss_hist": [float(v) for v in loss_curve.tolist()],
                "snr_hists": snr_hists,
            }
        )

    return aggregated


def summarize_theta_benchmark(results_df: pd.DataFrame) -> pd.DataFrame:
    ok_df = results_df.loc[results_df["status"] == "ok"].copy()
    require_consistent_metric_versions(ok_df)
    metric_cols = [
        "SNR(dB)",
        "|r|",
        "MSE",
        "Amari",
        "time_total(s)",
        "time_core(s)",
        "time_preprocess(s)",
        "src_pair_corr_mean",
        "src_pair_corr_abs_mean",
        "src_pair_spearman_mean",
        "src_pair_spearman_abs_mean",
        "src_pair_kendall_mean",
        "src_pair_kendall_abs_mean",
    ]

    if ok_df.empty:
        summary_df = pd.DataFrame(columns=["Method", "theta_ratio_requested"])
    else:
        summary_df = ok_df.groupby(["Method", "theta_ratio_requested"])[metric_cols].agg(["mean", "std", "median"])
        summary_df.columns = [f"{metric}_{stat}" for metric, stat in summary_df.columns]
        summary_df = summary_df.reset_index()

    theta_df = (
        results_df[
            [
                "Method",
                "theta_ratio_requested",
                "theta_ratio_effective",
                "theta_pair",
                "theta_limit",
                "theta_clipped_to_boundary",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    summary_df["meta.metric_version"] = summary_metric_version(ok_df)

    status_df = (
        results_df.groupby(["Method", "theta_ratio_requested", "status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    if summary_df.empty:
        return theta_df.merge(status_df, on=["Method", "theta_ratio_requested"], how="left")

    return summary_df.merge(theta_df, on=["Method", "theta_ratio_requested"], how="left").merge(
        status_df,
        on=["Method", "theta_ratio_requested"],
        how="left",
    )


def run_theta_benchmark(
    theta_ratio_grid: list[float] | tuple[float, ...] = DEFAULT_THETA_RATIO_GRID,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
    n_samples: int = DEFAULT_N_SAMPLES,
    n_src: int = DEFAULT_N_SRC,
    cond_max: float = DEFAULT_COND_MAX,
    endpoint_eps: float = DEFAULT_ENDPOINT_EPS,
    keziou_config: dict[str, object] | None = None,
    copula_dv_config: dict[str, object] | None = None,
    keziou_max_supported_dim: int = DEFAULT_MAX_KEZIOU_DIM,
    keziou_max_internal_gb: float | None = 2.0,
    attempt_unsafe_keziou: bool = False,
    whiten_keziou_input: bool = DEFAULT_WHITEN_KEZIOU_INPUT,
    include_keziou: bool = True,
    include_copula_dv: bool = True,
    warmup_copula_dv: bool = True,
    verbose: bool = True,
    include_ccca: bool = False,
    ccca_config: dict[str, object] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    if warmup_copula_dv and include_copula_dv:
        if verbose:
            print("Running untimed Copula DV warm-up...")
        _warmup_copula_dv(
            n_samples=int(n_samples),
            n_src=int(n_src),
            cond_max=float(cond_max),
            endpoint_eps=float(endpoint_eps),
        )

    all_rows: list[dict[str, object]] = []
    raw_curve_payloads: list[dict[str, object]] = []

    for theta_ratio in theta_ratio_grid:
        theta_pair, theta_limit, ratio_effective, clipped = theta_from_ratio(
            int(n_src),
            float(theta_ratio),
            endpoint_eps=float(endpoint_eps),
        )
        if verbose:
            clip_str = " (clipped near theta_max)" if clipped else ""
            print(
                f"Running theta_ratio={float(theta_ratio):.4f} | "
                f"effective={ratio_effective:.4f} | theta_pair={theta_pair:.6f} "
                f"/ theta_limit={theta_limit:.6f}{clip_str}"
            )
        for seed in seeds:
            rows, curve_payload = run_single_theta_case(
                theta_ratio=float(theta_ratio),
                seed=int(seed),
                n_samples=int(n_samples),
                n_src=int(n_src),
                cond_max=float(cond_max),
                endpoint_eps=float(endpoint_eps),
                keziou_config=keziou_config,
                copula_dv_config=copula_dv_config,
                keziou_max_supported_dim=int(keziou_max_supported_dim),
                keziou_max_internal_gb=keziou_max_internal_gb,
                attempt_unsafe_keziou=bool(attempt_unsafe_keziou),
                whiten_keziou_input=bool(whiten_keziou_input),
                include_keziou=bool(include_keziou),
                include_copula_dv=bool(include_copula_dv),
                include_ccca=bool(include_ccca),
                ccca_config=ccca_config,
            )
            all_rows.extend(rows)
            if curve_payload is not None:
                raw_curve_payloads.append(curve_payload)

    results_df = pd.DataFrame(all_rows)
    if not results_df.empty:
        results_df = results_df.sort_values(["theta_ratio_requested", "Method", "seed"]).reset_index(drop=True)

    summary_df = summarize_theta_benchmark(results_df)
    curves_payload = aggregate_copula_curves(raw_curve_payloads)
    return results_df, summary_df, curves_payload


def save_theta_outputs(
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    curves_payload: list[dict[str, object]],
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    runs_csv = output_path / "exp5_theta_sensitivity_runs.csv"
    summary_csv = output_path / "exp5_theta_sensitivity_summary.csv"
    curves_json = output_path / "exp5_theta_sensitivity_copula_curves.json"

    results_df.to_csv(runs_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    with curves_json.open("w", encoding="utf-8") as f:
        json.dump(curves_payload, f, indent=2)

    return runs_csv, summary_csv, curves_json


def main() -> None:
    experience_dir = Path(__file__).resolve().parent
    output_dir = experience_dir / "outputs"

    results_df, summary_df, curves_payload = run_theta_benchmark(include_ccca=True)
    runs_csv, summary_csv, curves_json = save_theta_outputs(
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
