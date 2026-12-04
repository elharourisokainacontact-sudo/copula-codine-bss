
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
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

    from experience_4.benchmark_utils import (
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

DEFAULT_D_GRID = (2, 3, 5, 8, 10)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_N_SAMPLES = 4000
DEFAULT_COND_MAX = 15.0
DEFAULT_COPULA_THETA_RATIO = 0.90
DEFAULT_SCENARIO = "dependent_fgm_dimensionality"
DEFAULT_MAX_KEZIOU_DIM = 3
DEFAULT_WHITEN_KEZIOU_INPUT = False
DEFAULT_HIGH_DIM_SAMPLE_DIMS = (5, 8, 10)
DEFAULT_HIGH_DIM_N_SAMPLES = 20000
DEFAULT_HIGH_DIM_COPULA_NUM_EPOCHS = 2500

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


def resolve_dimension_run_plan(
    n_src: int,
    base_n_samples: int = DEFAULT_N_SAMPLES,
    base_copula_dv_config: dict[str, object] | None = None,
    high_dim_sample_dims: list[int] | tuple[int, ...] = DEFAULT_HIGH_DIM_SAMPLE_DIMS,
    high_dim_n_samples: int = DEFAULT_HIGH_DIM_N_SAMPLES,
    high_dim_copula_num_epochs: int = DEFAULT_HIGH_DIM_COPULA_NUM_EPOCHS,
) -> dict[str, object]:
    n_src = int(n_src)
    high_dim_dims = {int(d) for d in high_dim_sample_dims}
    copula_cfg = dict(DEFAULT_COPULA_DV_CONFIG if base_copula_dv_config is None else base_copula_dv_config)

    if n_src in high_dim_dims:
        n_samples = int(high_dim_n_samples)
        copula_cfg["num_epochs"] = int(high_dim_copula_num_epochs)
        profile = "high_dim_budget"
    else:
        n_samples = int(base_n_samples)
        profile = "baseline_budget"

    return {
        "D": n_src,
        "profile": profile,
        "N_samples": n_samples,
        "copula_num_epochs": int(copula_cfg["num_epochs"]),
        "copula_dv_config": copula_cfg,
    }


def theta_from_ratio(n_src: int, theta_ratio: float) -> tuple[float, float]:
    if not (0.0 <= float(theta_ratio) < 1.0):
        raise ValueError("theta_ratio must satisfy 0 <= theta_ratio < 1.")
    theta_limit = fgm_theta_limit(n_src)
    return float(theta_ratio) * float(theta_limit), float(theta_limit)


def theta_table_for_dims(
    d_grid: list[int] | tuple[int, ...] = DEFAULT_D_GRID,
    theta_ratio: float = DEFAULT_COPULA_THETA_RATIO,
    base_n_samples: int = DEFAULT_N_SAMPLES,
    base_copula_dv_config: dict[str, object] | None = None,
    high_dim_sample_dims: list[int] | tuple[int, ...] = DEFAULT_HIGH_DIM_SAMPLE_DIMS,
    high_dim_n_samples: int = DEFAULT_HIGH_DIM_N_SAMPLES,
    high_dim_copula_num_epochs: int = DEFAULT_HIGH_DIM_COPULA_NUM_EPOCHS,
) -> pd.DataFrame:
    rows = []
    for n_src in d_grid:
        theta_pair, theta_limit = theta_from_ratio(int(n_src), float(theta_ratio))
        plan = resolve_dimension_run_plan(
            int(n_src),
            base_n_samples=int(base_n_samples),
            base_copula_dv_config=base_copula_dv_config,
            high_dim_sample_dims=high_dim_sample_dims,
            high_dim_n_samples=int(high_dim_n_samples),
            high_dim_copula_num_epochs=int(high_dim_copula_num_epochs),
        )
        rows.append(
            {
                "D": int(n_src),
                "theta_ratio": float(theta_ratio),
                "theta_limit": float(theta_limit),
                "theta_pair": float(theta_pair),
                "N_samples": int(plan["N_samples"]),
                "copula_num_epochs": int(plan["copula_num_epochs"]),
                "profile": str(plan["profile"]),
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


def make_dependent_scenario_nd(
    n_samples: int = 4000,
    n_src: int = 2,
    seed: int = 0,
    cond_max: float = 15.0,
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
    cond_max: float,
    theta_ratio: float,
) -> None:
    theta_pair, _ = theta_from_ratio(2, theta_ratio)
    scenario = make_dependent_scenario_nd(
        n_samples=min(128, int(n_samples)),
        n_src=2,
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
    theta_pair: float,
    theta_limit: float,
    theta_ratio: float,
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
        "theta_ratio": float(theta_ratio),
        "theta_pair": float(theta_pair),
        "theta_limit": float(theta_limit),
        "time_total(s)": np.nan if total_elapsed is None else float(total_elapsed),
        "time_core(s)": np.nan if core_elapsed is None else float(core_elapsed),
        "time_preprocess(s)": np.nan if preprocess_elapsed is None else float(preprocess_elapsed),
        "estimated_keziou_internal_gb": (
            np.nan if estimated_keziou_internal_gb is None else float(estimated_keziou_internal_gb)
        ),
        "error_type": error_type,
        "error_message": error_message,
    }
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


def run_single_dimensional_case(
    n_src: int,
    seed: int,
    n_samples: int = DEFAULT_N_SAMPLES,
    cond_max: float = DEFAULT_COND_MAX,
    theta_ratio: float = DEFAULT_COPULA_THETA_RATIO,
    keziou_config: dict[str, object] | None = None,
    copula_dv_config: dict[str, object] | None = None,
    keziou_max_supported_dim: int = DEFAULT_MAX_KEZIOU_DIM,
    keziou_max_internal_gb: float | None = 2.0,
    attempt_unsafe_keziou: bool = False,
    whiten_keziou_input: bool = DEFAULT_WHITEN_KEZIOU_INPUT,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    theta_pair, theta_limit = theta_from_ratio(n_src, theta_ratio)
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

    if skip_for_dim:
        rows.append(
            _build_result_row(
                "Keziou 2014 (FGM theta>0)",
                n_src,
                n_samples,
                seed,
                preprocess=keziou_preprocess,
                status="skipped_dim_guard",
                theta_pair=theta_pair,
                theta_limit=theta_limit,
                theta_ratio=theta_ratio,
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
    elif skip_for_memory:
        rows.append(
            _build_result_row(
                "Keziou 2014 (FGM theta>0)",
                n_src,
                n_samples,
                seed,
                preprocess=keziou_preprocess,
                status="skipped_memory_guard",
                theta_pair=theta_pair,
                theta_limit=theta_limit,
                theta_ratio=theta_ratio,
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
    else:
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
                    theta_pair=theta_pair,
                    theta_limit=theta_limit,
                    theta_ratio=theta_ratio,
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
                    theta_pair=theta_pair,
                    theta_limit=theta_limit,
                    theta_ratio=theta_ratio,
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
                theta_pair=theta_pair,
                theta_limit=theta_limit,
                theta_ratio=theta_ratio,
                total_elapsed=total_elapsed,
                core_elapsed=float(copula_run["elapsed"]),
                preprocess_elapsed=preprocess_elapsed,
                metrics=metrics,
                extra_meta=copula_run.get("meta"),
            )
        )
        curve_payload = {
            "D": int(n_src),
            "N_samples": int(n_samples),
            "copula_num_epochs": int(copula_dv_cfg.get("num_epochs", 0)),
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
                theta_pair=theta_pair,
                theta_limit=theta_limit,
                theta_ratio=theta_ratio,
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


def aggregate_copula_curves(curve_payloads: dict[int, list[dict[str, object]]]) -> dict[int, dict[str, object]]:
    aggregated: dict[int, dict[str, object]] = {}
    for n_src, payloads in sorted(curve_payloads.items()):
        valid = [payload for payload in payloads if payload.get("status") == "ok"]
        if not valid:
            continue

        mean_curve = average_curve([payload.get("mean_snr_hist", []) for payload in valid])
        loss_curve = average_curve([payload.get("loss_hist", []) for payload in valid])

        snr_hists: list[list[float]] = []
        for src_idx in range(int(n_src)):
            src_curve = average_curve(
                [
                    payload["snr_hists"][src_idx]
                    for payload in valid
                    if src_idx < len(payload.get("snr_hists", []))
                ]
            )
            snr_hists.append([float(v) for v in src_curve.tolist()])

        aggregated[int(n_src)] = {
            "D": int(n_src),
            "N_samples": int(valid[0].get("N_samples", 0)),
            "copula_num_epochs": int(valid[0].get("copula_num_epochs", 0)),
            "num_runs": int(len(valid)),
            "mean_snr_hist": [float(v) for v in mean_curve.tolist()],
            "loss_hist": [float(v) for v in loss_curve.tolist()],
            "snr_hists": snr_hists,
        }
    return aggregated


def summarize_dimension_benchmark(results_df: pd.DataFrame) -> pd.DataFrame:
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
    ]

    if ok_df.empty:
        summary_df = pd.DataFrame(columns=["Method", "D"])
    else:
        summary_df = ok_df.groupby(["Method", "D"])[metric_cols].agg(["mean", "std", "median"])
        summary_df.columns = [f"{metric}_{stat}" for metric, stat in summary_df.columns]
        summary_df = summary_df.reset_index()

    summary_df["meta.metric_version"] = summary_metric_version(ok_df)

    status_df = (
        results_df.groupby(["Method", "D", "status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    theta_df = (
        results_df[["Method", "D", "theta_pair", "theta_limit", "theta_ratio"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    n_samples_df = (
        results_df.groupby(["Method", "D"], as_index=False)["N_samples"]
        .median()
        .assign(N_samples=lambda df: df["N_samples"].round().astype(int))
    )

    if summary_df.empty:
        return theta_df.merge(n_samples_df, on=["Method", "D"], how="left").merge(
            status_df,
            on=["Method", "D"],
            how="left",
        )

    return (
        summary_df.merge(theta_df, on=["Method", "D"], how="left")
        .merge(n_samples_df, on=["Method", "D"], how="left")
        .merge(status_df, on=["Method", "D"], how="left")
    )


def run_dimension_benchmark(
    d_grid: list[int] | tuple[int, ...] = DEFAULT_D_GRID,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
    n_samples: int = DEFAULT_N_SAMPLES,
    cond_max: float = DEFAULT_COND_MAX,
    theta_ratio: float = DEFAULT_COPULA_THETA_RATIO,
    keziou_config: dict[str, object] | None = None,
    copula_dv_config: dict[str, object] | None = None,
    keziou_max_supported_dim: int = DEFAULT_MAX_KEZIOU_DIM,
    keziou_max_internal_gb: float | None = 2.0,
    attempt_unsafe_keziou: bool = False,
    whiten_keziou_input: bool = DEFAULT_WHITEN_KEZIOU_INPUT,
    high_dim_sample_dims: list[int] | tuple[int, ...] = DEFAULT_HIGH_DIM_SAMPLE_DIMS,
    high_dim_n_samples: int = DEFAULT_HIGH_DIM_N_SAMPLES,
    high_dim_copula_num_epochs: int = DEFAULT_HIGH_DIM_COPULA_NUM_EPOCHS,
    warmup_copula_dv: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict[str, object]]]:
    dims = [int(d) for d in d_grid]
    if any(d < 2 for d in dims):
        raise ValueError("All dimensions in d_grid must be >= 2.")

    if warmup_copula_dv:
        if verbose:
            print("Running untimed Copula DV warm-up...")
        _warmup_copula_dv(
            n_samples=int(n_samples),
            cond_max=float(cond_max),
            theta_ratio=float(theta_ratio),
        )

    all_rows: list[dict[str, object]] = []
    raw_curve_payloads: dict[int, list[dict[str, object]]] = {}

    for n_src in dims:
        theta_pair, theta_limit = theta_from_ratio(n_src, theta_ratio)
        plan = resolve_dimension_run_plan(
            n_src=int(n_src),
            base_n_samples=int(n_samples),
            base_copula_dv_config=copula_dv_config,
            high_dim_sample_dims=high_dim_sample_dims,
            high_dim_n_samples=int(high_dim_n_samples),
            high_dim_copula_num_epochs=int(high_dim_copula_num_epochs),
        )
        n_samples_use = int(plan["N_samples"])
        copula_cfg_use = dict(plan["copula_dv_config"])
        if verbose:
            print(
                f"Running D={int(n_src)} | N={n_samples_use} | "
                f"copula_epochs={int(plan['copula_num_epochs'])} | "
                f"theta_pair={theta_pair:.6f} | theta_limit={theta_limit:.6f}"
            )
        for seed in seeds:
            rows, curve_payload = run_single_dimensional_case(
                n_src=int(n_src),
                seed=int(seed),
                n_samples=n_samples_use,
                cond_max=float(cond_max),
                theta_ratio=float(theta_ratio),
                keziou_config=keziou_config,
                copula_dv_config=copula_cfg_use,
                keziou_max_supported_dim=int(keziou_max_supported_dim),
                keziou_max_internal_gb=keziou_max_internal_gb,
                attempt_unsafe_keziou=bool(attempt_unsafe_keziou),
                whiten_keziou_input=bool(whiten_keziou_input),
            )
            all_rows.extend(rows)
            if curve_payload is not None:
                raw_curve_payloads.setdefault(int(n_src), []).append(curve_payload)

    results_df = pd.DataFrame(all_rows)
    if not results_df.empty:
        results_df = results_df.sort_values(["D", "Method", "seed"]).reset_index(drop=True)

    summary_df = summarize_dimension_benchmark(results_df)
    aggregated_curves = aggregate_copula_curves(raw_curve_payloads)
    return results_df, summary_df, aggregated_curves


def save_dimension_outputs(
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    curves_payload: dict[int, dict[str, object]],
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    runs_csv = output_path / "exp4_dimensionality_runs.csv"
    summary_csv = output_path / "exp4_dimensionality_summary.csv"
    curves_json = output_path / "exp4_dimensionality_copula_curves.json"

    results_df.to_csv(runs_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    with curves_json.open("w", encoding="utf-8") as f:
        json.dump(curves_payload, f, indent=2)

    return runs_csv, summary_csv, curves_json


def main() -> None:
    experience_dir = Path(__file__).resolve().parent
    output_dir = experience_dir / "outputs"

    results_df, summary_df, curves_payload = run_dimension_benchmark()
    runs_csv, summary_csv, curves_json = save_dimension_outputs(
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
