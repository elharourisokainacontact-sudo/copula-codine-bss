
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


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

    from experience_3.benchmark_utils import (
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

DEFAULT_N_GRID = (1000, 2000, 5000, 7000)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_N_SRC = 2
DEFAULT_COND_MAX = 15.0
DEFAULT_COPULA_THETA = 0.90
DEFAULT_SCENARIO = "dependent_fgm_scaling"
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


def _warmup_copula_dv(
    n_src: int,
    cond_max: float,
    copula_theta_sources: float,
    copula_theta_model: float,
) -> None:
    scenario = make_dependent_scenario_nd(
        n_samples=128,
        n_src=n_src,
        seed=123456,
        cond_max=cond_max,
        copula_theta=copula_theta_sources,
    )
    x_dv_np, _, _, _ = whiten_observations_np(scenario["X_np"], scenario["A_eff_np"])
    run_copula_dv(
        x_dv_np,
        scenario["S_np"],
        theta_pair=float(copula_theta_model),
        copula_theta_pair=float(copula_theta_model),
        num_epochs=1,
        batch_size=64,
        hidden_dim=16,
        lr=1e-3,
        verbose=False,
    )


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


def _build_result_row(
    method_name: str,
    n_samples: int,
    seed: int,
    preprocess: str,
    status: str,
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
        "N_samples": int(n_samples),
        "seed": int(seed),
        "scenario": DEFAULT_SCENARIO,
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


def run_single_scaling_case(
    n_samples: int,
    seed: int,
    n_src: int = DEFAULT_N_SRC,
    cond_max: float = DEFAULT_COND_MAX,
    copula_theta_sources: float = DEFAULT_COPULA_THETA,
    copula_theta_model: float = DEFAULT_COPULA_THETA,
    keziou_config: dict[str, object] | None = None,
    copula_dv_config: dict[str, object] | None = None,
    keziou_max_internal_gb: float | None = 2.0,
    attempt_unsafe_keziou: bool = False,
    whiten_keziou_input: bool = DEFAULT_WHITEN_KEZIOU_INPUT,
    include_keziou: bool = True,
    include_copula_dv: bool = True,
    include_ccca: bool = False,
    ccca_config: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    scenario = make_dependent_scenario_nd(
        n_samples=n_samples,
        n_src=n_src,
        seed=seed,
        cond_max=cond_max,
        copula_theta=copula_theta_sources,
    )

    s_np = scenario["S_np"]
    x_np = scenario["X_np"]
    a_eff_np = scenario["A_eff_np"]

    rows: list[dict[str, object]] = []

    keziou_cfg = dict(DEFAULT_KEZIOU_CONFIG if keziou_config is None else keziou_config)
    copula_dv_cfg = dict(DEFAULT_COPULA_DV_CONFIG if copula_dv_config is None else copula_dv_config)

    estimated_gb = estimate_keziou_internal_gb(n_samples, n_src)
    keziou_preprocess = "standardized+whitened" if whiten_keziou_input else "standardized"
    should_skip_keziou = (
        keziou_max_internal_gb is not None
        and estimated_gb > float(keziou_max_internal_gb)
        and not attempt_unsafe_keziou
    )

    if include_keziou and should_skip_keziou:
        rows.append(
            _build_result_row(
                "Keziou 2014 (FGM theta>0)",
                n_samples,
                seed,
                preprocess=keziou_preprocess,
                status="skipped_guard",
                estimated_keziou_internal_gb=estimated_gb,
                error_type="GuardSkip",
                error_message=(
                    f"Estimated dense temporary footprint {estimated_gb:.2f} GB exceeds "
                    f"guard {float(keziou_max_internal_gb):.2f} GB."
                ),
                extra_meta={
                    "theta_pair": float(copula_theta_model),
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
                theta_pair=float(copula_theta_model),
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
                    n_samples,
                    seed,
                    preprocess=keziou_preprocess,
                    status="ok",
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
                    n_samples,
                    seed,
                    preprocess=keziou_preprocess,
                    status="error",
                    estimated_keziou_internal_gb=estimated_gb,
                    total_elapsed=total_elapsed,
                    preprocess_elapsed=keziou_preprocess_elapsed,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    extra_meta={
                        "theta_pair": float(copula_theta_model),
                    },
                )
            )

    if include_ccca:
        rows.append(evaluate_ccca_case(x_np,s_np,a_eff_np,'fgm',
            dict(seed=int(seed),scenario=DEFAULT_SCENARIO,N_samples=int(n_samples),
                 source_theta=float(copula_theta_sources)),ccca_config))

    if include_copula_dv:
        total_t0 = time.perf_counter()
        x_dv_np, a_dv_np, _, _ = whiten_observations_np(x_np, a_eff_np)
        preprocess_elapsed = time.perf_counter() - total_t0
        try:
            copula_run = run_copula_dv(
                x_dv_np,
                s_np,
                theta_pair=float(copula_theta_model),
                copula_theta_pair=float(copula_theta_model),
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
                    n_samples,
                    seed,
                    preprocess="standardized+whitened",
                    status="ok",
                    total_elapsed=total_elapsed,
                    core_elapsed=float(copula_run["elapsed"]),
                    preprocess_elapsed=preprocess_elapsed,
                    metrics=metrics,
                    extra_meta=copula_run.get("meta"),
                )
            )
        except Exception as exc:  
            total_elapsed = time.perf_counter() - total_t0
            rows.append(
                _build_result_row(
                    "Copula DV (FGM theta>0)",
                    n_samples,
                    seed,
                    preprocess="standardized+whitened",
                    status="error",
                    total_elapsed=total_elapsed,
                    preprocess_elapsed=preprocess_elapsed,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    extra_meta={
                        "theta_pair": float(copula_theta_model),
                        "copula_theta_pair": float(copula_theta_model),
                    },
                )
            )

    return rows


def summarize_scalability(results_df: pd.DataFrame) -> pd.DataFrame:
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
        summary_df = pd.DataFrame(columns=["Method", "N_samples"])
    else:
        summary_parts = []
        grouped = ok_df.groupby(["Method", "N_samples"], sort=True)
        for (method_name, n_samples), group in grouped:
            row: dict[str, object] = {
                "Method": method_name,
                "N_samples": int(n_samples),
            }
            for metric in metric_cols:
                values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=np.float64)
                values = values[np.isfinite(values)]
                n_ok = int(values.size)
                mean = float(np.mean(values)) if n_ok else np.nan
                std = float(np.std(values, ddof=1)) if n_ok > 1 else np.nan
                median = float(np.median(values)) if n_ok else np.nan
                se = float(std / np.sqrt(n_ok)) if n_ok > 1 and np.isfinite(std) else np.nan
                ci_delta = float(1.96 * se) if np.isfinite(se) else np.nan

                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
                row[f"{metric}_median"] = median
                row[f"{metric}_n"] = n_ok
                row[f"{metric}_se"] = se
                row[f"{metric}_ci95_low"] = mean - ci_delta if np.isfinite(ci_delta) else np.nan
                row[f"{metric}_ci95_high"] = mean + ci_delta if np.isfinite(ci_delta) else np.nan
            summary_parts.append(row)
        summary_df = pd.DataFrame(summary_parts)

    summary_df["meta.metric_version"] = summary_metric_version(ok_df)

    status_df = (
        results_df.groupby(["Method", "N_samples", "status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    if summary_df.empty:
        return status_df

    return summary_df.merge(status_df, on=["Method", "N_samples"], how="left")


def fit_scaling_exponents(results_df: pd.DataFrame, time_col: str = "time_total(s)") -> pd.DataFrame:
    ok_df = results_df.loc[(results_df["status"] == "ok") & np.isfinite(results_df[time_col])].copy()
    records: list[dict[str, object]] = []

    for method_name, method_df in ok_df.groupby("Method"):
        medians = method_df.groupby("N_samples")[time_col].median().reset_index()
        medians = medians.loc[medians[time_col] > 0.0].copy()
        slope = np.nan
        intercept = np.nan
        if len(medians) >= 2:
            slope, intercept = np.polyfit(np.log10(medians["N_samples"]), np.log10(medians[time_col]), deg=1)
        records.append(
            {
                "Method": method_name,
                "n_points": int(len(medians)),
                "loglog_slope": float(slope) if np.isfinite(slope) else np.nan,
                "loglog_intercept": float(intercept) if np.isfinite(intercept) else np.nan,
            }
        )

    return pd.DataFrame(records)


def run_scalability_benchmark(
    n_grid: list[int] | tuple[int, ...] = DEFAULT_N_GRID,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
    n_src: int = DEFAULT_N_SRC,
    cond_max: float = DEFAULT_COND_MAX,
    copula_theta_sources: float = DEFAULT_COPULA_THETA,
    copula_theta_model: float | None = None,
    keziou_config: dict[str, object] | None = None,
    copula_dv_config: dict[str, object] | None = None,
    keziou_max_internal_gb: float | None = 2.0,
    attempt_unsafe_keziou: bool = False,
    whiten_keziou_input: bool = DEFAULT_WHITEN_KEZIOU_INPUT,
    include_keziou: bool = True,
    include_copula_dv: bool = True,
    include_ccca: bool = False,
    ccca_config: dict[str, object] | None = None,
    warmup_copula_dv: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    copula_theta_model_use = copula_theta_sources if copula_theta_model is None else float(copula_theta_model)
    theta_limit = fgm_theta_limit(n_src)
    if abs(copula_theta_sources) >= theta_limit:
        raise ValueError(f"copula_theta_sources must satisfy abs(theta) < {theta_limit:.6f}.")
    if abs(copula_theta_model_use) >= theta_limit:
        raise ValueError(f"copula_theta_model must satisfy abs(theta) < {theta_limit:.6f}.")

    if warmup_copula_dv and include_copula_dv:
        if verbose:
            print("Running untimed Copula DV warm-up...")
        _warmup_copula_dv(
            n_src=int(n_src),
            cond_max=float(cond_max),
            copula_theta_sources=float(copula_theta_sources),
            copula_theta_model=float(copula_theta_model_use),
        )

    all_rows: list[dict[str, object]] = []
    for n_samples in n_grid:
        for seed in seeds:
            if verbose:
                print(f"Running N={int(n_samples)} seed={int(seed)}...")
            rows = run_single_scaling_case(
                n_samples=int(n_samples),
                seed=int(seed),
                n_src=int(n_src),
                cond_max=float(cond_max),
                copula_theta_sources=float(copula_theta_sources),
                copula_theta_model=float(copula_theta_model_use),
                keziou_config=keziou_config,
                copula_dv_config=copula_dv_config,
                keziou_max_internal_gb=keziou_max_internal_gb,
                attempt_unsafe_keziou=bool(attempt_unsafe_keziou),
                whiten_keziou_input=bool(whiten_keziou_input),
                include_keziou=bool(include_keziou),
                include_copula_dv=bool(include_copula_dv),
                include_ccca=bool(include_ccca),
                ccca_config=ccca_config,
            )
            all_rows.extend(rows)

    results_df = pd.DataFrame(all_rows)
    if not results_df.empty:
        results_df = results_df.sort_values(["N_samples", "Method", "seed"]).reset_index(drop=True)

    summary_df = summarize_scalability(results_df)
    scaling_df = fit_scaling_exponents(results_df)
    return results_df, summary_df, scaling_df


def save_scalability_outputs(
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    scaling_df: pd.DataFrame,
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    runs_csv = output_path / "exp3_scalability_runs.csv"
    summary_csv = output_path / "exp3_scalability_summary.csv"
    scaling_csv = output_path / "exp3_scalability_slopes.csv"

    results_df.to_csv(runs_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    scaling_df.to_csv(scaling_csv, index=False)
    return runs_csv, summary_csv, scaling_csv


def main() -> None:
    experience_dir = Path(__file__).resolve().parent
    output_dir = experience_dir / "outputs"

    results_df, summary_df, scaling_df = run_scalability_benchmark(include_ccca=True)
    runs_csv, summary_csv, scaling_csv = save_scalability_outputs(
        results_df,
        summary_df,
        scaling_df,
        output_dir=output_dir,
    )

    print()
    print("Results saved to:", runs_csv)
    print("Summary saved to:", summary_csv)
    print("Scaling slopes saved to:", scaling_csv)


if __name__ == "__main__":
    main()
