
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
from repo_bootstrap import REPO_ROOT


import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bss_metrics import require_consistent_metric_versions
from codine_experiment_utils import (
    METHOD_NAME,
    merge_codine_rows,
    publication_config,
    remove_old_copula_dv_rows,
    run_codine_on_observations,
)
from copula_target_samplers import (
    conservative_fgm_limit,
    copula_param_from_kendall_tau,
)


ROOT = REPO_ROOT
DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def _mix_and_standardize(s_np: np.ndarray, rng: np.random.Generator, cond_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from codine_experiment_utils import make_dense_mixing_matrix, standardize_with_params

    a_true = make_dense_mixing_matrix(s_np.shape[1], rng, cond_max=cond_max)
    x_raw = s_np @ a_true.T
    cols = []
    scales = []
    for col in range(x_raw.shape[1]):
        x_col, _, scale = standardize_with_params(x_raw[:, col])
        cols.append(x_col)
        scales.append(scale)
    x_np = np.column_stack(cols).astype(np.float64)
    a_eff = np.diag([1.0 / scale for scale in scales]) @ a_true
    return x_np, a_eff.astype(np.float64), a_true.astype(np.float64)


def _config(
    seed: int,
    n_samples: int,
    n_src: int,
    epochs: int,
    high_d_epochs: int,
    orthogonal_demixing: bool,
    checkpoint_selection: str,
    delay_first_decay: bool,
) -> object:
    config = publication_config(
        seed=seed,
        n_samples=n_samples,
        n_src=n_src,
        num_epochs=epochs,
        high_dim_epochs=high_d_epochs,
        orthogonal_demixing=orthogonal_demixing,
        checkpoint_selection=checkpoint_selection,
    )
    effective_epochs = int(high_d_epochs if n_src > 3 else epochs)
    if delay_first_decay and effective_epochs <= 800:
        config = replace(config, milestones=(int(0.75 * effective_epochs),))
    return config


def _new_row(
    x_np: np.ndarray,
    s_np: np.ndarray,
    a_eff: np.ndarray,
    seed: int,
    epochs: int,
    high_d_epochs: int,
    target_family: str,
    target_param: float | None,
    target_kendall_tau: float | None,
    scenario: str,
    extra: dict[str, object] | None = None,
    return_estimates: bool = False,
    orthogonal_demixing: bool = False,
    checkpoint_selection: str = "final",
    delay_first_decay: bool = False,
    config_overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    config = _config(
        seed,
        len(x_np),
        s_np.shape[1],
        epochs,
        high_d_epochs,
        orthogonal_demixing=orthogonal_demixing,
        checkpoint_selection=checkpoint_selection,
        delay_first_decay=delay_first_decay,
    )
    if config_overrides:
        config = replace(config, **config_overrides)
    row = run_codine_on_observations(
        x_np,
        s_np,
        a_eff,
        seed=seed,
        config=config,
        target_copula_family=target_family,
        target_copula_param=target_param,
        target_copula_kendall_tau=target_kendall_tau,
        return_estimates=return_estimates,

        solver_mode="explicit_pseudo_observations",
    )
    row["scenario"] = scenario
    row["D"] = int(s_np.shape[1])
    row["N_samples"] = int(s_np.shape[0])
    if extra:
        row.update(extra)
    return row


def _aggregate(df: pd.DataFrame, group_cols: list[str], metrics: list[str]) -> pd.DataFrame:
    require_consistent_metric_versions(df.loc[df["status"].eq("ok")])
    rows: list[dict[str, object]] = []
    keys = ["Method", *group_cols]
    for values, group in df.loc[df["status"].eq("ok")].groupby(keys, dropna=False, sort=True):
        if not isinstance(values, tuple):
            values = (values,)
        row = dict(zip(keys, values))
        row["runs_ok"] = int(len(group))
        row["n"] = int(len(group))
        row["ok"] = int(len(group))
        for metric in metrics:
            vals = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{metric}_median"] = float(vals.median())
        for provenance_col in ("meta.metric_version", "meta.solver_mode", "meta.method_version", "meta.objective", "meta.gradient_mode"):
            if provenance_col in group.columns:
                values = group[provenance_col].dropna().astype(str).unique()
                if len(values) == 1:
                    row[provenance_col] = values[0]
        row["historical_method_label"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def _merge_summary(path: Path, refresh: pd.DataFrame, sort_cols: list[str]) -> None:
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    merged = pd.concat([remove_old_copula_dv_rows(old), refresh], ignore_index=True, sort=False)
    try:
        require_consistent_metric_versions(merged)
    except ValueError as exc:
        raise ValueError(
            f"Cannot update {path}: the retained baseline summaries and the new "
            "results use different evaluation protocols. Keep the refresh CSV "
            "separate, reevaluate every retained method, and rebuild the summaries "
            "before merging. The summary file has not been changed."
        ) from exc
    present = [col for col in sort_cols if col in merged.columns]
    if present:
        merged = merged.sort_values(present).reset_index(drop=True)
    merged.to_csv(path, index=False)


def _save_refresh(exp: int, df: pd.DataFrame, merge: bool, run_name: str, summary_name: str, group_cols: list[str]) -> None:
    output_dir = ROOT / "experiments" / {1: "exp1", 2: "exp2", 3: "exp3", 4: "exp6", 5: "exp4", 6: "exp5"}[exp] / "outputs"
    refresh_path = output_dir / f"exp{exp}_codine_refresh_runs.csv"
    df.to_csv(refresh_path, index=False)
    print(f"Saved {refresh_path}")
    if not merge:
        return
    main_path = output_dir / run_name
    merged = merge_codine_rows(main_path, df, [*group_cols, "Method", "seed"])
    time_metric = "time(s)" if "time(s)" in merged.columns else "time_total(s)"
    metrics = [metric for metric in ["SNR(dB)", "|r|", "MSE", "Amari", time_metric] if metric in merged.columns]
    refresh_summary = _aggregate(df, group_cols, metrics)
    _merge_summary(output_dir / summary_name, refresh_summary, [*group_cols, "Method"])


def run_exp1(seeds: tuple[int, ...], epochs: int, high_d_epochs: int, merge: bool) -> None:
    from experience_1.benchmark_utils import build_base_sources

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        s_np = build_base_sources(4000, 2, rng)
        x_np, a_eff, _ = _mix_and_standardize(s_np, rng, 15.0)
        row = _new_row(
            x_np,
            s_np,
            a_eff,
            seed,
            epochs,
            high_d_epochs,
            "independence",
            0.0,
            None,
            "independent",
            orthogonal_demixing=True,
        )
        row["time(s)"] = row["time_total(s)"]
        rows.append(row)
    _save_refresh(1, pd.DataFrame(rows), merge, "exp1_independent_runs.csv", "exp1_independent_summary.csv", [])


def run_exp2(seeds: tuple[int, ...], epochs: int, high_d_epochs: int, merge: bool) -> None:
    from experience_2.benchmark_utils import build_dependent_sources

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        s_np = build_dependent_sources(4000, 2, rng, copula_theta=0.9)
        x_np, a_eff, _ = _mix_and_standardize(s_np, rng, 15.0)
        row = _new_row(
            x_np, s_np, a_eff, seed, epochs, high_d_epochs, "fgm", 0.9, None,
            "dependent_fgm", checkpoint_selection="target_mmd_plateau", delay_first_decay=True,
        )
        row["time(s)"] = row["time_total(s)"]
        rows.append(row)
    _save_refresh(2, pd.DataFrame(rows), merge, "exp2_dependent_runs.csv", "exp2_dependent_summary.csv", [])


def run_exp3(seeds: tuple[int, ...], epochs: int, high_d_epochs: int, merge: bool) -> None:
    from experience_3.benchmark_utils import build_dependent_sources

    rows = []
    for n_samples in (1000, 2000, 5000, 7000):
        for seed in seeds:
            rng = np.random.default_rng(seed)
            s_np = build_dependent_sources(n_samples, 2, rng, copula_theta=0.9)
            x_np, a_eff, _ = _mix_and_standardize(s_np, rng, 15.0)
            rows.append(_new_row(
                x_np, s_np, a_eff, seed, epochs, high_d_epochs, "fgm", 0.9, None,
                "dependent_fgm_scaling", {"N_samples": n_samples},
                checkpoint_selection="target_mmd_plateau", delay_first_decay=True,
            ))
    _save_refresh(3, pd.DataFrame(rows), merge, "exp3_scalability_runs.csv", "exp3_scalability_summary.csv", ["N_samples"])


def run_exp4(seeds: tuple[int, ...], epochs: int, high_d_epochs: int, merge: bool) -> None:
    from experience_4.benchmark_utils import build_dependent_sources

    rows = []
    for n_src in (2, 3, 5, 8, 10):
        n_samples = 4000 if n_src <= 3 else 20000
        theta_limit = conservative_fgm_limit(n_src)
        theta = 0.9 * theta_limit
        if n_src == 2:
            checkpoint_selection = "target_mmd_plateau"
            orthogonal_demixing = False
            config_overrides = {
                "num_epochs": 800,
                "lr_b": 1.0e-3,
                "milestones": (600,),
                "eval_every": 100,
                "checkpoint_min_epoch": 200,
                "initial_demixing": "identity",
            }
        elif n_src == 3:
            checkpoint_selection = "min_target_mmd"
            orthogonal_demixing = True
            config_overrides = {
                "num_epochs": 300,
                "lr_b": 5.0e-6,
                "milestones": (200,),
                "eval_every": 50,
                "checkpoint_min_epoch": 0,
                "initial_demixing": "fastica",
                "fastica_algorithm": "deflation",
                "fastica_fun": "exp",
            }
        else:
            checkpoint_selection = "min_target_mmd"
            orthogonal_demixing = True
            config_overrides = {
                "num_epochs": 600,
                "lr_b": 5.0e-5,
                "milestones": (400,),
                "eval_every": 50,
                "checkpoint_min_epoch": 0,
                "initial_demixing": "fastica",
                "fastica_algorithm": "parallel",
                "fastica_fun": "logcosh",
            }
        for seed in seeds:
            rng = np.random.default_rng(seed)
            s_np = build_dependent_sources(n_samples, n_src, rng, copula_theta=theta)
            x_np, a_eff, _ = _mix_and_standardize(s_np, rng, 15.0)
            rows.append(_new_row(
                x_np, s_np, a_eff, seed, epochs, high_d_epochs, "fgm", theta, None,
                "dependent_fgm_dimensionality",
                {"theta_pair": theta, "theta_limit": theta_limit, "theta_ratio": 0.9},
                orthogonal_demixing=orthogonal_demixing,
                checkpoint_selection=checkpoint_selection,
                config_overrides=config_overrides,
            ))
    _save_refresh(4, pd.DataFrame(rows), merge, "exp4_dimensionality_runs.csv", "exp4_dimensionality_summary.csv", ["D"])


def run_exp5(
    seeds: tuple[int, ...],
    epochs: int,
    high_d_epochs: int,
    merge: bool,
    theta_levels: tuple[float, ...] = (0.0, 0.4, 0.8, 0.95, 1.0),
) -> None:
    from experience_5.benchmark_utils import build_dependent_sources

    rows = []
    for requested in theta_levels:
        effective = 0.999 if requested >= 1.0 else requested
        theta = effective
        for seed in seeds:
            rng = np.random.default_rng(seed)
            s_np = build_dependent_sources(4000, 2, rng, copula_theta=theta)
            x_np, a_eff, _ = _mix_and_standardize(s_np, rng, 15.0)
            rows.append(
                _new_row(
                    x_np,
                    s_np,
                    a_eff,
                    seed,
                    epochs,
                    high_d_epochs,
                    "fgm",
                    theta,
                    None,
                    "dependent_fgm_theta_sensitivity",
                    {
                        "theta_ratio_requested": requested,
                        "theta_ratio_effective": effective,
                        "theta_pair": theta,
                        "theta_limit": 1.0,
                        "theta_clipped_to_boundary": requested >= 1.0,
                    },
                    orthogonal_demixing=requested == 0.0,
                    checkpoint_selection=(
                        "target_mmd_plateau" if requested >= 0.8 else "final"
                    ),
                    delay_first_decay=requested >= 0.8,
                )
            )
    _save_refresh(5, pd.DataFrame(rows), merge, "exp5_theta_sensitivity_runs.csv", "exp5_theta_sensitivity_summary.csv", ["theta_ratio_requested"])


def _exp6_table(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["SNR(dB)", "|r|", "MSE", "Amari", "time_total(s)"]
    parts = []
    for family, group in df.groupby("source_copula_family"):
        summary = _aggregate(group, [], metrics)
        summary.insert(0, "Source copula", str(family).capitalize())
        parts.append(summary)
    overall = _aggregate(df, [], metrics)
    overall.insert(0, "Source copula", "Overall mean")
    return pd.concat([*parts, overall], ignore_index=True, sort=False)


def run_exp6(seeds: tuple[int, ...], epochs: int, high_d_epochs: int, merge: bool) -> None:
    from experience_6.benchmark_utils import SOURCE_PROFILE_TO_INDICES, build_dependent_sources

    rows = []
    for family in ("gaussian", "amh", "gumbel"):
        param = copula_param_from_kendall_tau(family, 0.30, n_src=2)
        for profile in SOURCE_PROFILE_TO_INDICES:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                s_np, meta = build_dependent_sources(4000, profile, rng, family, copula_param=param)
                x_np, a_eff, _ = _mix_and_standardize(s_np, rng, 15.0)
                extra = {
                    "method_N_samples": 4000,
                    "source_profile": profile,
                    "source_copula_family": family,
                    "source_copula_param_name": meta["param_name"],
                    "source_copula_param": float(meta["param"]),
                    "source_copula_kendall_tau": float(meta["kendall_tau"]),
                    "model_copula_family": family,
                    "model_copula_param": float(meta["param"]),
                    "model_copula_kendall_tau": float(meta["kendall_tau"]),
                }
                rows.append(_new_row(
                    x_np, s_np, a_eff, seed, epochs, high_d_epochs, family,
                    float(meta["param"]), None, "dependent_multi_copula_d2", extra,
                ))
    df = pd.DataFrame(rows)
    _save_refresh(6, df, merge, "exp6_multi_copula_runs.csv", "exp6_multi_copula_summary.csv", ["source_copula_family", "source_profile"])
    if merge:
        table = _exp6_table(df)
        for name in ("exp6_table8_matched_summary.csv", "exp6_table8_matched_n4000_summary.csv"):
            _merge_summary(REPO_ROOT / 'experiments/exp5' / "outputs" / name, table, ["Source copula", "Method"])




RUNNERS = {1: run_exp1, 2: run_exp2, 3: run_exp3, 4: run_exp4, 5: run_exp5, 6: run_exp6}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="1,2,3,4,5,6")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--high-d-epochs", type=int, default=1200)
    parser.add_argument("--max-seeds", type=int, default=5)
    parser.add_argument(
        "--merge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Replace stale proposed-method rows in the main CSVs (default: enabled).",
    )
    args = parser.parse_args()

    experiments = [int(value) for value in args.experiments.split(",") if value.strip()]
    seeds = DEFAULT_SEEDS[: max(1, int(args.max_seeds))]
    for exp in experiments:
        print(f"\n=== Refreshing Exp. {exp} with actual {METHOD_NAME} ===")
        RUNNERS[exp](seeds, int(args.epochs), int(args.high_d_epochs), bool(args.merge))


if __name__ == "__main__":
    main()
