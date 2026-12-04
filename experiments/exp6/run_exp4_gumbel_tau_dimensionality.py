
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import argparse
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

if __package__ in (None, ""):
    import sys

    ROOT = REPO_ROOT
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

from codine_experiment_utils import (
    METHOD_NAME,
    mix_and_standardize,
    publication_config,
    run_codine_on_observations,
)
from copula_target_samplers import sample_target_copula
from experience_4.benchmark_utils import build_base_sources


DEFAULT_D_GRID = (2, 3, 5, 8, 10)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_N_SAMPLES = 20_000
DEFAULT_KENDALL_TAU = 0.30
DEFAULT_NUM_EPOCHS = 1_000
DEFAULT_COND_MAX = 15.0
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
RUNS_CSV = OUTPUT_DIR / "exp4_gumbel_tau030_runs.csv"
SUMMARY_CSV = OUTPUT_DIR / "exp4_gumbel_tau030_summary.csv"


def impose_gumbel_copula(
    base_sources: np.ndarray,
    rng: np.random.Generator,
    kendall_tau: float,
) -> tuple[np.ndarray, dict[str, float | str]]:
    n_samples, n_src = base_sources.shape
    u_np, meta = sample_target_copula(
        size=int(n_samples),
        n_src=int(n_src),
        family="gumbel",
        kendall_tau=float(kendall_tau),
        rng=rng,
    )
    dependent = np.empty_like(base_sources, dtype=np.float64)
    for col in range(int(n_src)):
        sorted_values = np.sort(base_sources[:, col])
        ranks = np.argsort(np.argsort(u_np[:, col], kind="mergesort"), kind="mergesort")
        dependent[:, col] = sorted_values[ranks]
    return dependent, meta


def summarize_pairwise_tau(s_np: np.ndarray) -> dict[str, float]:
    values = []
    for i in range(s_np.shape[1]):
        for j in range(i + 1, s_np.shape[1]):
            values.append(float(kendalltau(s_np[:, i], s_np[:, j]).statistic))
    tau = np.asarray(values, dtype=np.float64)
    return {
        "empirical_tau_mean": float(np.mean(tau)),
        "empirical_tau_std_pairs": float(np.std(tau)),
        "empirical_tau_min": float(np.min(tau)),
        "empirical_tau_max": float(np.max(tau)),
    }


def make_scenario(
    n_src: int,
    seed: int,
    n_samples: int = DEFAULT_N_SAMPLES,
    kendall_tau: float = DEFAULT_KENDALL_TAU,
    cond_max: float = DEFAULT_COND_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    rng = np.random.default_rng(int(seed))
    base_sources = build_base_sources(int(n_samples), int(n_src), rng)
    s_np, copula_meta = impose_gumbel_copula(base_sources, rng, kendall_tau)
    x_np, a_eff_np, a_true_np = mix_and_standardize(s_np, rng, cond_max=float(cond_max))
    meta: dict[str, object] = {
        "source_copula_family": str(copula_meta["family"]),
        "source_copula_param_name": str(copula_meta["param_name"]),
        "source_copula_param": float(copula_meta["param"]),
        "source_copula_kendall_tau": float(copula_meta["kendall_tau"]),
        "mixing_condition_number": float(np.linalg.cond(a_true_np)),
    }
    meta.update(summarize_pairwise_tau(s_np))
    return s_np, x_np, a_eff_np, meta


def gumbel_dimension_config(seed: int, n_samples: int, num_epochs: int, n_src: int):
    cfg = publication_config(
        seed=int(seed),
        n_samples=int(n_samples),
        n_src=int(n_src),
        num_epochs=int(num_epochs),
        high_dim_epochs=int(num_epochs),
        orthogonal_demixing=False,
        checkpoint_selection="target_mmd_plateau",
    )
    return replace(
        cfg,
        num_epochs=int(num_epochs),
        lr_t=1.0e-3,
        lr_b=1.0e-3,
        milestones=(max(1, int(0.7 * num_epochs)),),
        eval_every=max(1, int(num_epochs) // 10),
        checkpoint_min_epoch=max(1, int(num_epochs) // 5),
        checkpoint_mmd_max_samples=min(1024, int(n_samples)),
        checkpoint_mmd_rel_tolerance=0.25,
        use_whitening=True,
        orthogonalize_b=False,
        use_rotation_parameterization=False,
        initial_demixing="identity",
        fastica_algorithm="parallel",
        fastica_fun="logcosh",
        t_steps_per_epoch=3,
    )


def summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    ok = results_df.loc[results_df["status"].eq("ok")].copy()
    metrics = [
        "SNR(dB)",
        "|r|",
        "MSE",
        "Amari",
        "time_total(s)",
        "empirical_tau_mean",
        "empirical_tau_std_pairs",
    ]
    if ok.empty:
        return pd.DataFrame()
    summary = ok.groupby(["Method", "D", "N_samples"])[metrics].agg(["mean", "std", "median"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    counts = ok.groupby(["Method", "D", "N_samples"], as_index=False).size().rename(columns={"size": "runs_ok"})
    return summary.merge(counts, on=["Method", "D", "N_samples"], how="left")


def run_benchmark(
    d_grid: tuple[int, ...] = DEFAULT_D_GRID,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    n_samples: int = DEFAULT_N_SAMPLES,
    kendall_tau: float = DEFAULT_KENDALL_TAU,
    num_epochs: int = DEFAULT_NUM_EPOCHS,
    resume: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if resume and RUNS_CSV.exists():
        rows = pd.read_csv(RUNS_CSV).to_dict("records")
    else:
        rows = []
    completed = {
        (int(row["D"]), int(row["seed"]))
        for row in rows
        if int(row.get("N_samples", -1)) == int(n_samples)
        and math.isclose(float(row.get("target_kendall_tau", np.nan)), float(kendall_tau), abs_tol=1e-12)
        and int(row.get("configured_epochs", -1)) == int(num_epochs)
    }

    total_cases = len(d_grid) * len(seeds)
    for n_src in d_grid:
        for seed in seeds:
            if (int(n_src), int(seed)) in completed:
                print(f"Skipping completed D={n_src}, seed={seed}", flush=True)
                continue
            print(
                f"Running Gumbel Exp.4b: D={n_src}, N={n_samples}, "
                f"tau={kendall_tau:.2f}, seed={seed} ({len(completed)+1}/{total_cases})",
                flush=True,
            )
            s_np, x_np, a_eff_np, scenario_meta = make_scenario(
                n_src=int(n_src),
                seed=int(seed),
                n_samples=int(n_samples),
                kendall_tau=float(kendall_tau),
            )
            cfg = gumbel_dimension_config(int(seed), int(n_samples), int(num_epochs), int(n_src))
            row = run_codine_on_observations(
                x_np,
                s_np,
                a_eff_np,
                seed=int(seed),
                config=cfg,
                method_name=METHOD_NAME,
                target_copula_family="gumbel",
                target_copula_kendall_tau=float(kendall_tau),
                target_reference_size=int(n_samples),
            )
            row.update(
                {
                    "D": int(n_src),
                    "N_samples": int(n_samples),
                    "target_kendall_tau": float(kendall_tau),
                    "configured_epochs": int(num_epochs),
                    "scenario": "gumbel_copula_fixed_tau_dimensionality",
                    **scenario_meta,
                }
            )
            rows.append(row)
            completed.add((int(n_src), int(seed)))
            results_df = pd.DataFrame(rows).sort_values(["D", "seed"]).reset_index(drop=True)
            results_df.to_csv(RUNS_CSV, index=False)
            summarize(results_df).to_csv(SUMMARY_CSV, index=False)
            print(
                f"Finished D={n_src}, seed={seed}: status={row['status']}, "
                f"SNR={row.get('SNR(dB)', np.nan):.3f} dB, "
                f"empirical tau={scenario_meta['empirical_tau_mean']:.4f}",
                flush=True,
            )

    results_df = pd.DataFrame(rows).sort_values(["D", "seed"]).reset_index(drop=True)
    summary_df = summarize(results_df)
    results_df.to_csv(RUNS_CSV, index=False)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    return results_df, summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", nargs="+", type=int, default=list(DEFAULT_D_GRID))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    parser.add_argument("--tau", type=float, default=DEFAULT_KENDALL_TAU)
    parser.add_argument("--epochs", type=int, default=DEFAULT_NUM_EPOCHS)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, summary_df = run_benchmark(
        d_grid=tuple(args.dims),
        seeds=tuple(args.seeds),
        n_samples=int(args.n_samples),
        kendall_tau=float(args.tau),
        num_epochs=int(args.epochs),
        resume=not bool(args.no_resume),
    )
    print("Runs saved to:", RUNS_CSV)
    print("Summary saved to:", SUMMARY_CSV)
    print(summary_df.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
