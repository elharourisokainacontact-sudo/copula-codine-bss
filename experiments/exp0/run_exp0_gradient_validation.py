
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    import sys

    ROOT = REPO_ROOT
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

from copula_codine_bss_demo import (
    CodineNet,
    codine_kl_objective,
    explicit_b_gradient,
    generate_two_source_problem,
    get_device,
    normal_cdf,
    silverman_bandwidth,
)
from copula_target_samplers import sample_target_copula


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def surrogate_objective(
    net: CodineNet,
    x_batch: torch.Tensor,
    b_matrix: torch.Tensor,
    target_uv: torch.Tensor,
    bandwidths: torch.Tensor,
) -> torch.Tensor:
    y = x_batch @ b_matrix.T
    pseudo_columns = []
    for col in range(y.shape[1]):
        z = (y[:, col, None] - y[None, :, col]) / bandwidths[col]
        pseudo_columns.append(normal_cdf(z).mean(dim=1).clamp(1e-4, 1.0 - 1e-4))
    uv_joint = torch.stack(pseudo_columns, dim=1)
    return codine_kl_objective(net, uv_joint, target_uv)


def finite_difference_gradient(
    objective_fn,
    b_matrix: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    grad = torch.zeros_like(b_matrix)
    for i in range(b_matrix.shape[0]):
        for j in range(b_matrix.shape[1]):
            delta = torch.zeros_like(b_matrix)
            delta[i, j] = eps
            plus = objective_fn(b_matrix + delta)
            minus = objective_fn(b_matrix - delta)
            grad[i, j] = (plus - minus) / (2.0 * eps)
    return grad


def run_gradient_validation(
    seeds: tuple[int, ...] = (0, 1, 2),
    n_samples: int = 512,
    batch_size: int = 256,
    hidden_dim: int = 32,
    eps_grid: tuple[float, ...] = (1e-2, 3e-3, 1e-3),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    start = time.perf_counter()
    device = get_device()
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    for seed in seeds:
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        np.random.seed(int(seed))
        _, x_np, _ = generate_two_source_problem(n_samples=n_samples, seed=int(seed))
        x_batch = torch.tensor(x_np[:batch_size], dtype=torch.float64, device=device)

        b0 = torch.tensor(
            [[0.93, -0.36], [0.36, 0.93]],
            dtype=torch.float64,
            device=device,
        )
        net = CodineNet(input_dim=x_batch.shape[1], hidden_dim=hidden_dim).double().to(device)
        target_uv_np, _ = sample_target_copula(
            batch_size,
            n_src=x_batch.shape[1],
            family="fgm",
            param=0.5,
            seed=1000 + int(seed),
        )
        target_uv = torch.tensor(target_uv_np, dtype=torch.float64, device=device)
        with torch.no_grad():
            y0 = x_batch @ b0.T
            bandwidths = torch.stack([silverman_bandwidth(y0[:, col]) for col in range(y0.shape[1])])
        _, grad_explicit = explicit_b_gradient(net, x_batch, b0)

        for eps in eps_grid:
            objective_fn = lambda b: surrogate_objective(net, x_batch, b, target_uv, bandwidths)
            grad_fd = finite_difference_gradient(objective_fn, b0, eps=float(eps))
            abs_error = torch.linalg.norm(grad_explicit - grad_fd).item()
            rel_error = abs_error / (torch.linalg.norm(grad_fd).item() + 1e-12)
            rows.append(
                {
                    "Method": "Copula-CODINE BSS",
                    "seed": int(seed),
                    "N_samples": int(n_samples),
                    "batch_size": int(batch_size),
                    "hidden_dim": int(hidden_dim),
                    "finite_difference_eps": float(eps),
                    "absolute_gradient_error": float(abs_error),
                    "relative_gradient_error": float(rel_error),
                    "explicit_grad_norm": float(torch.linalg.norm(grad_explicit).item()),
                    "finite_difference_grad_norm": float(torch.linalg.norm(grad_fd).item()),
                    "gradient_scope": "CODINE KL on smoothed pseudo-observations (fixed bandwidth)",
                    "meta.device": str(device),
                    "meta.device_name": device_name,
                    "status": "ok",
                }
            )

    results_df = pd.DataFrame(rows)
    summary_df = (
        results_df.groupby(["Method", "finite_difference_eps"], as_index=False)
        .agg(
            runs_ok=("status", "size"),
            relative_gradient_error_mean=("relative_gradient_error", "mean"),
            relative_gradient_error_std=("relative_gradient_error", "std"),
            relative_gradient_error_median=("relative_gradient_error", "median"),
            absolute_gradient_error_mean=("absolute_gradient_error", "mean"),
            absolute_gradient_error_std=("absolute_gradient_error", "std"),
            elapsed_total_s=("relative_gradient_error", lambda _: time.perf_counter() - start),
        )
        .sort_values("finite_difference_eps")
        .reset_index(drop=True)
    )
    return results_df, summary_df


def save_outputs(
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = output_dir / "exp0_gradient_validation_runs.csv"
    summary_csv = output_dir / "exp0_gradient_validation_summary.csv"
    results_df.to_csv(runs_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    return runs_csv, summary_csv


def main() -> None:
    results_df, summary_df = run_gradient_validation()
    runs_csv, summary_csv = save_outputs(results_df, summary_df)
    print("Results saved to:", runs_csv)
    print("Summary saved to:", summary_csv)
    print(summary_df.round(8).to_string(index=False))


if __name__ == "__main__":
    main()
