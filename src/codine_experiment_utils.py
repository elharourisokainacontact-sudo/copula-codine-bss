
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
from repo_bootstrap import REPO_ROOT


from bss_metrics import metric_fields, retain_evaluation, require_consistent_metric_versions

import time
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from copula_codine_bss_demo import (
    TrainConfig,
    evaluate_demixing,
    get_device,
    pca_whiten,
    train_coupled_codine_bss,
    train_codine_bss,
)
from copula_target_samplers import sample_target_copula


METHOD_NAME = "Copula-CODINE BSS"
CODINE_METHOD_VERSION = "codine-kl-explicit-pobs-v2"
CODINE_OBJECTIVE = "KL Fenchel: E_output[T(U)] - E_target[exp(T(V)-1)]"
LEGACY_COUPLED_METHOD_NAME = "Copula-CODINE (legacy coupling ablation)"
OLD_COPULA_DV_NAMES = (
    "Copula DV",
    "Copula-DV",
    "Copula DV (FGM theta>0)",
    "Copula DV (theta=0)",
    "Copula DV (Gaussian)",
    "Copula-DV BSS (Gaussian)",
)


DEFAULT_FAST_CODINE_CONFIG = TrainConfig(
    n_samples=1200,
    batch_size=256,
    num_epochs=220,
    lr_t=2.0e-4,
    lr_b=2.0e-4,
    milestones=(160, 200),
    lr_gamma=0.2,
    hidden_dim=48,
    eval_every=55,
    seed=0,
    use_whitening=True,
    orthogonalize_b=False,
    use_rotation_parameterization=False,
    t_steps_per_epoch=2,
    b_grad_ema_decay=0.9,
    b_eval_ema_decay=0.96,
    plot_smoothing_alpha=0.2,
)


def standardize_with_params(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    mu = float(np.mean(x))
    sd = float(np.std(x) + 1e-12)
    return (x - mu) / sd, mu, sd


def make_dense_mixing_matrix(
    n_src: int,
    rng: np.random.Generator,
    cond_max: float = 20.0,
    max_tries: int = 256,
) -> np.ndarray:
    for _ in range(max_tries):
        mixing = np.eye(n_src, dtype=np.float64) + 0.45 * rng.uniform(-1.0, 1.0, size=(n_src, n_src))
        diag_boost = 1.0 + 0.25 * rng.uniform(-1.0, 1.0, size=n_src)
        np.fill_diagonal(mixing, diag_boost)
        cond = np.linalg.cond(mixing)
        if np.isfinite(cond) and cond < cond_max:
            return mixing.astype(np.float64)
    raise RuntimeError(f"Could not build a well-conditioned {n_src}x{n_src} mixing matrix.")


def mix_and_standardize(
    s_np: np.ndarray,
    rng: np.random.Generator,
    cond_max: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_src = int(s_np.shape[1])
    a_true_np = make_dense_mixing_matrix(n_src, rng, cond_max=cond_max)
    x_raw = (s_np @ a_true_np.T).astype(np.float64)

    x_cols = []
    sds = []
    for j in range(n_src):
        xj, _, sdj = standardize_with_params(x_raw[:, j])
        x_cols.append(xj)
        sds.append(sdj)

    x_np = np.column_stack(x_cols).astype(np.float64)
    d_mat = np.diag([1.0 / sd for sd in sds]).astype(np.float64)
    a_eff_np = (d_mat @ a_true_np).astype(np.float64)
    return x_np, a_eff_np, a_true_np


def add_awgn_to_target_snr(
    signal_np: np.ndarray,
    target_snr_db: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    signal_power = float(np.mean(signal_np**2))
    if np.isinf(float(target_snr_db)):
        return signal_np.copy(), float("inf")
    target_noise_power = signal_power / (10.0 ** (float(target_snr_db) / 10.0))
    noise = rng.standard_normal(signal_np.shape).astype(np.float64)
    noise *= np.sqrt(target_noise_power / (float(np.mean(noise**2)) + 1e-12))
    empirical = 10.0 * np.log10((signal_power + 1e-12) / (float(np.mean(noise**2)) + 1e-12))
    return (signal_np + noise).astype(np.float64), float(empirical)


def fast_config(
    seed: int,
    n_samples: int,
    num_epochs: int = 220,
    batch_size: int = 256,
    hidden_dim: int = 48,
    use_whitening: bool = True,
    orthogonalize_b: bool = False,
    use_rotation_parameterization: bool = False,
    t_steps_per_epoch: int = 2,
) -> TrainConfig:
    eval_every = max(1, num_epochs // 4)
    milestones = tuple(m for m in (int(0.7 * num_epochs), int(0.9 * num_epochs)) if m > 0)
    return replace(
        DEFAULT_FAST_CODINE_CONFIG,
        n_samples=int(n_samples),
        num_epochs=int(num_epochs),
        batch_size=int(min(batch_size, n_samples)),
        hidden_dim=int(hidden_dim),
        eval_every=int(eval_every),
        milestones=milestones,
        seed=int(seed),
        use_whitening=bool(use_whitening),
        orthogonalize_b=bool(orthogonalize_b),
        use_rotation_parameterization=bool(use_rotation_parameterization),
        t_steps_per_epoch=int(t_steps_per_epoch),
    )


def publication_config(
    seed: int,
    n_samples: int,
    n_src: int,
    num_epochs: int = 800,
    high_dim_epochs: int = 1200,
    orthogonal_demixing: bool = False,
    checkpoint_selection: str = "final",
) -> TrainConfig:
    effective_epochs = int(high_dim_epochs if int(n_src) > 3 else num_epochs)
    config = fast_config(
        seed=int(seed),
        n_samples=int(n_samples),
        num_epochs=effective_epochs,
        batch_size=min(1024, int(n_samples)),
        hidden_dim=128,
        use_whitening=True,
        orthogonalize_b=bool(orthogonal_demixing),
        use_rotation_parameterization=bool(orthogonal_demixing and int(n_src) == 2),
        t_steps_per_epoch=3,
    )
    milestones = (300, 800) if effective_epochs > 800 else (300,)
    return replace(
        config,
        lr_t=1.0e-3,
        lr_b=1.0e-3,
        milestones=milestones,
        lr_gamma=0.1,
        eval_every=max(1, effective_epochs // 8),
        checkpoint_selection=str(checkpoint_selection),
        checkpoint_mmd_max_samples=min(1024, int(n_samples)),
    )


def run_codine_on_observations(
    x_np: np.ndarray,
    s_np: np.ndarray,
    a_eff_np: np.ndarray,
    seed: int = 0,
    config: TrainConfig | None = None,
    method_name: str = METHOD_NAME,
    preprocess_label: str | None = None,
    target_copula_family: str = "independence",
    target_copula_param: float | None = None,
    target_copula_kendall_tau: float | None = None,
    target_reference_size: int | None = None,
    return_estimates: bool = False,
    solver_mode: str = "explicit_pseudo_observations",
) -> dict[str, object]:
    valid_solver_modes = {"explicit_pseudo_observations", "target_copula_coupling"}
    if solver_mode not in valid_solver_modes:
        raise ValueError(f"Unknown Copula-CODINE solver_mode: {solver_mode!r}.")
    if solver_mode != "explicit_pseudo_observations" and method_name == METHOD_NAME:
        raise ValueError(
            "The proposed-method label 'Copula-CODINE BSS' is reserved for "
            "solver_mode='explicit_pseudo_observations'. Use a distinct ablation "
            f"label such as {LEGACY_COUPLED_METHOD_NAME!r} for the legacy coupling solver."
        )
    cfg = config or fast_config(seed=seed, n_samples=x_np.shape[0])
    cfg = replace(cfg, seed=int(seed), n_samples=int(x_np.shape[0]))

    total_t0 = time.perf_counter()
    try:
        if cfg.use_whitening:
            x_train_np, w_white = pca_whiten(x_np)
            a_model_np = (w_white @ a_eff_np).astype(np.float64)
            preprocess = preprocess_label or "standardized+whitened"
        else:
            x_train_np = x_np.astype(np.float64)
            w_white = np.eye(x_np.shape[1], dtype=np.float64)
            a_model_np = a_eff_np.astype(np.float64)
            preprocess = preprocess_label or "standardized"

        reference_size = int(target_reference_size or max(4096, x_np.shape[0]))
        reference_uv_np, target_meta = sample_target_copula(
            size=reference_size,
            n_src=int(s_np.shape[1]),
            family=target_copula_family,
            param=target_copula_param,
            kendall_tau=target_copula_kendall_tau,
            seed=100000 + int(seed),
        )
        if solver_mode == "target_copula_coupling":
            y_best, b_best, history = train_coupled_codine_bss(
                x_train_np,
                s_np,
                a_model_np,
                cfg,
                reference_uv_np=reference_uv_np,
            )
        elif solver_mode == "explicit_pseudo_observations":
            y_best, b_best, history = train_codine_bss(
                x_train_np,
                s_np,
                a_model_np,
                cfg,
                reference_uv_np=reference_uv_np,
            )
        total_elapsed = time.perf_counter() - total_t0
        w_full = (b_best @ w_white).astype(np.float64)
        metrics = evaluate_demixing(y_best, s_np, w_full, a_eff_np)

        result = {
            "Method": method_name,
            **metric_fields(metrics),
            "meta.evaluation_artifact": retain_evaluation(method_name, y_best, s_np, w_full, a_eff_np),
            "seed": int(seed),
            "status": "ok",
            "preprocess": preprocess,
            "time_total(s)": float(total_elapsed),
            "time_core(s)": float(history.get("elapsed_sec", total_elapsed)),
            "SNR(dB)": float(metrics["mean_snr_db"]),
            "|r|": float(metrics["mean_abs_corr"]),
            "MSE": float(metrics["mean_mse"]),
            "Amari": float(metrics["amari"]),
            "perm": metrics["perm"],
            "meta.num_epochs": int(cfg.num_epochs),
            "meta.batch_size": int(cfg.batch_size),
            "meta.hidden_dim": int(cfg.hidden_dim),
            "meta.t_steps_per_epoch": int(cfg.t_steps_per_epoch),
            "meta.lr_T": float(cfg.lr_t),
            "meta.lr_B": float(cfg.lr_b),
            "meta.use_whitening": bool(cfg.use_whitening),
            "meta.orthogonalize_b": bool(cfg.orthogonalize_b),
            "meta.use_rotation_parameterization": bool(cfg.use_rotation_parameterization),
            "meta.initial_demixing": str(cfg.initial_demixing),
            "meta.fastica_algorithm": str(cfg.fastica_algorithm),
            "meta.fastica_fun": str(cfg.fastica_fun),
            "meta.solver_mode": str(solver_mode),
            "meta.gradient_mode": str(history.get("gradient_mode", "explicit pseudo-observation gradient")),
            "meta.device": str(history.get("device", get_device())),
            "meta.device_name": str(history.get("device_name", "")),
            "meta.method_version": CODINE_METHOD_VERSION,
            "meta.objective": CODINE_OBJECTIVE,
            "meta.best_mean_snr_db": float(history["best_eval"]["mean_snr_db"]),
            "meta.checkpoint_selection": str(history.get("selection_rule", "fixed final epoch")),
            "meta.selected_epoch": int(history.get("selected_epoch", cfg.num_epochs)),
            "meta.selected_target_mmd2": float(history.get("selected_mmd2", np.nan)),
            "meta.checkpoint_mmd_rel_tolerance": float(cfg.checkpoint_mmd_rel_tolerance),
            "meta.target_copula_family": str(target_meta["family"]),
            "meta.target_copula_param": float(target_meta["param"]),
            "meta.target_reference_size": int(reference_size),
            "historical_method_label": "",
        }
        if return_estimates:
            result["_Y"] = y_best
            result["_W"] = w_full
        return result
    except Exception as exc:  
        return {
            "Method": method_name,
            "seed": int(seed),
            "status": "error",
            "preprocess": preprocess_label or ("standardized+whitened" if cfg.use_whitening else "standardized"),
            "time_total(s)": float(time.perf_counter() - total_t0),
            "time_core(s)": np.nan,
            "SNR(dB)": np.nan,
            "|r|": np.nan,
            "MSE": np.nan,
            "Amari": np.nan,
            "perm": None,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }


def summarize_runs(
    results_df: pd.DataFrame,
    group_cols: Iterable[str] = (),
    time_col: str = "time_total(s)",
) -> pd.DataFrame:
    group_cols = list(group_cols)
    if results_df.empty:
        return pd.DataFrame(columns=["Method", *group_cols])

    ok_df = (results_df.loc[results_df["status"].eq("ok")].copy()
             if "status" in results_df.columns else results_df.copy())
    require_consistent_metric_versions(ok_df)
    if ok_df.empty:
        return (
            results_df.groupby(["Method", *group_cols, "status"], dropna=False)
            .size()
            .reset_index(name="runs")
        )

    metric_cols = [col for col in ["SNR(dB)", "|r|", "MSE", "Amari", time_col, "time_core(s)"] if col in ok_df.columns]
    rows: list[dict[str, object]] = []
    for keys, group in ok_df.groupby(["Method", *group_cols], sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {name: value for name, value in zip(["Method", *group_cols], keys)}
        row["runs_ok"] = int(len(group))
        for metric in metric_cols:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_median"] = float(values.median())
        for provenance_col in ("meta.metric_version", "meta.solver_mode", "meta.method_version", "meta.objective", "meta.gradient_mode"):
            if provenance_col in group.columns:
                values = group[provenance_col].dropna().astype(str).unique()
                if len(values) == 1:
                    row[provenance_col] = values[0]
        rows.append(row)
    return pd.DataFrame(rows)


def remove_old_copula_dv_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "Method" not in df.columns:
        return df.copy()
    method = df["Method"].astype(str)
    mask = method.str.contains("Copula[- ]?DV|Copula DV", case=False, regex=True)
    mask |= method.eq(METHOD_NAME)
    mask |= method.eq(LEGACY_COUPLED_METHOD_NAME)
    if "meta.solver_mode" in df.columns:
        mask |= df["meta.solver_mode"].fillna("").astype(str).eq("target_copula_coupling")
    if "historical_method_label" in df.columns:
        historical = df["historical_method_label"].fillna("").astype(str)
        mask |= historical.str.contains("Copula[- ]?DV|Copula DV", case=False, regex=True)
    return df.loc[~mask].copy()


def merge_codine_rows(existing_csv: Path, codine_df: pd.DataFrame, sort_cols: list[str]) -> pd.DataFrame:
    if existing_csv.exists():
        old_df = pd.read_csv(existing_csv)
        merged = pd.concat([remove_old_copula_dv_rows(old_df), codine_df], ignore_index=True, sort=False)
    else:
        merged = codine_df.copy()
    comparable = merged.loc[merged["status"].fillna("ok").eq("ok")] if "status" in merged.columns else merged
    require_consistent_metric_versions(comparable)
    present_sort_cols = [col for col in sort_cols if col in merged.columns]
    if present_sort_cols:
        merged = merged.sort_values(present_sort_cols).reset_index(drop=True)
    existing_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(existing_csv, index=False)
    return merged
