from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from repo_bootstrap import REPO_ROOT


import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

METRIC_VERSION = "centered-reference-ls-v1"
ROOT = REPO_ROOT


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError(f"{name} must contain at least two samples and one channel")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    return array


def _center_pair(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y, s = _matrix(y, "estimate"), _matrix(s, "reference")
    if y.shape != s.shape:
        raise ValueError("Estimate and reference shapes must agree")
    y, s = y - y.mean(axis=0), s - s.mean(axis=0)
    if np.any(np.sum(s * s, axis=0) == 0):
        raise ValueError("A constant reference source has undefined recovery metrics")
    return y, s


def _normalized_columns(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    scale = np.max(np.abs(array), axis=0)
    scaled = np.divide(array, scale, out=np.zeros_like(array), where=scale != 0)
    norm = np.linalg.norm(scaled, axis=0)
    unit = np.divide(scaled, norm, out=np.zeros_like(array), where=norm != 0)
    return unit, scale * norm


def align_perm(y_est: np.ndarray, s_ref: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    y, s = _center_pair(y_est, s_ref)
    yu, _ = _normalized_columns(y)
    su, _ = _normalized_columns(s)
    scores = np.clip(np.abs(yu.T @ su), 0.0, 1.0)
    rows, cols = linear_sum_assignment(-scores)
    perm = np.empty(s.shape[1], dtype=int)
    perm[cols] = rows
    return _matrix(y_est, "estimate")[:, perm], tuple(int(i) for i in perm)


def _source_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    yc, sc = _center_pair(y, s)
    if yc.shape[1] != 1:
        raise ValueError("Scalar metrics require one source at a time")
    yu, yn = _normalized_columns(yc)
    su, _ = _normalized_columns(sc)
    projection = float(np.sum(yu * sc))
    fitted = yu * projection
    residual = sc - fitted
    variance = float(np.mean(sc * sc))
    mse = float(np.mean(residual * residual))
    abs_corr = float(np.clip(abs(np.sum(yu * su)), 0.0, 1.0))
    beta = projection / float(yn[0]) if yn[0] != 0 else 0.0
    snr = float("inf") if mse == 0 else float(10 * (np.log10(variance) - np.log10(mse)))
    return {"variance": variance, "mse": mse, "abs_corr": abs_corr,
            "snr_db": snr, "beta": beta,
            "mse_identity": variance * (1 - abs_corr ** 2),
            "estimate_variance": float(np.mean(yc * yc))}


def corr_abs(y: np.ndarray, s: np.ndarray) -> float:
    return _source_metrics(y, s)["abs_corr"]


def mse_scaled(y: np.ndarray, s: np.ndarray) -> float:
    return _source_metrics(y, s)["mse"]


def snr_db(y: np.ndarray, s: np.ndarray) -> float:
    return _source_metrics(y, s)["snr_db"]


def evaluate_sources(y_est: np.ndarray, s_ref: np.ndarray) -> dict:
    y, perm = align_perm(y_est, s_ref)
    s = _matrix(s_ref, "reference")
    per_source = [_source_metrics(y[:, i], s[:, i]) for i in range(s.shape[1])]
    snrs = [row["snr_db"] for row in per_source]
    mses = [row["mse"] for row in per_source]
    corrs = [row["abs_corr"] for row in per_source]
    return {"perm": perm, "mean_snr_db": float(np.mean(snrs)),
            "mean_mse": float(np.mean(mses)), "mean_abs_corr": float(np.mean(corrs)),
            "snrs": snrs, "mses": mses, "corrs": corrs, "per_source": per_source,
            "metric_version": METRIC_VERSION}


def metric_fields(metrics: dict) -> dict:
    fields = {"meta.metric_version": METRIC_VERSION}
    for i, row in enumerate(metrics["per_source"], 1):
        fields.update({f"source_{i}.{key}": value for key, value in row.items()})
        fields[f"source_{i}.estimated_column"] = metrics["perm"][i - 1]
    return fields


def retain_evaluation(name: str, y: np.ndarray, s: np.ndarray,
                      w: np.ndarray, a: np.ndarray,
                      directory: str | Path | None = None) -> str:
    arrays = {key: np.asarray(value, dtype=np.float64)
              for key, value in {"Y": y, "S": s, "W": w, "A": a}.items()}
    digest = hashlib.sha256(name.encode("utf-8"))
    for key, value in arrays.items():
        digest.update(key.encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(np.ascontiguousarray(value).tobytes())
    destination = Path(directory) if directory is not None else ROOT / 'artifacts/metrics' / "retained_outputs"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{digest.hexdigest()}.npz"
    if not path.exists():
        np.savez_compressed(path, **arrays, method=np.array(name), metric_version=np.array(METRIC_VERSION))
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def require_consistent_metric_versions(frame) -> None:
    if frame.empty:
        return
    versions = (frame["meta.metric_version"].fillna("legacy-unversioned").astype(str)
                if "meta.metric_version" in frame.columns else ["legacy-unversioned"])
    if len(set(versions)) > 1:
        raise ValueError("Mixed evaluation protocols: keep legacy results separate and reevaluate all methods before comparison.")


def summary_metric_version(frame) -> str:
    require_consistent_metric_versions(frame)
    if frame.empty or "meta.metric_version" not in frame.columns:
        return "legacy-unversioned"
    return str(frame["meta.metric_version"].fillna("legacy-unversioned").iloc[0])
