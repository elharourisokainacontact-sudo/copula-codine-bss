
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import math
import time

import numpy as np
import torch
from scipy import stats

from ._copula_utils import (
    copula_density_np,
    kendall_tau_from_copula_param,
    normalize_copula_family,
    resolve_copula_parameter,
)
from ._utils import package_result, resolve_device

EPS = 1e-14

METHOD_NAME = "Keziou 2014"
MARGINAL_CDF_CONVENTION = "increasing-gaussian-cdf-v1"
SUPPORTED_REFERENCE_COPULAS = ("fgm", "gaussian", "amh", "gumbel")


def _k(u: np.ndarray) -> np.ndarray:
    return (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * u * u)


def _K(u: np.ndarray) -> np.ndarray:
    return stats.norm.cdf(u)


def _k_prime(u: np.ndarray) -> np.ndarray:
    return -u * _k(u)


def _resolve_torch_dtype(torch_dtype: str | torch.dtype | None) -> torch.dtype:
    if isinstance(torch_dtype, torch.dtype):
        return torch_dtype
    if torch_dtype is None:
        return torch.float64
    key = str(torch_dtype).lower().replace("torch.", "")
    if key in {"float64", "double"}:
        return torch.float64
    if key in {"float32", "float"}:
        return torch.float32
    raise ValueError("torch_dtype must be 'float64' or 'float32'.")


def _torch_dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def _device_name(device_t: torch.device) -> str:
    if device_t.type == "cuda":
        return torch.cuda.get_device_name(device_t.index or 0)
    return "CPU"


def _k_t(u: torch.Tensor) -> torch.Tensor:
    return (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * u * u)


def _K_t(u: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(u / math.sqrt(2.0)))


def _k_prime_t(u: torch.Tensor) -> torch.Tensor:
    return -u * _k_t(u)


def _bandwidth_marginal(y: np.ndarray) -> np.ndarray:
    N, p = y.shape
    s_hat = np.std(y, axis=0, ddof=1)
    s_hat = np.where(s_hat < 1e-8, 1e-8, s_hat)
    return (4.0 / 3.0) ** (1.0 / 5.0) * s_hat * (N ** (-1.0 / 5.0))


def _bandwidth_copula(U_hat: np.ndarray) -> np.ndarray:
    N, p = U_hat.shape
    sigma_hat = np.std(U_hat, axis=0, ddof=1)
    sigma_hat = np.where(sigma_hat < 1e-8, 1e-8, sigma_hat)
    exponent = 1.0 / (p + 4)
    factor = (4.0 / (p + 2.0)) ** exponent
    return factor * sigma_hat * (N ** (-exponent))


def _marginal_cdf(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    N, p = y.shape
    U_hat = np.zeros((N, p), dtype=np.float64)
    for j in range(p):

        diff = y[:, j][:, np.newaxis] - y[:, j][np.newaxis, :]   
        U_hat[:, j] = np.mean(_K(diff / h[j]), axis=1)
    return U_hat


def _dFhat_dB(y: np.ndarray, x: np.ndarray, h: np.ndarray) -> np.ndarray:
    N, p = y.shape
    dF = np.zeros((N, p, p), dtype=np.float64)

    for i in range(p):

        diff_yi = y[:, i][:, np.newaxis] - y[:, i][np.newaxis, :]  
        k_vals = _k(diff_yi / h[i])                                  

        for j in range(p):

            diff_xj = x[:, j][:, np.newaxis] - x[:, j][np.newaxis, :]  

            dF[:, i, j] = np.mean(k_vals * diff_xj, axis=1) / h[i]

    return dF


def _copula_density(U_hat: np.ndarray, H: np.ndarray) -> np.ndarray:
    N, p = U_hat.shape

    diff = U_hat[np.newaxis, :, :] - U_hat[:, np.newaxis, :]   
    k_vals = _k(diff / H[np.newaxis, np.newaxis, :])             
    prod_k = np.prod(k_vals, axis=2)                             
    c_hat = np.sum(prod_k, axis=1) / (N * np.prod(H))           
    return c_hat


def _fgm_reference_density(U_hat: np.ndarray, theta_pair: float) -> np.ndarray:
    centered = 1.0 - 2.0 * U_hat
    sum_centered = np.sum(centered, axis=1)
    sum_sq = np.sum(centered * centered, axis=1)
    pair_sum = 0.5 * (sum_centered * sum_centered - sum_sq)
    return 1.0 + float(theta_pair) * pair_sum


def _grad_reference_copula_fgm(
    U_hat: np.ndarray,
    dF: np.ndarray,
    theta_pair: float,
) -> np.ndarray:
    if abs(theta_pair) < EPS:
        return np.zeros_like(dF)

    centered = 1.0 - 2.0 * U_hat
    sum_centered = np.sum(centered, axis=1, keepdims=True)
    deriv_u = -2.0 * float(theta_pair) * (sum_centered - centered)  
    return deriv_u[:, :, np.newaxis] * dF


def _reference_log_density_score(
    U_hat: np.ndarray,
    copula_family: str,
    copula_param: float,
    diff_eps: float = 1e-5,
) -> np.ndarray:
    family_key = normalize_copula_family(copula_family)
    U_safe = np.clip(np.asarray(U_hat, dtype=np.float64), 1e-8, 1.0 - 1e-8)
    score = np.zeros_like(U_safe, dtype=np.float64)

    for col in range(U_safe.shape[1]):
        u_plus = U_safe.copy()
        u_minus = U_safe.copy()
        u_plus[:, col] = np.clip(u_plus[:, col] + float(diff_eps), 1e-8, 1.0 - 1e-8)
        u_minus[:, col] = np.clip(u_minus[:, col] - float(diff_eps), 1e-8, 1.0 - 1e-8)
        denom = np.maximum(u_plus[:, col] - u_minus[:, col], EPS)
        log_plus = np.log(np.clip(copula_density_np(u_plus, family_key, float(copula_param)), EPS, np.inf))
        log_minus = np.log(np.clip(copula_density_np(u_minus, family_key, float(copula_param)), EPS, np.inf))
        score[:, col] = (log_plus - log_minus) / denom

    return score


def _grad_copula(
    U_hat: np.ndarray,
    H: np.ndarray,
    dF: np.ndarray,
) -> np.ndarray:
    N, p = U_hat.shape
    diff = U_hat[np.newaxis, :, :] - U_hat[:, np.newaxis, :]   

    k_all = _k(diff / H[np.newaxis, np.newaxis, :])              
    prod_k_all = np.prod(k_all, axis=2)                          

    dc = np.zeros((N, p, p), dtype=np.float64)
    normalising = N * np.prod(H)

    for i in range(p):

        k_i = k_all[:, :, i]                                     

        with np.errstate(divide='ignore', invalid='ignore'):
            prod_except_i = np.where(
                k_i > 1e-300,
                prod_k_all / k_i,
                0.0,
            )                                                     

        kp_i = _k_prime(diff[:, :, i] / H[i]) / H[i]           

        factor = prod_except_i * kp_i                            

        for j in range(p):

            dF_diff = dF[np.newaxis, :, i, j] - dF[:, np.newaxis, i, j]  
            dc[:, i, j] = np.sum(factor * dF_diff, axis=1) / normalising

    return dc


def _gradient_klm(
    y: np.ndarray,
    x: np.ndarray,
    h: np.ndarray,
    H: np.ndarray,
    theta_pair: float = 0.0,
    copula_family: str = "fgm",
    copula_param: float | None = None,
) -> np.ndarray:
    N, p = y.shape

    U_hat = _marginal_cdf(y, h)                     

    c_hat = _copula_density(U_hat, H)               
    c_hat_safe = np.clip(c_hat, EPS, None)

    dF = _dFhat_dB(y, x, h)                         

    dc = _grad_copula(U_hat, H, dF)                 

    grad = np.mean(dc / c_hat_safe[:, np.newaxis, np.newaxis], axis=0)

    family_key = normalize_copula_family(copula_family)
    param_use = float(theta_pair if copula_param is None else copula_param)
    if family_key == "fgm":
        if abs(param_use) >= EPS:
            c_ref = _fgm_reference_density(U_hat, param_use)
            c_ref_safe = np.clip(c_ref, EPS, None)
            dc_ref = _grad_reference_copula_fgm(U_hat, dF, param_use)
            grad -= np.mean(dc_ref / c_ref_safe[:, np.newaxis, np.newaxis], axis=0)
    else:
        ref_score = _reference_log_density_score(U_hat, family_key, param_use)
        grad -= np.mean(ref_score[:, :, np.newaxis] * dF, axis=0)

    return grad


def _centreduit(x: np.ndarray) -> np.ndarray:
    mu = np.mean(x, axis=0, keepdims=True)
    sig = np.std(x, axis=0, keepdims=True)
    sig = np.where(sig < 1e-8, 1e-8, sig)
    return (x - mu) / sig


def _centreduit_t(x: torch.Tensor) -> torch.Tensor:
    mu = torch.mean(x, dim=0, keepdim=True)
    sig = torch.std(x, dim=0, unbiased=False, keepdim=True)
    sig = torch.clamp(sig, min=1e-8)
    return (x - mu) / sig


def _bandwidth_marginal_t(y: torch.Tensor) -> torch.Tensor:
    n_samples = y.shape[0]
    s_hat = torch.std(y, dim=0, unbiased=True)
    s_hat = torch.clamp(s_hat, min=1e-8)
    return (4.0 / 3.0) ** (1.0 / 5.0) * s_hat * (float(n_samples) ** (-1.0 / 5.0))


def _bandwidth_copula_t(U_hat: torch.Tensor) -> torch.Tensor:
    n_samples, n_src = U_hat.shape
    sigma_hat = torch.std(U_hat, dim=0, unbiased=True)
    sigma_hat = torch.clamp(sigma_hat, min=1e-8)
    exponent = 1.0 / (n_src + 4)
    factor = (4.0 / (n_src + 2.0)) ** exponent
    return factor * sigma_hat * (float(n_samples) ** (-exponent))


def _marginal_cdf_t(y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    n_samples, n_src = y.shape
    cols = []
    for j in range(n_src):
        diff = y[:, j].unsqueeze(1) - y[:, j].unsqueeze(0)
        cols.append(torch.mean(_K_t(diff / h[j]), dim=1))
    return torch.stack(cols, dim=1).reshape(n_samples, n_src)


def _dFhat_dB_t(y: torch.Tensor, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    n_samples, n_src = y.shape
    dF = torch.zeros((n_samples, n_src, n_src), dtype=y.dtype, device=y.device)
    for i in range(n_src):
        diff_yi = y[:, i].unsqueeze(1) - y[:, i].unsqueeze(0)
        k_vals = _k_t(diff_yi / h[i])
        for j in range(n_src):
            diff_xj = x[:, j].unsqueeze(1) - x[:, j].unsqueeze(0)
            dF[:, i, j] = torch.mean(k_vals * diff_xj, dim=1) / h[i]
    return dF


def _copula_density_t(U_hat: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    n_samples, _ = U_hat.shape
    diff = U_hat.unsqueeze(0) - U_hat.unsqueeze(1)
    k_vals = _k_t(diff / H.reshape(1, 1, -1))
    prod_k = torch.prod(k_vals, dim=2)
    return torch.sum(prod_k, dim=1) / (float(n_samples) * torch.prod(H))


def _fgm_reference_density_t(U_hat: torch.Tensor, theta_pair: float) -> torch.Tensor:
    centered = 1.0 - 2.0 * U_hat
    sum_centered = torch.sum(centered, dim=1)
    sum_sq = torch.sum(centered * centered, dim=1)
    pair_sum = 0.5 * (sum_centered * sum_centered - sum_sq)
    return 1.0 + float(theta_pair) * pair_sum


def _grad_reference_copula_fgm_t(
    U_hat: torch.Tensor,
    dF: torch.Tensor,
    theta_pair: float,
) -> torch.Tensor:
    if abs(theta_pair) < EPS:
        return torch.zeros_like(dF)
    centered = 1.0 - 2.0 * U_hat
    sum_centered = torch.sum(centered, dim=1, keepdim=True)
    deriv_u = -2.0 * float(theta_pair) * (sum_centered - centered)
    return deriv_u.unsqueeze(2) * dF


def _equicorrelation_matrix_t(
    n_src: int,
    rho: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    lower = -1.0 / float(int(n_src) - 1)
    if not (lower < float(rho) < 1.0):
        raise ValueError(
            f"Gaussian equicorrelation requires {lower:.6f} < rho < 1.0 for n_src={int(n_src)}."
        )
    corr = torch.full((int(n_src), int(n_src)), float(rho), dtype=dtype, device=device)
    idx = torch.arange(int(n_src), device=device)
    corr[idx, idx] = 1.0
    return corr


def _reference_copula_density_t(U_hat: torch.Tensor, copula_family: str, copula_param: float) -> torch.Tensor:
    family_key = normalize_copula_family(copula_family)
    U_safe = torch.clamp(U_hat, min=EPS, max=1.0 - EPS)

    if family_key == "fgm":
        return torch.clamp(_fgm_reference_density_t(U_safe, float(copula_param)), min=EPS)

    if family_key == "gaussian":
        n_src = int(U_safe.shape[1])
        corr = _equicorrelation_matrix_t(n_src, float(copula_param), U_safe.device, U_safe.dtype)
        inv_corr = torch.linalg.inv(corr)
        delta = inv_corr - torch.eye(n_src, dtype=U_safe.dtype, device=U_safe.device)
        z = math.sqrt(2.0) * torch.erfinv(2.0 * U_safe - 1.0)
        quad = torch.einsum("ni,ij,nj->n", z, delta, z)
        det_corr = torch.linalg.det(corr)
        return torch.clamp(torch.pow(det_corr, -0.5) * torch.exp(-0.5 * quad), min=EPS)

    if family_key == "amh":
        if U_safe.shape[1] != 2:
            raise NotImplementedError("AMH density is currently implemented only for D=2.")
        theta = float(copula_param)
        if not (-1.0 < theta < 1.0):
            raise ValueError("AMH theta must satisfy -1 < theta < 1.")
        u = U_safe[:, 0]
        v = U_safe[:, 1]
        denom = 1.0 - theta * (1.0 - u) * (1.0 - v)
        numer = 1.0 + theta * (u + v + u * v - 2.0) + theta * theta * (1.0 - u) * (1.0 - v)
        return torch.clamp(numer / torch.pow(denom, 3), min=EPS)

    if family_key == "gumbel":
        if U_safe.shape[1] != 2:
            raise NotImplementedError("Gumbel density is currently implemented only for D=2.")
        theta = float(copula_param)
        if theta < 1.0:
            raise ValueError("Gumbel theta must satisfy theta >= 1.")
        u = U_safe[:, 0]
        v = U_safe[:, 1]
        x = -torch.log(u)
        y = -torch.log(v)
        a = torch.pow(x, theta) + torch.pow(y, theta)
        cdf = torch.exp(-torch.pow(a, 1.0 / theta))
        xy_factor = torch.pow(x * y, theta - 1.0) / (u * v)
        a_factor = torch.pow(a, 2.0 / theta - 2.0)
        bracket = 1.0 + (theta - 1.0) * torch.pow(a, -1.0 / theta)
        return torch.clamp(cdf * xy_factor * a_factor * bracket, min=EPS)

    raise ValueError(f"Unsupported copula family '{copula_family}'.")


def _reference_log_density_score_t(
    U_hat: torch.Tensor,
    copula_family: str,
    copula_param: float,
    diff_eps: float = 1e-5,
) -> torch.Tensor:
    family_key = normalize_copula_family(copula_family)
    U_safe = torch.clamp(U_hat, min=1e-8, max=1.0 - 1e-8)
    score = torch.zeros_like(U_safe)

    for col in range(U_safe.shape[1]):
        u_plus = U_safe.clone()
        u_minus = U_safe.clone()
        u_plus[:, col] = torch.clamp(u_plus[:, col] + float(diff_eps), min=1e-8, max=1.0 - 1e-8)
        u_minus[:, col] = torch.clamp(u_minus[:, col] - float(diff_eps), min=1e-8, max=1.0 - 1e-8)
        denom = torch.clamp(u_plus[:, col] - u_minus[:, col], min=EPS)
        log_plus = torch.log(_reference_copula_density_t(u_plus, family_key, float(copula_param)))
        log_minus = torch.log(_reference_copula_density_t(u_minus, family_key, float(copula_param)))
        score[:, col] = (log_plus - log_minus) / denom

    return score


def _grad_copula_t(
    U_hat: torch.Tensor,
    H: torch.Tensor,
    dF: torch.Tensor,
) -> torch.Tensor:
    n_samples, n_src = U_hat.shape
    diff = U_hat.unsqueeze(0) - U_hat.unsqueeze(1)
    k_all = _k_t(diff / H.reshape(1, 1, -1))
    prod_k_all = torch.prod(k_all, dim=2)
    dc = torch.zeros((n_samples, n_src, n_src), dtype=U_hat.dtype, device=U_hat.device)
    normalising = float(n_samples) * torch.prod(H)

    for i in range(n_src):
        k_i = k_all[:, :, i]
        denom = torch.clamp(k_i, min=1e-300)
        prod_except_i = torch.where(k_i > 1e-300, prod_k_all / denom, torch.zeros_like(prod_k_all))
        kp_i = _k_prime_t(diff[:, :, i] / H[i]) / H[i]
        factor = prod_except_i * kp_i
        for j in range(n_src):
            dF_diff = dF[:, i, j].unsqueeze(0) - dF[:, i, j].unsqueeze(1)
            dc[:, i, j] = torch.sum(factor * dF_diff, dim=1) / normalising

    return dc


def _gradient_klm_t(
    y: torch.Tensor,
    x: torch.Tensor,
    h: torch.Tensor,
    H: torch.Tensor,
    theta_pair: float = 0.0,
    copula_family: str = "fgm",
    copula_param: float | None = None,
) -> torch.Tensor:
    U_hat = _marginal_cdf_t(y, h)
    c_hat = torch.clamp(_copula_density_t(U_hat, H), min=EPS)
    dF = _dFhat_dB_t(y, x, h)
    dc = _grad_copula_t(U_hat, H, dF)
    grad = torch.mean(dc / c_hat.reshape(-1, 1, 1), dim=0)

    family_key = normalize_copula_family(copula_family)
    param_use = float(theta_pair if copula_param is None else copula_param)
    if family_key == "fgm":
        if abs(param_use) >= EPS:
            c_ref = torch.clamp(_fgm_reference_density_t(U_hat, param_use), min=EPS)
            dc_ref = _grad_reference_copula_fgm_t(U_hat, dF, param_use)
            grad -= torch.mean(dc_ref / c_ref.reshape(-1, 1, 1), dim=0)
    else:
        ref_score = _reference_log_density_score_t(U_hat, family_key, param_use)
        grad -= torch.mean(ref_score.unsqueeze(2) * dF, dim=0)

    return grad


def _run_keziou_ica_torch(
    X_np: np.ndarray,
    theta_pair: float,
    copula_family: str = "fgm",
    copula_param: float | None = None,
    num_epochs: int = 30,
    learning_rate: float = 0.1,
    schedule_power: float = 0.0,
    device: str | torch.device | None = None,
    torch_dtype: str | torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    device_t = resolve_device(device)
    if device_t.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Keziou 2014 requested CUDA, but torch.cuda.is_available() is False.")
    dtype_t = _resolve_torch_dtype(torch_dtype)

    with torch.no_grad():
        X_tensor = torch.as_tensor(np.asarray(X_np, dtype=np.float64), dtype=dtype_t, device=device_t)
        x = _centreduit_t(X_tensor)
        _, n_src = x.shape
        B = torch.eye(n_src, dtype=dtype_t, device=device_t)
        y = x @ B.T

        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        t0 = time.perf_counter()

        for epoch in range(int(num_epochs)):
            if schedule_power == 0.0:
                mu = float(learning_rate)
            else:
                mu = float(learning_rate) / ((epoch + 1) ** float(schedule_power))

            h = _bandwidth_marginal_t(y)
            U_hat = _marginal_cdf_t(y, h)
            H = _bandwidth_copula_t(U_hat)
            grad = _gradient_klm_t(
                y,
                x,
                h,
                H,
                theta_pair=float(theta_pair),
                copula_family=copula_family,
                copula_param=copula_param,
            )
            B = B - mu * grad
            y = x @ B.T

        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        elapsed = time.perf_counter() - t0
        return (
            y.detach().cpu().numpy().astype(np.float64),
            B.detach().cpu().numpy().astype(np.float64),
            elapsed,
        )


def run_keziou_ica(
    X_np: np.ndarray,
    theta_pair: float,
    copula_family: str = "fgm",
    copula_param: float | None = None,
    num_epochs: int = 30,
    learning_rate: float = 0.1,  
    schedule_power: float = 0.0, 
    device: str | torch.device | None = None,
    torch_dtype: str | torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    device_t = resolve_device(device)
    if device_t.type != "cpu":
        return _run_keziou_ica_torch(
            X_np,
            theta_pair=float(theta_pair),
            copula_family=copula_family,
            copula_param=copula_param,
            num_epochs=int(num_epochs),
            learning_rate=float(learning_rate),
            schedule_power=float(schedule_power),
            device=device_t,
            torch_dtype=torch_dtype,
        )

    t0 = time.perf_counter()

    x = _centreduit(X_np)       
    N, p = x.shape
    B = np.eye(p, dtype=np.float64)
    y = x @ B.T                 

    for epoch in range(num_epochs):

        if schedule_power == 0.0:
            mu = learning_rate
        else:
            mu = learning_rate / ((epoch + 1) ** schedule_power)

        h = _bandwidth_marginal(y)                  
        U_hat = _marginal_cdf(y, h)                 
        H = _bandwidth_copula(U_hat)                

        grad = _gradient_klm(
            y,
            x,
            h,
            H,
            theta_pair=float(theta_pair),
            copula_family=copula_family,
            copula_param=copula_param,
        )  

        B = B - mu * grad
        y = x @ B.T

    elapsed = time.perf_counter() - t0
    return y, B, elapsed


def run_keziou(
    X_np: np.ndarray,
    theta_pair: float = 0.0,
    copula_family: str = "fgm",
    copula_param: float | None = None,
    copula_kendall_tau: float | None = None,
    nb_iter: int | None = None,
    num_epochs: int | None = None,
    learning_rate: float = 0.1,
    schedule_power: float = 0.0,
    device: str | torch.device | None = None,
    torch_dtype: str | torch.dtype | None = None,
    require_gpu: bool = False,
) -> dict[str, object]:
    epochs = num_epochs if num_epochs is not None else nb_iter
    if epochs is None:
        epochs = 30

    device_t = resolve_device(device)
    if device_t.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Keziou 2014 requested CUDA, but torch.cuda.is_available() is False.")
    if require_gpu and device_t.type != "cuda":
        raise RuntimeError(f"Keziou 2014 requires GPU execution, got device={device_t}.")
    dtype_t = _resolve_torch_dtype(torch_dtype)
    backend = "torch" if device_t.type != "cpu" else "numpy"

    family_key = normalize_copula_family(copula_family)
    if copula_param is None:
        if family_key == "fgm":
            param_use = float(theta_pair)
            tau_use = kendall_tau_from_copula_param("fgm", param_use, n_src=X_np.shape[1])
        else:
            param_use, tau_use = resolve_copula_parameter(
                family_key,
                n_src=X_np.shape[1],
                kendall_tau=None if copula_kendall_tau is None else float(copula_kendall_tau),
            )
    else:
        param_use = float(copula_param)
        tau_use = kendall_tau_from_copula_param(family_key, param_use, n_src=X_np.shape[1])

    Y, W, elapsed = run_keziou_ica(
        X_np,
        theta_pair=float(param_use if family_key == "fgm" else theta_pair),
        copula_family=family_key,
        copula_param=float(param_use),
        num_epochs=int(epochs),
        learning_rate=float(learning_rate),
        schedule_power=float(schedule_power),
        device=device_t,
        torch_dtype=dtype_t,
    )
    return package_result(
        METHOD_NAME,
        Y,
        W,
        elapsed,
        meta={
            "theta_pair": float(param_use if family_key == "fgm" else theta_pair),
            "copula_family": family_key,
            "copula_param": float(param_use),
            "copula_kendall_tau": float(tau_use),
            "num_epochs": int(epochs),
            "learning_rate": float(learning_rate),
            "schedule_power": float(schedule_power),
            "device": str(device_t),
            "device_name": _device_name(device_t),
            "backend": backend,
            "marginal_cdf_convention": MARGINAL_CDF_CONVENTION,
            "torch_dtype": _torch_dtype_name(dtype_t) if backend == "torch" else "",
        },
    )
