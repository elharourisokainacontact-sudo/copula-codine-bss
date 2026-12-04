
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from ._neural_ica_utils import (
    approximate_unmixing_matrix,
    best_mean_metric,
    sample_batch,
    set_torch_seed,
    snr_db,
    si_sdr_db,
    split_train_val_tensors,
)
from ._utils import package_result, resolve_device

METHOD_NAME = "ANICA"
EPS = 1e-8


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int, activation: nn.Module | None = None):
        super().__init__()
        layers = []
        prev = int(input_dim)
        act = activation if activation is not None else nn.ReLU()
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(prev, int(hidden_dim)), act])
            prev = int(hidden_dim)
        layers.append(nn.Linear(prev, int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AnicaCore(nn.Module):
    def __init__(self, input_dim: int, source_dim: int, hidden_dim: int = 64, task: str = "linear"):
        super().__init__()
        self.input_dim = int(input_dim)
        self.source_dim = int(source_dim)
        self.task = str(task)

        if self.task == "linear":
            self.encoder = nn.Linear(self.input_dim, self.source_dim)
            self.decoder = nn.Linear(self.source_dim, self.input_dim)
        else:
            self.encoder = MLP(self.input_dim, [hidden_dim, hidden_dim], self.source_dim)
            self.decoder = MLP(self.source_dim, [hidden_dim, hidden_dim], self.input_dim)

        self.gamma = nn.Parameter(torch.ones(1, self.source_dim))
        self.beta = nn.Parameter(torch.zeros(1, self.source_dim))

    def encode_train(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        mean = z.mean(dim=0, keepdim=True)
        std = z.std(dim=0, keepdim=True).clamp_min(EPS)
        z_norm = (z - mean) / std
        return z, z_norm

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode_with_stats(self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return (z - mean) / std.clamp_min(EPS)

    def decode(self, z_norm: torch.Tensor) -> torch.Tensor:
        z_scaled = z_norm * self.gamma + self.beta
        return self.decoder(z_scaled)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, z_norm = self.encode_train(x)
        x_rec = self.decode(z_norm)
        return z, z_norm, x_rec


def build_discriminator(source_dim: int, hidden_dim: int = 64) -> nn.Module:
    return MLP(source_dim, [hidden_dim], 1)


def resample_rows_per_column(z: torch.Tensor) -> torch.Tensor:
    batch_size, n_src = z.shape
    z_perm = torch.empty_like(z)
    for col in range(n_src):
        perm = torch.randperm(batch_size, device=z.device)
        z_perm[:, col] = z[perm, col]
    return z_perm


@torch.no_grad()
def compute_global_z_stats(model: AnicaCore, X: torch.Tensor, chunk_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    n_samples = int(X.shape[0])
    source_dim = int(model.source_dim)
    sum_ = torch.zeros(source_dim, device=X.device, dtype=torch.float64)
    sumsq = torch.zeros(source_dim, device=X.device, dtype=torch.float64)

    for start in range(0, n_samples, int(chunk_size)):
        z = model.encode_raw(X[start : start + int(chunk_size)])
        z64 = z.double()
        sum_ += z64.sum(dim=0)
        sumsq += (z64 * z64).sum(dim=0)

    mean = sum_ / float(n_samples)
    var = sumsq / float(n_samples) - mean * mean
    std = torch.sqrt(torch.clamp(var, min=1e-12))
    return mean.float().view(1, source_dim), std.float().view(1, source_dim)


@torch.no_grad()
def encode_full_in_chunks_globalnorm(
    model: AnicaCore,
    X: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    chunk_size: int,
) -> np.ndarray:
    chunks = []
    for start in range(0, int(X.shape[0]), int(chunk_size)):
        z_norm = model.encode_with_stats(X[start : start + int(chunk_size)], mean, std)
        chunks.append(z_norm.detach().cpu())
    return torch.cat(chunks, dim=0).numpy()


def run_anica(
    X_np: np.ndarray,
    S_np: np.ndarray | None = None,
    device=None,
    num_epochs: int = 8000,
    batch_size: int = 2048,
    lr: float = 5e-4,
    disc_updates: int = 5,
    rec_scaling: float = 1.0,
    ind_scaling: float = 0.1,
    log_every: int = 1000,
    task: str = "linear",
    hidden_dim: int = 64,
    val_fraction: float = 0.2,
    max_val_samples: int = 50000,
    encoder_chunk: int = 200000,
    return_best: bool = True,
    torch_seed: int = 42,
    verbose: bool = False,
) -> dict[str, object]:
    device_t = resolve_device(device)
    set_torch_seed(int(torch_seed))

    X_arr = np.asarray(X_np, dtype=np.float64)
    S_arr = None if S_np is None else np.asarray(S_np, dtype=np.float64)
    n_src = int(X_arr.shape[1])
    X_tensor = torch.tensor(X_arr.astype(np.float32), dtype=torch.float32, device=device_t)
    X_train, X_val, S_val_np = split_train_val_tensors(
        X_tensor,
        S_arr,
        seed=int(torch_seed),
        val_fraction=float(val_fraction),
        max_val_samples=int(max_val_samples),
    )

    model = AnicaCore(input_dim=n_src, source_dim=n_src, hidden_dim=int(hidden_dim), task=task).to(device_t)
    disc = build_discriminator(source_dim=n_src, hidden_dim=int(hidden_dim)).to(device_t)

    bce = nn.BCEWithLogitsLoss()
    opt_encdec = optim.RMSprop(model.parameters(), lr=float(lr))
    opt_disc = optim.RMSprop(disc.parameters(), lr=float(lr))

    steps_hist: list[int] = []
    rec_hist: list[float] = []
    adv_hist: list[float] = []
    snr_hist: list[float] = []
    sisdr_hist: list[float] = []

    best_sisdr = -float("inf")
    best_perm = None
    best_state = None

    t0 = time.perf_counter()
    for step in range(1, int(num_epochs) + 1):
        for _ in range(max(1, int(disc_updates))):
            x_batch = sample_batch(X_train, int(batch_size))
            with torch.no_grad():
                _, z_norm, _ = model(x_batch)
            z_perm = resample_rows_per_column(z_norm)

            logits_real = disc(z_perm)
            logits_fake = disc(z_norm)
            loss_disc = bce(logits_real, torch.ones_like(logits_real)) + bce(logits_fake, torch.zeros_like(logits_fake))

            opt_disc.zero_grad(set_to_none=True)
            loss_disc.backward()
            opt_disc.step()

        x_batch = sample_batch(X_train, int(batch_size))
        _, z_norm, x_rec = model(x_batch)
        adv_loss = bce(disc(z_norm), torch.ones((z_norm.shape[0], 1), device=device_t))
        rec_loss = F.mse_loss(x_rec, x_batch)
        loss = float(rec_scaling) * rec_loss + float(ind_scaling) * adv_loss

        opt_encdec.zero_grad(set_to_none=True)
        loss.backward()
        opt_encdec.step()

        if step == 1 or step % int(log_every) == 0 or step == int(num_epochs):
            steps_hist.append(step)
            rec_hist.append(float(rec_loss.item()))
            adv_hist.append(float(adv_loss.item()))

            if S_val_np is not None:
                model.eval()
                mean_val, std_val = compute_global_z_stats(model, X_val, chunk_size=int(encoder_chunk))
                z_val = encode_full_in_chunks_globalnorm(model, X_val, mean_val, std_val, chunk_size=int(encoder_chunk))
                mean_snr, _, _ = best_mean_metric(S_val_np, z_val, snr_db)
                mean_sisdr, perm, _ = best_mean_metric(S_val_np, z_val, si_sdr_db)
                snr_hist.append(float(mean_snr))
                sisdr_hist.append(float(mean_sisdr))

                if return_best and mean_sisdr > best_sisdr:
                    best_sisdr = mean_sisdr
                    best_perm = perm
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

                if verbose:
                    print(
                        f"[{METHOD_NAME}] step {step:6d} | rec={rec_hist[-1]:.6f} | adv={adv_hist[-1]:.6f} | "
                        f"SNR={snr_hist[-1]:.2f} dB | SI-SDR={sisdr_hist[-1]:.2f} dB | best={best_sisdr:.2f}"
                    )
                model.train()
            elif verbose:
                print(f"[{METHOD_NAME}] step {step:6d} | rec={rec_hist[-1]:.6f} | adv={adv_hist[-1]:.6f}")

    if return_best and best_state is not None:
        model.load_state_dict({key: value.to(device_t) for key, value in best_state.items()})

    model.eval()
    mean_all, std_all = compute_global_z_stats(model, X_tensor, chunk_size=int(encoder_chunk))
    Y = encode_full_in_chunks_globalnorm(model, X_tensor, mean_all, std_all, chunk_size=int(encoder_chunk)).astype(
        np.float64
    )
    W = approximate_unmixing_matrix(X_arr, Y)
    elapsed = time.perf_counter() - t0

    return package_result(
        METHOD_NAME,
        Y,
        W,
        elapsed,
        history={
            "step": steps_hist,
            "rec_loss": rec_hist,
            "adv_loss": adv_hist,
            "snr_db": snr_hist,
            "si_sdr_db": sisdr_hist,
        },
        perm=best_perm,
        best_val_si_sdr=None if not np.isfinite(best_sisdr) else float(best_sisdr),
        meta={
            "device": str(device_t),
            "num_epochs": int(num_epochs),
            "batch_size": int(batch_size),
            "disc_updates": int(disc_updates),
            "lr": float(lr),
            "task": str(task),
            "hidden_dim": int(hidden_dim),
            "return_best": bool(return_best),
        },
    )


__all__ = ["METHOD_NAME", "AnicaCore", "MLP", "build_discriminator", "run_anica"]
