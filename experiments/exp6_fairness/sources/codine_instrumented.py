# SPDX-License-Identifier: MIT
# CODINE upstream copyright (c) 2025 Nicola Novello.
# See THIRD_PARTY_LICENSES.md for the complete upstream notice.


import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from repo_bootstrap import REPO_ROOT

from copula_codine_bss_demo import *
from copula_codine_bss_demo import time, np, torch, nn, optim
DEFERRED=[]
def deferred_diagnostic(y,s,b,a):
    DEFERRED.append((y,b))
    return dict(mean_snr_db=0., snrs=[0.]*s.shape[1])
def train_codine_bss(x_np: np.ndarray, s_np: np.ndarray, a_eff_np: np.ndarray, config: TrainConfig, reference_uv_np: np.ndarray | None=None) -> tuple[np.ndarray, np.ndarray, dict]:
    device = get_device()
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    np.random.seed(config.seed)
    x_data = torch.tensor(x_np.astype(np.float32), dtype=torch.float32, device=device)
    batch_generator = torch.Generator(device=device)
    batch_generator.set_state(torch.cuda.get_rng_state(device))

    def sample_batch(x, batch_size):
        idx = torch.randint(0, x.shape[0], (min(batch_size, x.shape[0]),), device=x.device, generator=batch_generator)
        return x.index_select(0, idx)
    n_src = int(x_data.shape[1])
    net = CodineNet(input_dim=n_src, hidden_dim=config.hidden_dim).to(device)
    use_rotation = config.use_rotation_parameterization and config.orthogonalize_b and (n_src == 2)
    valid_initializations = {'identity', 'fastica'}
    if config.initial_demixing not in valid_initializations:
        raise ValueError(f'Unknown initial_demixing={config.initial_demixing!r}; expected one of {sorted(valid_initializations)}.')
    if use_rotation and config.initial_demixing != 'identity':
        raise ValueError('FastICA initialization is not supported by the 2-D rotation parameterization.')
    reference_data = None
    if reference_uv_np is not None:
        reference_uv_np = np.asarray(reference_uv_np, dtype=np.float32)
        if reference_uv_np.ndim != 2 or reference_uv_np.shape[1] != n_src:
            raise ValueError(f'reference_uv_np must have shape (N, {n_src}); got {reference_uv_np.shape}.')
        reference_data = torch.tensor(reference_uv_np, dtype=torch.float32, device=device)
    if use_rotation:
        theta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=device))
        theta_eval = theta.detach().clone()
        theta_grad_ema = torch.zeros_like(theta)
        b_matrix = rotation_matrix(theta)
        b_eval_matrix = rotation_matrix(theta_eval)
    else:
        if config.initial_demixing == 'fastica':
            initializer = FastICA(algorithm=str(config.fastica_algorithm), fun=str(config.fastica_fun), whiten=False, random_state=config.seed, max_iter=int(config.fastica_max_iter), tol=float(config.fastica_tol))
            initializer.fit(x_np)
            initial_b_np = np.asarray(initializer.components_, dtype=np.float32)
            b_matrix = nn.Parameter(torch.tensor(initial_b_np, dtype=torch.float32, device=device))
            with torch.no_grad():
                if config.orthogonalize_b:
                    symmetric_decorrelation_(b_matrix)
                else:
                    row_normalize_(b_matrix)
        else:
            b_matrix = nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device))
        b_eval_matrix = b_matrix.detach().clone()
        b_grad_ema = torch.zeros_like(b_matrix)
    optimizer_t = optim.Adam(net.parameters(), lr=config.lr_t, betas=(0.9, 0.99))
    if use_rotation:
        optimizer_b = optim.Adam([theta], lr=config.lr_b, betas=(0.9, 0.99))
    else:
        optimizer_b = optim.Adam([b_matrix], lr=config.lr_b, betas=(0.9, 0.99))
    scheduler_t = optim.lr_scheduler.MultiStepLR(optimizer_t, milestones=list(config.milestones), gamma=config.lr_gamma)
    scheduler_b = optim.lr_scheduler.MultiStepLR(optimizer_b, milestones=list(config.milestones), gamma=config.lr_gamma)
    snr_sources: list[list[float]] = [[] for _ in range(n_src)]
    history = {'kl': [], 'mean_log_c': [], 'snr_epochs': [], 'mean_snr_db': [], 'snr_sources': snr_sources, 'checkpoint_mmd2': [], 'gradient_mode': 'explicit smoothed empirical-CDF pseudo-observation gradient', 'objective': 'CODINE KL Fenchel dual', 'method_version': 'codine-kl-explicit-pobs-v2', 'plot_smoothing_alpha': config.plot_smoothing_alpha, 'device': str(device), 'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}
    if n_src >= 1:
        history['snr_source_1'] = snr_sources[0]
    if n_src >= 2:
        history['snr_source_2'] = snr_sources[1]
    valid_checkpoint_rules = {'final', 'min_target_mmd', 'target_mmd_plateau'}
    if config.checkpoint_selection not in valid_checkpoint_rules:
        raise ValueError(f'Unknown checkpoint_selection={config.checkpoint_selection!r}; expected one of {sorted(valid_checkpoint_rules)}.')
    final_eval = None
    final_b = None
    final_y = None
    final_mmd2 = float('nan')
    selected_eval = None
    selected_b = None
    selected_y = None
    selected_mmd2 = float('inf')
    selected_epoch = None
    checkpoint_candidates: list[tuple[int, float, dict, np.ndarray, np.ndarray]] = []
    if config.initial_demixing == 'fastica':
        with torch.no_grad():
            initial_y = (x_data @ b_eval_matrix.T).detach().cpu().numpy().astype(np.float64)
            initial_b = b_eval_matrix.detach().cpu().numpy().astype(np.float64)
        initial_eval = deferred_diagnostic(initial_y, s_np, initial_b, a_eff_np)
        if reference_uv_np is None:
            initial_reference = np.random.default_rng(104729 + config.seed).uniform(0.0, 1.0, size=(max(4096, len(initial_y)), n_src))
        else:
            initial_reference = reference_uv_np
        initial_mmd2 = copula_mmd2_score(initial_y, initial_reference, seed=config.seed, max_samples=config.checkpoint_mmd_max_samples)
        history['snr_epochs'].append(0)
        history['mean_snr_db'].append(initial_eval['mean_snr_db'])
        history['checkpoint_mmd2'].append(initial_mmd2)
        for (source_idx, source_snr) in enumerate(initial_eval['snrs']):
            history['snr_sources'][source_idx].append(source_snr)
        if int(config.checkpoint_min_epoch) <= 0:
            checkpoint_candidates.append((0, float(initial_mmd2), initial_eval, initial_b.copy(), initial_y.copy()))
            selected_mmd2 = float(initial_mmd2)
            selected_eval = initial_eval
            selected_b = initial_b.copy()
            selected_y = initial_y.copy()
            selected_epoch = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(config.num_epochs):
        if use_rotation:
            b_current = rotation_matrix(theta)
        else:
            b_current = b_matrix
        kl_values = []
        for _ in range(config.t_steps_per_epoch):
            x_batch = sample_batch(x_data, config.batch_size)
            with torch.no_grad():
                y_batch = x_batch @ b_current.T
                u_cols = [smooth_cdf_pdf(y_batch[:, col])[0] for col in range(n_src)]
                uv_joint = torch.stack(u_cols, dim=1)
                if reference_data is None:
                    uv_reference = torch.rand_like(uv_joint)
                else:
                    uv_reference = sample_batch(reference_data, uv_joint.shape[0])
            kl_obj = codine_kl_objective(net, uv_joint, uv_reference)
            optimizer_t.zero_grad()
            (-kl_obj).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer_t.step()
            kl_values.append(float(kl_obj.item()))
        kl_obj_value = float(np.mean(kl_values))
        x_batch = sample_batch(x_data, config.batch_size)
        (mean_log_c, grad_b) = explicit_b_gradient(net, x_batch, b_current)
        optimizer_b.zero_grad()
        with torch.no_grad():
            if use_rotation:
                d_b_d_theta = rotation_matrix_derivative(theta.detach())
                grad_theta = torch.sum(grad_b * d_b_d_theta)
                theta_grad_ema.mul_(config.b_grad_ema_decay).add_(grad_theta, alpha=1.0 - config.b_grad_ema_decay)
                theta.grad = theta_grad_ema.clone()
                torch.nn.utils.clip_grad_norm_([theta], max_norm=1.0)
                optimizer_b.step()
                theta_eval.mul_(config.b_eval_ema_decay).add_(theta.detach(), alpha=1.0 - config.b_eval_ema_decay)
                b_eval_matrix = rotation_matrix(theta_eval)
            else:
                b_grad_ema.mul_(config.b_grad_ema_decay).add_(grad_b, alpha=1.0 - config.b_grad_ema_decay)
                b_matrix.grad = b_grad_ema.clone()
                torch.nn.utils.clip_grad_norm_([b_matrix], max_norm=5.0)
                optimizer_b.step()
                if config.orthogonalize_b:
                    symmetric_decorrelation_(b_matrix)
                else:
                    row_normalize_(b_matrix)
                b_eval_matrix.mul_(config.b_eval_ema_decay).add_(b_matrix.detach(), alpha=1.0 - config.b_eval_ema_decay)
                if config.orthogonalize_b:
                    symmetric_decorrelation_(b_eval_matrix)
                else:
                    row_normalize_(b_eval_matrix)
        history['kl'].append(kl_obj_value)
        history['mean_log_c'].append(float(mean_log_c.item()))
        scheduler_t.step()
        scheduler_b.step()
        if (epoch + 1) % config.eval_every == 0:
            with torch.no_grad():
                y_full = (x_data @ b_eval_matrix.T).detach().cpu().numpy().astype(np.float64)
                b_full = b_eval_matrix.detach().cpu().numpy().astype(np.float64)
            current_eval = deferred_diagnostic(y_full, s_np, b_full, a_eff_np)
            if reference_uv_np is None:
                checkpoint_reference = np.random.default_rng(104729 + config.seed).uniform(0.0, 1.0, size=(max(4096, len(y_full)), n_src))
            else:
                checkpoint_reference = reference_uv_np
            checkpoint_mmd2 = copula_mmd2_score(y_full, checkpoint_reference, seed=config.seed, max_samples=config.checkpoint_mmd_max_samples)
            history['snr_epochs'].append(epoch + 1)
            history['mean_snr_db'].append(current_eval['mean_snr_db'])
            history['checkpoint_mmd2'].append(checkpoint_mmd2)
            for (source_idx, source_snr) in enumerate(current_eval['snrs']):
                history['snr_sources'][source_idx].append(source_snr)
            final_mmd2 = checkpoint_mmd2
            final_eval = current_eval
            final_b = b_full.copy()
            final_y = y_full.copy()
            eligible_for_selection = epoch + 1 >= max(1, int(config.checkpoint_min_epoch))
            if eligible_for_selection:
                checkpoint_candidates.append((int(epoch + 1), float(checkpoint_mmd2), current_eval, b_full.copy(), y_full.copy()))
                if config.checkpoint_selection == 'final' or (config.checkpoint_selection in {'min_target_mmd', 'target_mmd_plateau'} and checkpoint_mmd2 < selected_mmd2):
                    selected_mmd2 = float(checkpoint_mmd2)
                    selected_eval = current_eval
                    selected_b = b_full.copy()
                    selected_y = y_full.copy()
                    selected_epoch = int(epoch + 1)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    history['elapsed_sec'] = elapsed
    assert final_b is not None and final_y is not None and (final_eval is not None)
    if config.checkpoint_selection == 'target_mmd_plateau' and checkpoint_candidates:
        minimum_mmd2 = min((candidate[1] for candidate in checkpoint_candidates))
        relative_tolerance = max(0.0, float(config.checkpoint_mmd_rel_tolerance))
        plateau_limit = minimum_mmd2 * (1.0 + relative_tolerance)
        plateau_candidates = [candidate for candidate in checkpoint_candidates if candidate[1] <= plateau_limit]
        (selected_epoch, selected_mmd2, selected_eval, selected_b, selected_y) = max(plateau_candidates, key=lambda candidate: candidate[0])
    if selected_b is None or selected_y is None or selected_eval is None:
        selected_b = final_b
        selected_y = final_y
        selected_eval = final_eval
        selected_mmd2 = float(final_mmd2)
        selected_epoch = int(config.num_epochs)
    history['selection_rule'] = 'fixed final epoch' if config.checkpoint_selection == 'final' else 'minimum target-copula MMD checkpoint' if config.checkpoint_selection == 'min_target_mmd' else 'latest checkpoint on target-copula MMD plateau'
    history['selected_mmd2'] = float(selected_mmd2)
    history['selected_epoch'] = int(selected_epoch)
    with torch.no_grad():
        raw_y = (x_data @ b_matrix.T).detach().cpu().numpy().astype(np.float64)
        raw_b = b_matrix.detach().cpu().numpy().astype(np.float64)
    history['final_outputs'] = {'raw': (raw_y, raw_b), 'ema': (final_y, final_b)}
    history['rng_states'] = {'batch_final': batch_generator.get_state().cpu().tolist()}
    return (selected_y, selected_b, {**history, 'best_eval': selected_eval})
