from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'artifacts/metrics/revision_20260917/smoothing_sensitivity'
ARCHIVE = ROOT / 'artifacts/metrics/revision_20260917/experience_2/outputs/exp2_dependent_runs.csv'
SETTINGS = ((1., 1024), (.5, 1024), (2., 1024), (1., 256), (1., 512), (1., 2048))


def tag(alpha, batch, seed):
    return f'alpha{alpha:g}_batch{batch}_seed{seed}'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(alpha, batch, seed, frozen_reference=False):
    import numpy as np
    import pandas as pd
    import torch
    import copula_codine_bss_demo as demo
    import codine_experiment_utils as helpers
    from audit_metrics.recalculate_article_tables import scenario
    from bss_metrics import evaluate_sources

    assert torch.cuda.is_available(), 'The publication protocol requires CUDA.'
    torch.set_num_threads(6)
    rows = pd.read_csv(ARCHIVE)
    old = rows.loc[rows.Method.eq('Copula-CODINE BSS') & rows.seed.eq(seed)].iloc[0].to_dict()
    config = demo.TrainConfig(**json.loads(old['meta.replay_config_json']))
    cfg = replace(config, batch_size=batch)
    s, x, a, _ = scenario(2, old)
    with np.load(ROOT / old['meta.evaluation_artifact']) as prior:
        assert np.array_equal(s, prior['S'])
        archived_y = prior['Y'].copy()
    original_bandwidth = demo.silverman_bandwidth
    bandwidths = []
    fixed_h = None
    calibration = None
    if frozen_reference:

        x_white, _ = demo.pca_whiten(x)
        indices = np.random.default_rng(900000 + seed).choice(len(x), 1024, replace=False)
        initial = torch.tensor(x_white[indices], dtype=torch.float32, device='cuda')
        fixed_h = torch.stack([original_bandwidth(initial[:, j]) for j in range(2)]).detach()
        calibration = dict(reference_batch_size=1024, seed=900000+seed,
                           indices=indices.tolist(), separator='identity in whitened coordinates',
                           fixed_h=fixed_h.cpu().tolist(),
                           observations_only=True, performed_before_training=True)
        del initial

    def scaled_bandwidth(y):
        if fixed_h is None:
            base = original_bandwidth(y)
            h = base if alpha == 1 else base * alpha
        else:
            h = fixed_h[len(bandwidths) % 2]
        bandwidths.append(h.detach())
        return h

    demo.silverman_bandwidth = scaled_bandwidth
    original_train = helpers.train_codine_bss
    original_eval = demo.evaluate_demixing
    captured = {}

    def capture_evaluation(y, sources, b, mixing):

        captured['final_y'] = y.copy()
        captured['final_b'] = b.copy()
        return original_eval(y, sources, b, mixing)

    def capture_training(*args, **kwargs):
        y, b, history = original_train(*args, **kwargs)
        captured['history'] = history
        return y, b, history

    demo.evaluate_demixing = capture_evaluation
    helpers.train_codine_bss = capture_training
    warm = torch.ones((32, 32), device='cuda')
    warm = warm @ warm
    torch.cuda.synchronize()
    del warm
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = helpers.run_codine_on_observations(
        x, s, a, seed=seed, config=cfg, target_copula_family='fgm',
        target_copula_param=.9, target_reference_size=int(old['meta.target_reference_size']),
        return_estimates=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    assert result['status'] == 'ok', result
    y, w = result.pop('_Y'), result.pop('_W')
    bws = torch.stack(bandwidths).cpu().numpy().astype(float)
    assert len(bws) == 800 * 4 * 2
    if alpha == 1 and batch == 1024 and not frozen_reference:
        difference = float(np.max(np.abs(y - archived_y)))
        assert difference < 1e-8, difference
    else:
        difference = None
    ident = tag(alpha, batch, seed)
    np.savez_compressed(OUT / f'{ident}.npz', Y=y, S=s, X=x, W=w, A=a,
                        Y_final=captured['final_y'], B_final_whitened=captured['final_b'],
                        bandwidths=bws)
    final = evaluate_sources(captured['final_y'], s)
    payload = dict(alpha=alpha, batch_size=batch, seed=seed, status='ok',
        bandwidth_mode='frozen_initial_reference' if frozen_reference else 'adaptive',
        calibration=calibration,
        total_seconds=seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        bandwidth_min=float(bws.min()), bandwidth_median=float(np.median(bws)),
        bandwidth_max=float(bws.max()), bandwidth_calls=len(bws),
        bandwidth_at_floor_fraction=float(np.mean(np.isclose(bws, alpha * .05))),
        separator_updates=800, critic_updates=2400,
        source_row_visits=3200 * batch, target_row_visits=2400 * batch,
        baseline_output_max_abs_difference=difference,
        config=asdict(cfg), archived_config=asdict(config), result=result,
        final_metrics=final, history=captured['history'],
        arrays=f'{ident}.npz', arrays_sha256=digest(OUT / f'{ident}.npz'),
        source_sha256=hashlib.sha256(s.tobytes()).hexdigest(),
        observations_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
            cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
            dtype='float32', torch_cpu_threads=torch.get_num_threads(),
            allow_tf32=torch.backends.cuda.matmul.allow_tf32),
        implementation_sha256={p:digest(ROOT / p) for p in
            ['copula_codine_bss_demo.py', 'codine_experiment_utils.py', 'copula_target_samplers.py']})
    (OUT / f'{ident}.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'DONE {ident}: {seconds:.2f}s, SNR={result["SNR(dB)"]:.4f}, MSE={result["MSE"]:.6g}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--alpha', type=float, default=1.)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args.alpha, args.batch, args.seed)
        return
    protocol = dict(benchmark='Exp. 2, Table 6', N=4000, D=2, theta=.9,
        seeds=list(range(5)), settings=[dict(alpha=a,batch_size=b) for a,b in SETTINGS],
        bandwidth='alpha * max(0.05, 0.9 * min(std, IQR/1.34 + EPS) * M**(-1/5))',
        design='One factor at a time; fixed optimizer updates, not equal sample visits.',
        budget='800 separator and 2400 critic updates for every run',
        selection='Unchanged target-MMD plateau rule; no new evaluation metric used for selection.',
        reference='Same target pool seed 100000+seed and size 4096.',
        timing='Fresh process, CUDA warmup outside timer, synchronized endpoints; preprocessing, target sampling, checkpoints, output retention included; external rank scores excluded.',
        rationale='Bandwidth halved/doubled around implemented rule; batch powers of two from one quarter to twice 1024, all below N=4000.',
        batch_caveat='Silverman bandwidth remains adaptive to M; holding alpha=1 holds the rule fixed, not the realized numeric bandwidth.',
        archive_sha256=digest(ARCHIVE))
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    for seed in range(5):

        settings = SETTINGS[seed % len(SETTINGS):] + SETTINGS[:seed % len(SETTINGS)]
        for alpha, batch in settings:
            ident = tag(alpha, batch, seed)
            if (OUT / f'{ident}.json').exists():
                print(f'SKIP {ident}', flush=True)
                continue
            print(f'START {ident}', flush=True)
            with (OUT / f'{ident}.log').open('w', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-u', __file__, '--worker', '--alpha', str(alpha),
                    '--batch', str(batch), '--seed', str(seed)], cwd=ROOT, stdout=log,
                    stderr=subprocess.STDOUT, check=True)
            p = json.loads((OUT / f'{ident}.json').read_text(encoding='utf-8'))
            print(f'DONE {ident}: {p["total_seconds"]:.2f}s; SNR={p["result"]["SNR(dB)"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
