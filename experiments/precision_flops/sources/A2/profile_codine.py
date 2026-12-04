from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import argparse
import cProfile
import os
import pstats
import subprocess
import sys
from pathlib import Path

A2_DIR = Path(__file__).resolve().parent
OUT = A2_DIR / "outputs" / "profile"
GROUPS = {   
    "codine_kl_objective": "critic objective (forward/backward)",
    "explicit_b_gradient": "separator gradient (smoothed CDF derivatives, M^2 D^2)",
    "smooth_cdf_pdf": "smoothed pseudo-observations (M^2 D)",
    "silverman_bandwidth": "bandwidths",
    "evaluate_demixing": "checkpoint recovery scores (CPU, diagnostics)",
    "copula_mmd2_score": "checkpoint target-MMD (CPU, selection rule)",
    "sample_target_copula": "target-copula sampling",
    "pca_whiten": "whitening",
    "step": "optimiser steps (Adam)",
    "sample_batch": "mini-batch sampling",
}


def child(mode: str):
    sys.path.insert(0, str(A2_DIR))
    import a2_methods  
    import a1_common as C
    from codine_experiment_utils import publication_config, run_codine_on_observations
    from dataclasses import replace
    sc = C.make_scenario(dict(experiment=2, family="fgm", profile="laplace_tanh", seed=0, N=C.N_SAMPLES))
    cfg = publication_config(seed=0, n_samples=C.N_SAMPLES, n_src=2, num_epochs=800, high_dim_epochs=1200,
                             orthogonal_demixing=False, checkpoint_selection="target_mmd_plateau")
    cfg = replace(cfg, milestones=(600,))
    import torch
    if torch.cuda.is_available():
        a = torch.randn(256, 256, device="cuda"); (a @ a).sum().item(); torch.cuda.synchronize()
    pr = cProfile.Profile()
    pr.enable()
    row = run_codine_on_observations(sc["X"], sc["S"], sc["A_eff"], seed=0, config=cfg,
                                     target_copula_family="fgm", target_copula_param=0.9)
    pr.disable()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"profile_{mode}.txt").open("w", encoding="utf-8") as fh:
        fh.write(f"total time_total(s) reported by the wrapper: {row['time_total(s)']:.2f}\n")
        st = pstats.Stats(pr, stream=fh).sort_stats("cumulative")
        st.print_stats(60)
    stats = pstats.Stats(pr).stats
    total = row["time_total(s)"]
    lines = [f"mode={mode}", f"total={total:.3f}"]
    for (fname, line, func), (cc, nc, tt, ct, callers) in stats.items():
        if func in GROUPS:
            lines.append(f"{func}\t{ct:.3f}\t{nc}")
    (OUT / f"breakdown_{mode}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{mode}: total {total:.2f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", choices=["normal", "blocking"])
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return
    for mode in ["normal", "blocking"]:
        env = dict(os.environ)
        if mode == "blocking":
            env["CUDA_LAUNCH_BLOCKING"] = "1"
        subprocess.run([sys.executable, __file__, "--child", mode], env=env, check=True)



if __name__ == "__main__":
    main()
