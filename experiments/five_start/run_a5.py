from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import argparse
import json
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

A5_DIR = Path(__file__).resolve().parent
ROOT = REPO_ROOT
for p in (str(ROOT), str(REPO_ROOT / 'experiments/comparisons')):
    if p not in sys.path:
        sys.path.insert(0, p)
OUT = A5_DIR / "outputs"
CODINE = "Copula-CODINE BSS"
RESTART_STRIDE = 1000
CRIT_SEEDS = (0, 1, 2)
CRIT_SAMPLES = 2048
REF_SEED = 777


def published_row(case):
    import pandas as pd
    import a1_common as C
    d = pd.read_csv(C.BASELINE[case["experiment"]])
    d = d[(d.Method == CODINE) & (d.seed == case["seed"])]
    if case["experiment"] == 3:
        d = d[d.N_samples == case["N"]]
    if case["experiment"] == 4:
        d = d[np.isclose(d.theta_ratio_requested.astype(float), case["ratio"])]
    if case["experiment"] == 5:
        d = d[(d.source_copula_family == case["family"]) & (d.source_profile == case["profile"])]
    if len(d) != 1:
        raise RuntimeError(f"published CODINE row not found uniquely for {case}: {len(d)}")
    return d.iloc[0]


def out_path(case, r):
    import a1_common as C
    return OUT / f"exp{case['experiment']}" / f"{C.case_id(case)}_r{r}.json"


def worker(case, r, device_pref):
    import torch
    import a1_common as C
    import codine_experiment_utils as U
    from copula_codine_bss_demo import TrainConfig, copula_mmd2_score
    from copula_target_samplers import sample_target_copula
    from bss_metrics import evaluate_sources

    U.retain_evaluation = lambda *a, **k: ""          
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    sc = C.make_scenario(case)
    pairing = C.verify_pairing(case, sc)
    if pairing["status"] == "MISMATCH":
        raise RuntimeError(f"MISMATCH with published data: {pairing}")
    row = published_row(case)
    cfg_dict = json.loads(row["meta.replay_config_json"])
    names = {f.name for f in fields(TrainConfig)}
    cfg_dict = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg_dict.items() if k in names}
    cfg = TrainConfig(**cfg_dict)
    family = str(row["meta.target_copula_family"])
    param = float(row["meta.target_copula_param"])
    seed_r = int(case["seed"]) + RESTART_STRIDE * int(r)
    if torch.cuda.is_available():
        a = torch.randn(256, 256, device="cuda"); (a @ a).sum().item(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = U.run_codine_on_observations(sc["X"], sc["S"], sc["A_eff"], seed=seed_r, config=cfg,
                                       target_copula_family=family, target_copula_param=param,
                                       return_estimates=True)
    wall = time.perf_counter() - t0
    if res.get("status") != "ok":
        out = dict(case=case, restart=r, status="error", error=res.get("error_message"), wall=wall)
    else:
        y = np.asarray(res["_Y"], dtype=np.float64)
        ref, _ = sample_target_copula(size=max(4096, len(y)), n_src=y.shape[1], family=family,
                                      param=param, seed=REF_SEED)
        crit = float(np.mean([copula_mmd2_score(y, ref, seed=s, max_samples=CRIT_SAMPLES)
                              for s in CRIT_SEEDS]))
        m = evaluate_sources(y, sc["S"])
        out = dict(case=case, restart=r, training_seed=seed_r, status="ok", crit=crit,
                   snr=float(res["SNR(dB)"]), snr_check=float(m["mean_snr_db"]), mse=float(res["MSE"]),
                   amari=float(res["Amari"]), abs_r=float(res["|r|"]),
                   selected_epoch=res.get("meta.selected_epoch"),
                   selected_target_mmd2=res.get("meta.selected_target_mmd2"),
                   time_total=float(res["time_total(s)"]), wall=wall,
                   published_snr=float(row["SNR(dB)"]), pairing=pairing["status"],
                   device=str(res.get("meta.device")), W=np.asarray(res["_W"]).tolist(),
                   target_family=family, target_param=param)
    p = out_path(case, r)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, default=float), encoding="utf-8")
    msg = (f"SNR {out['snr']:.2f} dB, crit {out['crit']:.3e}, {out['time_total']:.1f} s"
           + (f" (published {out['published_snr']:.2f})" if r == 0 else "")) if out["status"] == "ok" else "error"
    print("RESULT " + msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, metavar=("CASE_JSON", "RESTART"))
    ap.add_argument("--experiments", type=int, nargs="+", default=[2, 3, 5], choices=[2, 3, 4, 5])
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--development", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker(json.loads(a.worker[0]), int(a.worker[1]), a.device); return
    import a1_common as C
    cases = [c for e in a.experiments for c in C.cases(e)]
    if a.development:
        cases, a.restarts = [C.cases(2)[0]], 2
    jobs = [(c, r) for r in range(a.restarts) for c in cases]
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "run_a5.log"
    print(f"{len(jobs)} executions planned ({len(cases)} cases x {a.restarts} restarts)", flush=True)
    t_all = time.time()
    for i, (c, r) in enumerate(jobs, 1):
        tag = f"{C.case_id(c)} r={r}"
        if out_path(c, r).exists():
            print(f"[{i}/{len(jobs)}] SKIP {tag}"); continue
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(c), str(r),
               "--device", a.device]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT))
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"### {tag}\n{p.stdout}\n")
        res = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if "MISMATCH" in p.stdout:
            print(f"[{i}/{len(jobs)}] {tag}: MISMATCH — stop"); sys.exit(2)
        print(f"[{i}/{len(jobs)}] {tag}: " + (res[0][7:] if res else f"FAILED (exit {p.returncode}), see log"),
              flush=True)
    print(f"Finished in {(time.time() - t_all) / 60:.1f} min. Next: python experiments/five_start/summarize_a5.py")


if __name__ == "__main__":
    main()
