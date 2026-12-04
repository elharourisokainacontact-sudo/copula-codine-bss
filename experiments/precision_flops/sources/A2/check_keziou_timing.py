from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

A2_DIR = Path(__file__).resolve().parent
ROOT = REPO_ROOT
OUT = A2_DIR / "outputs" / "keziou_timing"
PUB = {2: ROOT / 'artifacts/metrics/revision_20260917/experience_2/outputs/exp2_dependent_runs.csv',
       3: ROOT / 'artifacts/metrics/revision_20260917/experience_3/outputs/exp3_scalability_runs.csv'}


def worker(n, seed, dtype):
    import torch
    import a2_methods  
    import a1_common as C
    from bss_metrics import evaluate_sources
    from methodes.keziou_method import run_keziou

    torch.backends.cuda.matmul.allow_tf32 = False
    exp = 2 if n == C.N_SAMPLES else 3
    case = dict(experiment=exp, family="fgm", profile="laplace_tanh", seed=seed, N=n)
    sc = C.make_scenario(case)
    pairing = C.verify_pairing(case, sc)["status"]
    if pairing == "MISMATCH":
        raise RuntimeError("MISMATCH with published data")
    a = torch.randn(256, 256, device="cuda"); (a @ a).sum().item(); torch.cuda.synchronize()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    res = run_keziou(sc["X"], theta_pair=0.9, num_epochs=30, learning_rate=1.0, schedule_power=0.8,
                     device="cuda", require_gpu=True, torch_dtype=dtype)
    wall = time.perf_counter() - t0
    snr = evaluate_sources(np.asarray(res["Y"]), sc["S"])["mean_snr_db"]
    print("RESULT " + json.dumps(dict(N=n, seed=seed, dtype=dtype, pairing=pairing, snr=float(snr),
                                      time_core=float(res["elapsed"]), wall=wall,
                                      peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9,
                                      gpu=torch.cuda.get_device_name(0))), flush=True)


def published(n, seed):
    exp = 2 if n == 4000 else 3
    d = pd.read_csv(PUB[exp])
    d = d[d.Method.str.contains("Keziou") & (d.N_samples == n) & (d.seed == seed)]
    return (float(d["SNR(dB)"].iloc[0]), float(d["time_core(s)"].iloc[0])) if len(d) else (np.nan, np.nan)


def traced30(n, seed, dtype):
    p = A2_DIR / "outputs" / f"N{n}" / ("keziou64" if dtype == "float64" else "keziou32") / f"seed{seed}.json"
    if not p.exists():
        return np.nan
    t = [x for x in json.loads(p.read_text(encoding="utf-8"))["trace"] if x["iteration"] == 30]
    return t[0]["time_train"] if t else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3)
    ap.add_argument("--sizes", type=int, nargs="+", default=[2000, 4000, 7000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    if a.worker:
        worker(int(a.worker[0]), int(a.worker[1]), a.worker[2])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "raw.jsonl"
    done = set()
    if raw.exists():
        for line in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); done.add((r["N"], r["seed"], r["dtype"]))
    jobs = [(n, s, d) for n in a.sizes for d in ("float64", "float32") for s in a.seeds]
    for i, (n, s, d) in enumerate(jobs, 1):
        if (n, s, d) in done:
            print(f"[{i}/{len(jobs)}] SKIP N={n} seed={s} {d}"); continue
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(n), str(s), d],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT))
        res = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not res:
            print(f"[{i}/{len(jobs)}] FAILED N={n} seed={s} {d}\n{p.stdout[-2000:]}"); continue
        r = json.loads(res[0][7:])
        with raw.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"[{i}/{len(jobs)}] N={n} seed={s} {d}: {r['time_core']:.2f} s, SNR {r['snr']:.2f} dB, "
              f"peak {r['peak_gpu_gb']:.2f} GB", flush=True)

    rows = [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame(rows)
    df["pub_snr"], df["pub_time"] = zip(*[published(n, s) for n, s in zip(df.N, df.seed)])
    df["a2_traced_time@30"] = [traced30(n, s, d) for n, s, d in zip(df.N, df.seed, df.dtype)]
    df.to_csv(OUT / "timing.csv", index=False)


if __name__ == "__main__":
    main()
