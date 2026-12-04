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
from pathlib import Path

import numpy as np

A6_DIR = Path(__file__).resolve().parent
ROOT = REPO_ROOT
for p in (str(ROOT), str(REPO_ROOT / 'experiments/comparisons')):
    if p not in sys.path:
        sys.path.insert(0, p)
OUT = A6_DIR / "outputs"


PUBLISHED = REPO_ROOT / 'experiments/exp6' / "outputs" / "exp4_gumbel_tau030_runs.csv"
TAU = 0.30
THETA = 1.0 / (1.0 - TAU)
N = 20000


def worker(seed: int, device: str):
    import pandas as pd
    import torch
    import a1_common as C
    from experience_4.run_exp4_gumbel_tau_dimensionality import make_scenario
    from methods_a1.ccca_variants import run_ccca_variant

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    s, x, a_eff, meta = make_scenario(n_src=2, seed=seed, n_samples=N, kendall_tau=TAU)
    pub = pd.read_csv(PUBLISHED)
    pub = pub[(pub.D == 2) & (pub.seed == seed)].iloc[0]
    gaps = {k: abs(float(meta[k]) - float(pub[k])) for k in ("empirical_tau_mean", "mixing_condition_number")}
    if max(gaps.values()) > 1e-9:
        print(f"MISMATCH with published Exp. 6 data: {gaps}", flush=True)
        raise SystemExit(2)
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    if dev == "cuda":
        a = torch.randn(256, 256, device="cuda"); (a @ a).sum().item(); torch.cuda.synchronize()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    res = run_ccca_variant(x, "gumbel", "known_parameter", theta=THETA, device=dev)
    if dev == "cuda":
        torch.cuda.synchronize()
    total = time.perf_counter() - t0
    y, w = np.asarray(res["Y"], float), np.asarray(res["W"], float)
    row = dict(seed=seed, D=2, N=N, method="ccca_known", status="ok", time_total=total,
               time_core=float(res.get("elapsed", np.nan)), pairing="ok", pairing_gaps=gaps,
               codine_published_snr=float(pub["SNR(dB)"]), codine_published_time=float(pub["time_total(s)"]),
               peak_cuda_gb=(torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else None,
               meta={k: v for k, v in res.get("meta", {}).items() if isinstance(v, (int, float, str, bool))})
    row.update(C.evaluate(res.get("name", "CCCA"), y, w, s, a_eff))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"seed{seed}.json").write_text(json.dumps(row, indent=2, default=float), encoding="utf-8")
    print(f"RESULT seed={seed} SNR={row['SNR(dB)']:.2f} dB time={total:.1f} s "
          f"(CODINE published {row['codine_published_snr']:.2f} dB)", flush=True)


def summary():
    import pandas as pd
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("seed*.json"))]
    if not rows:
        print("No A6 results yet."); return
    d = pd.DataFrame(rows)
    pub = pd.read_csv(PUBLISHED)
    pub = pub[pub.D == 2].set_index("seed")
    d["codine_published_snr"] = d.seed.map(pub["SNR(dB)"])
    d["codine_published_time"] = d.seed.map(pub["time_total(s)"])
    ok = d[d.status == "ok"]
    if len(ok):
        (OUT / "rows_a6.tex").write_text(
            rf"2 & 20000 & \revisiontext{{CCCA (known \(\theta\))}} & \({ok['SNR(dB)'].mean():.2f}\pm{ok['SNR(dB)'].std():.2f}\) & "
            rf"\({ok['|r|'].mean():.6f}\pm{ok['|r|'].std():.6f}\) & \({ok['MSE'].mean():.4f}\pm{ok['MSE'].std():.4f}\) & "
            rf"\({ok['Amari'].mean():.4f}\pm{ok['Amari'].std():.4f}\) & \({ok['time_total'].mean():.2f}\pm{ok['time_total'].std():.2f}\) \\" + "\n",
            encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=float, default=2700.0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.worker is not None:
        worker(a.worker, a.device); return
    if not a.summary:
        OUT.mkdir(parents=True, exist_ok=True)
        for s in a.seeds:
            if (OUT / f"seed{s}.json").exists():
                print(f"SKIP seed {s}"); continue
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(s), "--device", a.device]
            t = time.time()
            try:
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   cwd=str(ROOT), timeout=a.timeout)
                (OUT / f"seed{s}.log").write_text(p.stdout, encoding="utf-8")
                if "MISMATCH" in p.stdout:
                    print(p.stdout[-500:]); sys.exit(2)
                res = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
                print(res[0] if res else f"seed {s}: FAILED (see experiments/ccca_d2/outputs/seed{s}.log)", flush=True)
                if not res:
                    import pandas as pd
                    pub = pd.read_csv(PUBLISHED); pub = pub[(pub.D == 2) & (pub.seed == s)].iloc[0]
                    (OUT / f"seed{s}.json").write_text(json.dumps(dict(seed=s, status="failure", time_total=time.time() - t,
                        codine_published_snr=float(pub["SNR(dB)"]), codine_published_time=float(pub["time_total(s)"]))),
                        encoding="utf-8")
            except subprocess.TimeoutExpired:
                print(f"seed {s}: timeout after {a.timeout:.0f} s", flush=True)
                import pandas as pd
                pub = pd.read_csv(PUBLISHED); pub = pub[(pub.D == 2) & (pub.seed == s)].iloc[0]
                (OUT / f"seed{s}.json").write_text(json.dumps(dict(seed=s, status="timeout", time_total=a.timeout,
                    codine_published_snr=float(pub["SNR(dB)"]), codine_published_time=float(pub["time_total(s)"]))),
                    encoding="utf-8")
    summary()


if __name__ == "__main__":
    main()
