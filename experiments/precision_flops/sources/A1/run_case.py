from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from repo_bootstrap import REPO_ROOT


import argparse
import gc
import json
import platform
import threading
import time

import numpy as np

import a1_common as C


class RssMonitor:

    def __init__(self):
        try:
            import psutil
            self.proc = psutil.Process()
        except Exception:
            self.proc = None
        self.peak = 0
        self._stop = threading.Event()

    def __enter__(self):
        if self.proc is not None:
            self.peak = self.proc.memory_info().rss
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
        return self

    def _loop(self):
        while not self._stop.wait(0.1):
            self.peak = max(self.peak, self.proc.memory_info().rss)

    def __exit__(self, *exc):
        self._stop.set()
        if self.proc is not None:
            self.peak = max(self.peak, self.proc.memory_info().rss)


def call_method(key: str, sc: dict, case: dict, device: str) -> dict:
    fam = 'fgm' if case['family'] == 'independence' else case['family']
    if key == 'ccca_known':
        from methods_a1.ccca_variants import run_ccca_variant
        mode = 'known_parameter'
        return run_ccca_variant(sc['X'], fam, mode, theta=sc['param'], device=device)
    if key == 'corinfomax':
        from methods_a1.corinfomax_wrapper import run_corinfomax
        return run_corinfomax(sc['X'])
    if key == 'ecopica':
        from methods_a1.ecopica import run_ecopica
        return run_ecopica(sc['X'])
    raise ValueError(key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", type=int, required=True, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--N", type=int, default=C.N_SAMPLES)
    ap.add_argument("--ratio", type=float, default=None, help="Exp. 4 only: theta/theta_max")
    ap.add_argument("--method", required=True, choices=list(C.METHODS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    if args.method in ("corinfomax", "ecopica"):
        device = "cpu"                                   

    case = dict(experiment=args.experiment, family=args.family, profile=args.profile,
                seed=args.seed, N=args.N)
    if args.experiment == 4:
        case["ratio"] = float(args.ratio)
    if args.experiment == 1 and args.method not in C.METHODS_EXP1:
        raise SystemExit(f"{args.method} has no independence-target version (Exp. 1).")
    cid = C.case_id(case)
    out = C.output_dir(case) / args.method
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{cid}.json").exists():
        print(f"SKIP {cid} {args.method} (already done)")
        return

    sc = C.make_scenario(case)
    pairing = C.verify_pairing(case, sc)
    if pairing["status"] == "MISMATCH":
        raise RuntimeError(f"Data differ from the published comparators: {pairing}")
    if device == "cuda":
        a = torch.randn(256, 256, device="cuda")
        (a @ a).sum().item()
        torch.cuda.synchronize()
    if args.method == "corinfomax":
        from methods_a1.corinfomax_wrapper import warmup
        warmup()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    with RssMonitor() as mon:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        status, err = "ok", None
        try:
            res = call_method(args.method, sc, case, device)
        except Exception as exc:                          
            status, err, res = "failure", repr(exc), None
        if device == "cuda":
            torch.cuda.synchronize()
        total = time.perf_counter() - t0
    peak_cuda = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None

    row = dict(case, case_id=cid, method_key=args.method, Method=C.method_label(args.experiment, args.method),
               status=status, error=err, device=device, threads=args.threads,
               **{"time_total(s)": total}, pairing=json.dumps(pairing),
               peak_cuda_allocated_bytes=peak_cuda, peak_rss_bytes=int(mon.peak),
               protocol_param=sc["param"],
               known_parameter_given=args.method.endswith("_known") or args.experiment == 1,
               metric_version=C.METRIC_VERSION, torch_version=torch.__version__,
               python=platform.python_version(),
               gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)
    if res is not None:
        y, w = np.asarray(res["Y"], float), np.asarray(res["W"], float)
        if np.isfinite(y).all() and np.isfinite(w).all():
            row.update(C.evaluate(res["name"], y, w, sc["S"], sc["A_eff"]))
            row["Method"] = C.method_label(args.experiment, args.method)
            if case["experiment"] == 2:
                row.update(C.rank_copula_fgm(y, sc["S"]))
            row["oracle_rotation_snr"] = C.oracle_rotation_snr(sc["X"], sc["S"])
        else:
            row["status"] = "numerical_failure"
        row["time_core(s)"] = float(res.get("elapsed", np.nan))
        row.update({f"meta.{k}": (json.dumps(v) if isinstance(v, (list, dict)) else v)
                    for k, v in res.get("meta", {}).items()})
        np.savez_compressed(out / f"{cid}.npz", Y=y, W=w, S=sc["S"], A=sc["A_eff"], X=sc["X"])
        if "history" in res:
            (out / f"{cid}_history.json").write_text(json.dumps(res["history"]), encoding="utf-8")
    (out / f"{cid}.json").write_text(json.dumps(row, indent=2, default=float), encoding="utf-8")
    print(f"DONE {cid} {args.method} status={row['status']} "
          f"SNR={row.get('SNR(dB)', float('nan')):.2f} time={total:.1f}s "
          f"stop={row.get('meta.stop_reason')}", flush=True)


if __name__ == "__main__":
    main()
