from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import argparse
import subprocess
import sys
import time
from pathlib import Path

A1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(A1_DIR))
import a1_common as C  


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", type=int, default=[1, 2, 3, 4, 5], choices=[1, 2, 3, 4, 5])
    ap.add_argument("--methods", nargs="+", default=None, choices=list(C.METHODS),
                    help="default: the methods planned for each experiment (a1_common.DEFAULT_METHODS)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--development", action="store_true")
    args = ap.parse_args()
    log = A1_DIR / "outputs" / ("run_development.log" if args.development else "run.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for e in args.experiments:
        planned = C.DEFAULT_METHODS[e]
        chosen = planned if args.methods is None else [m for m in args.methods if m in C.available_methods(e)]
        jobs += [(c, m) for m in chosen for c in C.cases(e, args.development)]
    print(f"{len(jobs)} executions planned", flush=True)
    t_start = time.time()
    for i, (case, method) in enumerate(jobs, 1):
        cmd = [sys.executable, str(A1_DIR / "run_case.py"), "--experiment", str(case["experiment"]),
               "--seed", str(case["seed"]), "--family", case["family"], "--profile", case["profile"],
               "--N", str(case["N"]), "--method", method, "--device", args.device]
        if "ratio" in case:
            cmd += ["--ratio", str(case["ratio"])]
        print(f"[{i}/{len(jobs)}] {C.case_id(case)} {method}", flush=True)
        with log.open("a", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            fh.write(proc.stdout)
        last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        print("    " + last, flush=True)
        if proc.returncode != 0:
            print(f"    !! exit code {proc.returncode}; see {log}", flush=True)
    print(f"Finished in {(time.time() - t_start) / 60:.1f} min. Next: python experiments/comparisons/summarize_a1.py", flush=True)


if __name__ == "__main__":
    main()
