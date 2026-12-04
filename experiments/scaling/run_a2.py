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

A2_DIR = Path(__file__).resolve().parent
METHODS = ['codine', 'keziou32', 'keziou64', 'ccca_known']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=[2000, 4000, 7000])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keziou-iters", type=int, default=150)
    ap.add_argument("--development", action="store_true")
    a = ap.parse_args()
    if a.development:
        a.sizes, a.seeds, a.keziou_iters = [500], [0], 40
    log = A2_DIR / "outputs" / "run_a2.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(n, s, m) for n in a.sizes for m in a.methods for s in a.seeds]
    print(f"{len(jobs)} executions planned", flush=True)
    t = time.time()
    for i, (n, s, m) in enumerate(jobs, 1):
        cmd = [sys.executable, str(A2_DIR / "run_case_a2.py"), "--N", str(n), "--seed", str(s),
               "--method", m, "--device", a.device, "--keziou-iters", str(a.keziou_iters)]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(p.stdout)
        last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        print(f"[{i}/{len(jobs)}] {last}", flush=True)
        if p.returncode != 0:
            print(f"    !! exit code {p.returncode}; see {log}", flush=True)
    print(f"Finished in {(time.time() - t) / 60:.1f} min. Next: python experiments/scaling/summarize_a2.py", flush=True)


if __name__ == "__main__":
    main()
