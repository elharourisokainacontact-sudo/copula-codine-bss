
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import argparse, contextlib, io, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAIR = REPO_ROOT / 'experiments/exp6_fairness'
sys.path.insert(0, str(FAIR))

from common import *  
from materialize import make_data
import copula_codine_bss_demo as demo
from codine_experiment_utils import pca_whiten
from copula_target_samplers import sample_target_copula
from experience_4.run_exp4_gumbel_tau_dimensionality import gumbel_dimension_config
import pandas as pd

REC = {"rn": [], "gnorm": []}

_orig_rn = demo.row_normalize_
def _rn(b):
    _orig_rn(b)
    REC["rn"].append(b.detach().cpu().numpy().astype(np.float64).copy())
demo.row_normalize_ = _rn

_orig_clip = torch.nn.utils.clip_grad_norm_
def _clip(params, *a, **k):
    params = [params] if isinstance(params, torch.Tensor) else list(params)
    out = _orig_clip(params, *a, **k)
    if len(params) == 1 and params[0].dim() == 2:
        REC["gnorm"].append(float(out))
    return out
torch.nn.utils.clip_grad_norm_ = _clip


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 3, 5, 8, 10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    pub = pd.read_csv(REPO_ROOT / 'data' / "exp6_codine_runs.csv")
    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for D in args.dims:
        for seed in args.seeds:
            t0 = time.perf_counter()
            data, _ = make_data(seed, D)
            x, s, ae = data["X"], data["S"], data["A_eff"]
            cfg = gumbel_dimension_config(seed, len(x), 1000, D)
            xw, white = pca_whiten(x)
            aw = white @ ae
            uv, _ = sample_target_copula(size=max(4096, len(x)), n_src=D,
                                         family="gumbel", param=10 / 7,
                                         seed=100000 + seed)
            REC["rn"].clear(); REC["gnorm"].clear()
            with contextlib.redirect_stdout(io.StringIO()):
                y, b, h = demo.train_codine_bss(xw, s, aw, cfg, reference_uv_np=uv)
            ev = demo.evaluate_demixing(y, s, b @ white, ae)

            n = int(cfg.num_epochs)
            if len(REC["rn"]) != 2 * n or len(REC["gnorm"]) != n:
                raise RuntimeError(f"D={D} seed={seed}: unexpected record counts "
                                   f"{len(REC['rn'])}, {len(REC['gnorm'])} for {n} updates")
            B_raw = np.stack(REC["rn"][0::2])
            B_eval = np.stack(REC["rn"][1::2])
            g = np.asarray(REC["gnorm"])
            np.savez_compressed(out_dir / f"D{D}_seed{seed}.npz",
                                B_raw=B_raw, B_eval=B_eval, grad_norm=g)

            p = pub[(pub["D"] == D) & (pub["seed"] == seed)]
            snr_pub = float(p["SNR(dB)"].iloc[0]) if len(p) else float("nan")
            row = dict(D=D, seed=seed, SNR_replay=float(ev["mean_snr_db"]),
                       SNR_published=snr_pub,
                       SNR_abs_diff=abs(float(ev["mean_snr_db"]) - snr_pub),
                       selected_update=int(h.get("selected_epoch", n)),
                       elapsed_s=time.perf_counter() - t0)
            eye = np.eye(D)
            for t in range(100, n + 1, 100):
                prev = eye if t == 100 else B_eval[t - 101]
                row[f"relchg_eval_{t}"] = rel(B_eval[t - 1], prev)
                row[f"gradnorm_mean_{t}"] = float(g[t - 100:t].mean())
            row["relchg_raw_per_update_last100"] = float(np.mean(
                [rel(B_raw[i], B_raw[i - 1]) for i in range(n - 100, n)]))
            rows.append(row)
            print(f"D={D} seed={seed} SNR replay {row['SNR_replay']:.4f} "
                  f"published {snr_pub:.4f} relchg(900->1000) "
                  f"{row[f'relchg_eval_{n}']:.2e} ({row['elapsed_s']:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(HERE / "stationarity_summary.csv", index=False)
    print("done ->", HERE / "stationarity_summary.csv")


if __name__ == "__main__":
    main()
