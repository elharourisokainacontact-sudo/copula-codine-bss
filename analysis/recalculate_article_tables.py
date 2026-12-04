from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
from repo_bootstrap import REPO_ROOT

import argparse
import ast
import gc
from dataclasses import asdict, replace
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from bss_metrics import METRIC_VERSION
from codine_experiment_utils import publication_config, run_codine_on_observations
from run_copula_codine_main_experiments import _mix_and_standardize
from experience_4.run_exp4_gumbel_tau_dimensionality import make_scenario, gumbel_dimension_config

REV = ROOT / 'artifacts/metrics/revision_20260917'
CODINE = "Copula-CODINE BSS"
FILES = {
    1: "exp1_independent", 2: "exp2_dependent", 3: "exp3_scalability",
    4: "exp4_gumbel_tau030", 5: "exp5_theta_sensitivity", 6: "exp6_multi_copula",
}
CONFIG_NAMES = {"ANICA-linear": "ANICA_LINEAR_CONFIG", "DDICA": "DDICA_CONFIG",
                "GB-ICA": "GB_ICA_CONFIG", "Standard DV": "STANDARD_DV_CONFIG",
                "DV-ICA": "STANDARD_DV_CONFIG", "FastICA": "FASTICA_CONFIG",
                "JADE": "JADE_CONFIG", "RADICAL": "RADICAL_CONFIG"}
FUNCTIONS = {"ANICA-linear": ("anica", "run_anica"), "DDICA": ("ddica", "run_ddica"),
             "GB-ICA": ("gb_ica", "run_gb_ica"), "Standard DV": ("standard_dv", "run_standard_dv"),
             "DV-ICA": ("standard_dv", "run_standard_dv"), "FastICA": ("fastica", "run_fastica"),
             "JADE": ("jade", "run_jade"), "RADICAL": ("radical", "run_radical")}


def json_value(value):
    if isinstance(value, (np.integer, np.floating)): return value.item()
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=json_value), encoding="utf-8")
    temporary.replace(path)


def config_from_builder(exp):
    path = ROOT / "analysis/inputs/method_configs.json"
    return json.loads(path.read_text(encoding="utf-8"))[str(exp)]


def cases():
    for exp, filename in FILES.items():
        frame = pd.read_csv(ROOT / f"experiments/exp{ {4: 6, 5: 4, 6: 5}.get(exp, exp) }/outputs/{filename}_runs.csv")
        if exp == 6: frame = frame.loc[frame.Method.isin([CODINE, "Keziou 2014 (matched copula)"])]
        rows = frame.to_dict("records")
        for row in rows:
            for column, default in (("N_samples", 4000), ("D", 2)):
                if pd.isna(row.get(column)): row[column] = default
        if exp == 3:

            rows = [r for r in rows if int(r["N_samples"]) in (1000, 2000, 5000, 7000)]
            for method in (CODINE, "Keziou 2014 (FGM theta>0)"):
                for seed in range(5):
                    if not any(r["Method"] == method and int(r["seed"]) == seed and int(r["N_samples"]) == 7000 for r in rows):
                        template = next(r for r in rows if r["Method"] == method and int(r["seed"]) == seed)
                        addition = {**template, "N_samples": 7000, "meta.batch_size": 1024}
                        if method == CODINE:
                            refresh = pd.read_csv(REPO_ROOT / 'experiments/exp3/outputs/exp3_codine_refresh_runs_7000_8000.csv')
                            matched = refresh.loc[refresh.N_samples.eq(7000) & refresh.seed.eq(seed)]
                            if len(matched) == 1: addition.update(matched.iloc[0].to_dict())
                            addition["meta.target_reference_size"] = 7000
                        rows.append(addition)
        for row in rows:
            key = [exp, row["Method"], int(row["seed"]), int(row.get("N_samples", 4000)),
                   int(row.get("D", 2)), row.get("source_profile", ""),
                   row.get("source_copula_family", ""), row.get("theta_ratio_requested", "")]
            identifier = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
            yield exp, identifier, row


def scenario(exp, old):
    seed, n, d = int(old["seed"]), int(old.get("N_samples", 4000)), int(old.get("D", 2))
    if exp == 4: return make_scenario(d, seed, n_samples=n)
    module = importlib.import_module(f"experience_{exp}.benchmark_utils")
    rng = np.random.default_rng(seed)
    meta = {}
    if exp == 1: s = module.build_base_sources(n, d, rng)
    elif exp == 6:
        s, meta = module.build_dependent_sources(n, old["source_profile"], rng,
                old["source_copula_family"], copula_param=float(old["source_copula_param"]))
    else:
        theta = float(old["theta_pair"]) if exp == 5 else 0.9
        s = module.build_dependent_sources(n, d, rng, copula_theta=theta)
    x, a, _ = _mix_and_standardize(s, rng, 15.0)
    return s, x, a, meta


def run_case(exp, old):

    gc.collect()
    torch.cuda.empty_cache()
    s, x, a, extra = scenario(exp, old)
    seed, n, d, name = int(old["seed"]), len(s), s.shape[1], old["Method"]
    if name == CODINE:
        epochs = int(old["meta.num_epochs"])
        selection = {"fixed final epoch": "final", "latest checkpoint on target-copula MMD plateau": "target_mmd_plateau",
                     "minimum target-copula MMD checkpoint": "min_target_mmd"}[old["meta.checkpoint_selection"]]
        if exp == 4: cfg = gumbel_dimension_config(seed, n, epochs, d)
        else:
            cfg = publication_config(seed, n, d, num_epochs=epochs, high_dim_epochs=epochs,
                  orthogonal_demixing=bool(old["meta.orthogonalize_b"]), checkpoint_selection=selection)
            if exp in (2, 3) or (exp == 5 and float(old["theta_ratio_requested"]) >= .8):
                cfg = replace(cfg, milestones=(600,))
        family, param = str(old["meta.target_copula_family"]), float(old["meta.target_copula_param"])
        result = run_codine_on_observations(x, s, a, seed=seed, config=cfg,
                target_copula_family=family, target_copula_param=param,
                target_reference_size=int(old.get("meta.target_reference_size", max(4096, n))))
        result["meta.replay_config_json"] = json.dumps(asdict(cfg))
        if exp == 4: result.update(extra)
    else:
        module = importlib.import_module(f"experience_{exp}.benchmark_utils")
        torch.cuda.synchronize()
        start = time.perf_counter()
        if name.startswith("Keziou"):
            from methodes.keziou_method import run_keziou
            from experience_6.run_exp6_multi_copula import _keziou_internal_effective_mixing
            fn = run_keziou
            cfg = dict(num_epochs=30, learning_rate=1., schedule_power=.8,
                       device="cuda", require_gpu=True, torch_dtype="float64")
            if exp == 6:
                cfg.update(copula_family=old["source_copula_family"], copula_param=float(old["source_copula_param"]))
            else: cfg["theta_pair"] = 0. if exp == 1 else float(old["theta_pair"]) if exp == 5 else .9
            whiten = exp == 6
        else:
            mod, function = FUNCTIONS[name]
            fn = getattr(importlib.import_module(f"methodes.{mod}_method"), function)
            cfg = config_from_builder(exp)[CONFIG_NAMES[name]].copy()
            accepted = inspect.signature(fn).parameters
            for key, value in old.items():
                argument = key.removeprefix("meta.")
                if key.startswith("meta.") and argument in accepted and pd.notna(value):
                    if argument == "milestones": value = ast.literal_eval(value) if isinstance(value, str) else value
                    if argument in ("num_epochs", "batch_size", "hidden_dim", "disc_updates", "mine_steps_per_E", "mine_layers", "torch_seed", "seed", "max_iter", "K", "reps", "n_components", "random_state"):
                        value = int(value)
                    cfg[argument] = value
            if name in ("ANICA-linear", "DDICA", "GB-ICA"): cfg.setdefault("torch_seed", seed)
            if name == "FastICA": cfg.setdefault("random_state", seed)
            if name == "RADICAL": cfg.setdefault("seed", seed)
            whiten = name not in ("FastICA", "JADE", "RADICAL")
        x_work, a_work = x, a
        if whiten: x_work, a_work, _, _ = module.whiten_observations_np(x, a)
        if name.startswith("Keziou"): a_work = _keziou_internal_effective_mixing(x_work, a_work)
        raw = fn(x_work, s, **cfg) if "S_np" in inspect.signature(fn).parameters else fn(x_work, **cfg)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        result = module.evaluate_method(name, raw["Y"], raw["W"], s, a_work)
        result.update({"status": "ok", "time_total(s)": elapsed, "time_core(s)": float(raw["elapsed"]),
                       "time(s)": float(raw["elapsed"]), "meta.replay_config_json": json.dumps(cfg)})
        result.update({f"meta.{key}": value for key, value in raw.get("meta", {}).items()})
    if result.get("status") != "ok": raise RuntimeError(str(result))

    merged = {k: v for k, v in old.items() if not k.startswith("meta.") and k not in
              {"SNR(dB)", "|r|", "MSE", "Amari", "perm", "time(s)", "time_total(s)", "time_core(s)", "time_preprocess(s)"}}
    merged.update(result)
    merged.update({"seed": seed, "D": d, "N_samples": n, "meta.recalculation_date": "2026-09-17"})
    merged["meta.cuda_cache_cleared_before_run"] = True
    if exp in (1, 2) and name == CODINE: merged["time(s)"] = result["time_total(s)"]
    for i in range(1, d + 1):
        if not np.isclose(merged[f"source_{i}.mse"], merged[f"source_{i}.mse_identity"], rtol=1e-7, atol=1e-10):
            raise ValueError("MSE/correlation identity failed")
    return merged


def summarize(exp, frame):
    groups = ["Method"] + ({3: ["N_samples"], 4: ["D", "N_samples"], 5: ["theta_ratio_requested"],
                            6: ["source_copula_family", "source_profile"]}.get(exp, []))
    metrics = [c for c in ["SNR(dB)", "|r|", "MSE", "Amari", "time(s)", "time_total(s)", "time_core(s)", "empirical_tau_mean"] if c in frame]
    table = frame.groupby(groups)[metrics].agg(["mean", "std", "median"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table = table.reset_index()
    table["meta.metric_version"] = METRIC_VERSION
    return table


def save_experiment(exp, plan):
    rows = []
    for planned_exp, identifier, _ in plan:
        path = REV / "cases" / f"{identifier}.json"
        if planned_exp == exp and path.exists(): rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows: return
    frame = pd.DataFrame(rows)
    output = REV / f"experience_{exp}/outputs"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / f"{FILES[exp]}_runs.csv", index=False)
    summarize(exp, frame).to_csv(output / f"{FILES[exp]}_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="1,2,3,5,6,4")
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required for original protocol")
    REV.mkdir(parents=True, exist_ok=True)

    for path in ROOT.glob("experiments/exp*/outputs/**/*.csv"):
        backup = REV / "original" / path.relative_to(ROOT)
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists(): shutil.copy2(path, backup)
    plan = list(cases())
    dump(REV / "plan.json", [{"experiment": ex, "id": key, "historical": row} for ex, key, row in plan])
    total = len(plan)
    for exp in map(int, args.experiments.split(",")):
        for ex, identifier, old in plan:
            if ex != exp: continue
            if (REV / "pause_requested").exists():
                print("Paused between cases; all completed results retained.", flush=True)
                return
            target = REV / "cases" / f"{identifier}.json"
            if target.exists():
                saved = json.loads(target.read_text(encoding="utf-8"))
                reference_matches = old["Method"] != CODINE or int(saved["meta.target_reference_size"]) == int(old["meta.target_reference_size"])

                cache_matches = not (exp == 3 and int(old["N_samples"]) == 7000
                    and old["Method"].startswith("Keziou")) or saved.get("meta.cuda_cache_cleared_before_run", False)
                if reference_matches and cache_matches: continue
                diagnostic = REV / "superseded_diagnostics" / target.name
                diagnostic.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, diagnostic)
                target.unlink()
            done = len(list((REV / "cases").glob("*.json"))) if (REV / "cases").exists() else 0
            info = {"pid": os.getpid(), "completed": done, "total": total, "experiment": exp, "method": old["Method"],
                    "seed": int(old["seed"]), "N": old.get("N_samples", 4000), "D": old.get("D", 2),
                    "profile": old.get("source_profile", ""), "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            dump(REV / "progress.json", info)
            print("START", json.dumps(info), flush=True)
            row = run_case(exp, old)
            dump(target, row)
            save_experiment(exp, plan)
            print(f"DONE {done+1}/{total}: MSE={row['MSE']:.9g}, SNR={row['SNR(dB)']:.5f}", flush=True)
    done = len(list((REV / "cases").glob("*.json")))
    dump(REV / "progress.json", {"completed": done, "total": total, "status": "complete" if done == total else "partial"})
    print(f"Saved {done}/{total} corrected runs in {REV}", flush=True)


if __name__ == "__main__": main()
