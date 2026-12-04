
from __future__ import annotations
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT


import os, sys

from pathlib import Path

HERE = Path(__file__).resolve().parent

ROOT = REPO_ROOT

OUT = HERE / "outputs"

PILOT = REPO_ROOT / 'experiments/exp6/outputs/ccca_nd_pilot_20260924'

PROTOCOL_REFERENCE = HERE / "protocol_reference.json"

sys.dont_write_bytecode = True

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

os.environ["PYTHONIOENCODING"] = "utf-8"

for key, subdir in (("MPLCONFIGDIR", "cache/matplotlib"), ("NUMBA_CACHE_DIR", "cache/numba"),

                    ("TEMP", "tmp"), ("TMP", "tmp")):

    directory = HERE / subdir

    directory.mkdir(parents=True, exist_ok=True)

    os.environ[key] = str(directory)

os.environ["OMP_NUM_THREADS"] = "6"

os.environ["MKL_NUM_THREADS"] = "6"

os.environ["OPENBLAS_NUM_THREADS"] = "6"

sys.path.insert(0, str(ROOT))

OUT.mkdir(exist_ok=True)


def _inside(path):

    if isinstance(path, int) or path is None:

        return True

    if os.fsdecode(path).lower() in (os.devnull.lower(), "nul"):

        return True

    try:

        return Path(os.fsdecode(path)).resolve().is_relative_to(HERE)

    except (TypeError, ValueError):

        return True


def _audit(event, args):

    if event == "open":

        path, mode, flags = args

        writing = (isinstance(mode, str) and any(c in mode for c in "wax+"))

        writing = writing or (isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))

        if writing and not _inside(path):

            raise PermissionError("A7 forbids writes outside A7: " + str(path))

    elif event in ("os.mkdir", "os.remove", "os.rmdir"):

        if not _inside(args[0]):

            raise PermissionError("A7 forbids mutation outside A7: " + str(args[0]))

    elif event in ("os.rename", "os.link", "os.symlink"):

        if not _inside(args[0]) or not _inside(args[1]):

            raise PermissionError("A7 forbids moves/links outside A7")

sys.addaudithook(_audit)


import ast, csv, hashlib, inspect, json, math, statistics, time

from dataclasses import asdict

import numpy as np

import torch

import copula_codine_bss_demo as CODINE

import bss_metrics as METRICS

from experience_4 import benchmark_utils as BENCH

from experience_4.run_exp4_dimensionality import theta_from_ratio

from experience_4.run_exp4_gumbel_tau_dimensionality import gumbel_dimension_config


DIMS = (2, 3, 5, 10)

SEEDS = (5001, 5002, 5003)

METRIC_KEYS = ("SNR(dB)", "|r|", "MSE", "Amari", "time_total(s)", "cuda_peak_allocated_MiB")

NAMES = {"codine": "Copula-CODINE", "ccca": "CCCA-FGM-ND", "keziou": "Keziou"}

class Mismatch(RuntimeError):

    pass


def demand(condition, message):

    if not condition:

        raise Mismatch("MISMATCH: " + message)


def sha(path):

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_safe(value):

    if isinstance(value, dict):

        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, (tuple, list)):

        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):

        return json_safe(value.tolist())

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float) and not math.isfinite(value):

        return None

    return value


def dump(path, value, exclusive=False):

    path = Path(path)

    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as stream:

        json.dump(json_safe(value), stream, ensure_ascii=False, allow_nan=False, indent=2)

        stream.write("\n")

        stream.flush()

        os.fsync(stream.fileno())


def read_json(path):

    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def array_fingerprint(a):

    return {"dtype": a.dtype.str, "shape": list(a.shape),

            "sha256": hashlib.sha256(a.tobytes(order="C")).hexdigest()}


def bit_equal(a, b):

    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes(order="C") == b.tobytes(order="C")


def pilot_rows():

    with (PILOT / "runs.csv").open(encoding="utf-8-sig", newline="") as stream:

        return list(csv.DictReader(stream))


def load_case(d, seed):

    source = PILOT / f"ccca_d{d}_seed{seed}_input.npz"

    other = PILOT / f"keziou_d{d}_seed{seed}_input.npz"

    with np.load(source, allow_pickle=False) as z, np.load(other, allow_pickle=False) as k:

        arrays = {name: z[name] for name in ("X", "S", "A")}

        for name, a in arrays.items():

            demand(bit_equal(a, k[name]), f"{source.name} vs {other.name}: {name}")

            demand(np.isfinite(a).all(), f"nonfinite input {source.name}/{name}")

            a.flags.writeable = False

    demand(arrays["X"].shape == (1000, d), f"X shape D={d}, seed={seed}")

    demand(arrays["S"].shape == (1000, d) and arrays["A"].shape == (d, d), "S/A shape")

    combined = hashlib.sha256(b"".join(arrays[name].tobytes() for name in ("X", "S", "A"))).hexdigest()

    for method in ("ccca", "keziou"):

        archived = read_json(PILOT / f"{method}_d{d}_seed{seed}.json")

        demand(archived["input_sha256"] == combined, f"pilot JSON input hash {method}, D={d}, seed={seed}")

    return arrays, {"D": d, "seed": seed, "input_sha256": combined,

                    "input_file": str(source.relative_to(ROOT)), "input_file_sha256": sha(source),

                    "keziou_input_file_sha256": sha(other),

                    "arrays": {k: array_fingerprint(v) for k, v in arrays.items()},

                    "X_S_A_bitwise_paired": True}


def config(d, seed):

    cfg = gumbel_dimension_config(seed, 1000, 1000, d)

    expected = dict(n_samples=1000, batch_size=1000, num_epochs=1000, lr_t=1e-3,

        lr_b=1e-3, milestones=(700,), lr_gamma=0.1, hidden_dim=128, eval_every=100,

        seed=seed, use_whitening=True, orthogonalize_b=False,

        use_rotation_parameterization=False, t_steps_per_epoch=3,

        b_grad_ema_decay=0.9, b_eval_ema_decay=0.96, initial_demixing="identity",

        checkpoint_selection="target_mmd_plateau", checkpoint_min_epoch=200,

        checkpoint_mmd_max_samples=1000, checkpoint_mmd_rel_tolerance=0.25)

    for key, value in expected.items():

        demand(getattr(cfg, key) == value, "configuration " + key)

    return cfg


def source_location(fn):

    lines, start = inspect.getsourcelines(fn)

    return {"file": str(Path(inspect.getsourcefile(fn)).relative_to(ROOT)),

            "first_line": start, "last_line": start + len(lines) - 1,

            "sha256": hashlib.sha256("".join(lines).encode()).hexdigest()}


def protocol():

    pilot = read_json(PILOT / "protocol.json")

    demand(pilot["dimensions"] == list(DIMS) and pilot["seeds"] == list(SEEDS), "pilot grid")

    demand(pilot["N"] == 1000 and pilot["theta_ratio"] == .9, "pilot N/theta")

    demand(pilot["theta"] == "0.9 / binomial(D,2)", "pilot theta expression")

    demand(pilot["evaluation"] == METRICS.METRIC_VERSION == "centered-reference-ls-v1", "evaluator version")

    demand(sha(ROOT / "src/bss_metrics.py") == pilot["source_sha256"]["src/bss_metrics.py"], "evaluator differs from pilot")

    if not callable(getattr(BENCH, "sample_fgm_copula_np", None)):

        raise LookupError()

    sources = {}

    for module in list(sys.modules.values()):

        path = getattr(module, "__file__", None)

        if path:

            path = Path(path).resolve()

            if path.is_file() and path.is_relative_to(ROOT) and not path.is_relative_to(HERE) and path.suffix == ".py":

                sources[path.relative_to(ROOT).as_posix()] = sha(path)

    reference = read_json(PROTOCOL_REFERENCE)

    sources[PROTOCOL_REFERENCE.relative_to(ROOT).as_posix()] = sha(PROTOCOL_REFERENCE)

    protected = {p.relative_to(ROOT).as_posix(): sha(p) for p in PILOT.iterdir() if p.is_file()}

    own = {(HERE / name).relative_to(ROOT).as_posix(): sha(HERE / name)

           for name in ("a7_common.py", "run_a7.py")}

    anchors = reference["article_anchors"]

    return {"version": "A7-v1", "N": 1000, "dimensions": list(DIMS), "seeds": list(SEEDS),

        "theta": {str(d): theta_from_ratio(d, pilot["theta_ratio"])[0] for d in DIMS},

        "theta_protocol_literal": pilot["theta"], "theta_ratio": pilot["theta_ratio"],

        "theta_float_note": "Use pilot theta_from_ratio: ratio * (1 / binom(D,2)); D=5 is 0.09000000000000001, one ULP above literal division 0.09.",

        "target_reference_size": 20000,

        "target_pool_reason": "Keep the explicit Exp.6 Table B.1 pool count 20000. No extrapolation to R=N=1000 or general max(4096,N)=4096. The old dimensional runner sets R=N at its N=20000; this ambiguity for a changed N is disclosed.",

        "target_seed_rule": "100000 + seed", "mmd_seed_rule": "7919 + seed",

        "target_sampler": source_location(BENCH.sample_fgm_copula_np),

        "train_function": source_location(CODINE.train_codine_bss),

        "whitening_function": source_location(CODINE.pca_whiten),

        "mmd_function": source_location(CODINE.copula_mmd2_score),

        "config_function": source_location(gumbel_dimension_config),

        "evaluator": source_location(METRICS.evaluate_sources),

        "amari_function": source_location(BENCH.amari_error),

        "config_example": asdict(config(2, 5001)), "worker_timeout_seconds": pilot["worker_timeout_seconds"],

        "torch_num_threads": 6, "device_required": "cuda", "training_dtype": "float32",

        "preprocessing_dtype": "float64", "target_sampler_dtype": "float64",

        "target_training_and_mmd_pool_dtype": "float32 (unchanged trainer conversion)",

        "timing": "Synchronized wall time from whitening through target sampling, training, checkpoint monitoring, retained-output evaluation and CPU transfer; includes checkpoint telemetry/logging; excludes imports/CUDA context setup, integrity checks and final result file writing. No training warmup.",

        "pilot_timing_difference": "Pilot runs.csv times are unchanged solver-only times after a 48-sample warmup; A7 total times have broader boundaries.",

        "monitoring": "Original train_codine_bss uses S and whitened A for checkpoint diagnostics only; updates and plateau selection depend only on X and the target pool. CPU intervention test included.",

        "article_anchors": anchors,

        "source_sha256": sources, "protected_sha256": protected, "a7_code_sha256": own,

        "pilot_protocol_sha256": sha(PILOT / "protocol.json"), "pilot_runs_sha256": sha(PILOT / "runs.csv")}


def preflight():

    manifest = protocol()

    rows = pilot_rows()

    demand(len(rows) == 24, "pilot must have 24 rows")

    checks = []

    for d in DIMS:

        for seed in SEEDS:

            arrays, info = load_case(d, seed)

            for method in ("ccca", "keziou"):

                found = [r for r in rows if r["Method"] == method and int(r["D"]) == d and int(r["seed"]) == seed]

                demand(len(found) == 1, f"pilot CSV unique case {method}/{d}/{seed}")

                r = found[0]

                demand(r["status"] == "completed", "pilot status")

                demand(r["input_sha256"] == info["input_sha256"], "pilot CSV input hash")

                demand(float(r["theta_pair"]) == manifest["theta"][str(d)], "pilot theta numeric representation")

                demand(r["meta.metric_version"] == METRICS.METRIC_VERSION, "pilot CSV evaluator")

            checks.append(info)

    manifest["pairing_checks"] = checks

    path = OUT / "protocol_a7.json"

    if path.exists():

        demand(read_json(path) == json_safe(manifest), "frozen protocol/source/input changed on resume")

    else:

        dump(path, manifest, exclusive=True)

    dump(OUT / "pairing_verification.json", {"status": "PASS", "cases": checks,

         "checks": "dtype, shape and C-order bytes for X,S,A; pilot JSON and CSV composite hashes"})

    return manifest


def verify_protected(manifest):

    for relative, expected in {**manifest["source_sha256"], **manifest["protected_sha256"]}.items():

        demand(sha(ROOT / relative) == expected, "protected file changed: " + relative)

    return True


def write_csv(path, rows):

    preferred = ["Method", "D", "N_samples", "seed", "status", *METRIC_KEYS]

    fields = [k for k in preferred if any(k in r for r in rows)]

    fields += sorted(set().union(*(r.keys() for r in rows)) - set(fields))

    with Path(path).open("w", encoding="utf-8", newline="") as stream:

        writer = csv.DictWriter(stream, fields)

        writer.writeheader()

        for r in rows:

            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list,dict,tuple)) else v for k,v in r.items()})


def flat(row):

    return {k:v for k,v in row.items() if k not in ("history", "metrics", "protocol", "pairing", "optimization_steps", "environment")}


def summaries(manifest):

    runs = []

    for d in DIMS:

        for seed in SEEDS:

            path = OUT / f"codine_d{d}_seed{seed}.json"

            runs.append(flat(read_json(path)) if path.exists() else

                        {"Method":"codine","D":d,"seed":seed,"N_samples":1000,"status":"pending"})

    write_csv(OUT / "runs_a7.csv", runs)

    paired = []

    for row in pilot_rows():

        copy = dict(row)

        copy["origin"] = str((PILOT / "runs.csv").relative_to(ROOT))

        copy["origin_sha256"] = manifest["pilot_runs_sha256"]

        copy["method_display"] = NAMES[row["Method"]]

        paired.append(copy)

    for row in runs:

        copy = dict(row)

        copy.update(origin=f"experiments/precision/outputs/codine_d{row['D']}_seed{row['seed']}.json",

                    method_display=NAMES["codine"])

        paired.append(copy)

    paired.sort(key=lambda r:(int(r["D"]), int(r["seed"]), r["Method"]))

    write_csv(OUT / "paired_nd.csv", paired)

    with (OUT/"paired_nd.csv").open(encoding="utf-8",newline="") as stream:

        exported = list(csv.DictReader(stream))

    for old in pilot_rows():

        new = next(r for r in exported if r["Method"]==old["Method"] and r["D"]==old["D"] and r["seed"]==old["seed"])

        demand(all(new[k]==v for k,v in old.items()), "baseline CSV values changed in paired export")


    aggregated = []

    def values(group,key):

        return [float(r[key]) for r in group if r.get(key) not in (None,"")]


    for d in DIMS:

        for method in ("codine","ccca","keziou"):

            good = [r for r in paired if int(r["D"])==d and r["Method"]==method and r["status"]=="completed"]


            a={"D":d,"Method":method,"completed":len(good)}

            for k in METRIC_KEYS:

                v=values(good,k)

                a[k+"_mean"]=float(np.mean(v)) if v else None

                a[k+"_std"]=float(np.std(v,ddof=1)) if len(v)>1 else None

            aggregated.append(a)

    write_csv(OUT/"summary_a7.csv",aggregated)


    differences=[]

    for d in DIMS:

        for k in METRIC_KEYS:

            delta=[]

            for seed in SEEDS:

                a=next(r for r in paired if int(r["D"])==d and int(r["seed"])==seed and r["Method"]=="codine")

                b=next(r for r in paired if int(r["D"])==d and int(r["seed"])==seed and r["Method"]=="ccca")

                if a["status"]==b["status"]=="completed" and a.get(k) is not None:

                    delta.append(float(a[k])-float(b[k]))

            positives=sum(v>0 for v in delta)


            differences.append({"D":d,"metric":k,"n_pairs":len(delta),"positive":positives,

                                "mean":float(np.mean(delta)) if delta else None,

                                "std":float(np.std(delta,ddof=1)) if len(delta)>1 else None})

    write_csv(OUT/"paired_differences.csv",differences)



