from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import a8_env as E
import argparse, csv, hashlib, io, json, math, os, shutil, statistics
import subprocess, sys, threading, time, traceback, uuid
from contextlib import contextmanager
from pathlib import Path

OUT = E.OUT
SCRIPT = Path(__file__).resolve()
PUBLISHED = E.ROOT / 'artifacts/metrics/revision_20260917/experience_4/outputs/exp4_gumbel_tau030_runs.csv'
SCHEMA = REPO_ROOT / 'data/exp6_d2_ccca_runs.csv'
TIMEOUT = 9000.0
D, N, TAU, THETA = 3, 20000, 0.30, 10.0/7.0
VERSION = "centered-reference-ls-v1"
TERMINAL = {"completed", "out_of_memory", "error", "timeout", "mismatch"}
KEYS = ("empirical_tau_mean", "mixing_condition_number")
SOURCE_PATHS = (
    'experiments/ccca_d2/run_a6.py', 'experiments/comparisons/a1_common.py', 'comparators/methods_a1/ccca_variants.py',
    "src/bss_metrics.py", 'experiments/exp2/benchmark_utils.py',
    'experiments/exp6/run_exp4_gumbel_tau_dimensionality.py',
    'experiments/exp6/benchmark_utils.py', "src/copula_target_samplers.py",
    "src/codine_experiment_utils.py",
)
class Mismatch(RuntimeError):
    pass

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def result_path(seed):
    return OUT / f"d3_ccca_seed{seed}.json"

def atomic_text(path, content):
    path = Path(path)
    temp = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with temp.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def atomic_json(path, row):
    atomic_text(path, json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

def archive(path):
    if not path.exists():
        return None
    folder = OUT / "campaign_d3_history"
    folder.mkdir(exist_ok=True)
    destination = folder / (path.stem + "_" + time.strftime("%Y%m%dT%H%M%S", time.gmtime())
                            + "_" + uuid.uuid4().hex[:8] + path.suffix)
    shutil.copyfile(path, destination)
    return str(destination.relative_to(E.HERE))


def verify_validated():
    manifest = E.read(E.OUT / "manifest.json")
    for rel, digest in manifest["a8_code_sha256"].items():
        if E.sha(E.HERE / rel) != digest:
            raise Mismatch("MISMATCH validated implementation: " + rel)
    if E.sha(E.HERE / "validation_plan.json") != manifest["plan_sha256"]:
        raise Mismatch("MISMATCH validation plan")
    for stage in ("T1", "T2", "T3", "T4", "B2", "MEMORY"):
        if E.read(E.OUT / (stage + ".json"))["status"] != "PASS":
            raise Mismatch("MISMATCH required validation status: " + stage)
    return manifest["a8_code_sha256"]

def source_hashes():
    paths = [E.ROOT / p for p in SOURCE_PATHS] + [PUBLISHED, SCHEMA, SCRIPT]
    return {str(p.relative_to(E.ROOT)): E.sha(p) for p in paths}

def published_row(seed):
    with PUBLISHED.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if int(r["D"]) == D and int(r["seed"]) == seed
                and r["Method"] == "Copula-CODINE BSS"]
    if len(rows) != 1:
        raise Mismatch(f"MISMATCH published row count {len(rows)}")
    r = rows[0]
    expected = {"N_samples": N, "target_kendall_tau": TAU, "source_copula_param": THETA}
    for k, v in expected.items():
        if not math.isfinite(float(r[k])) or abs(float(r[k])-v) > 1e-12:
            raise Mismatch("MISMATCH published setting " + k)
    if r["status"] != "ok" or r["source_copula_family"] != "gumbel" or r["meta.metric_version"] != VERSION:
        raise Mismatch("MISMATCH published status/family/evaluator")
    return r

def pairing(meta, pub):
    gaps = {k: abs(float(meta[k])-float(pub[k])) for k in KEYS}
    if any(not math.isfinite(v) or v > 1e-9 for v in gaps.values()):
        raise Mismatch("MISMATCH Exp.6 pairing: " + repr(gaps))
    return gaps

def read_results():
    return [E.read(p) for p in sorted(OUT.glob("d3_ccca_seed[0-4].json"))]

def aggregates():
    rows = read_results()
    with SCHEMA.open(encoding="utf-8-sig", newline="") as f:
        fields = next(csv.reader(f))
    extras = [f"source_3.{k}" for k in ("variance", "mse", "abs_corr", "snr_db", "beta")]
    extras += ["status", "pairing", "mixing_condition_number", "peak_cuda_allocated_bytes",
               "peak_cuda_reserved_bytes", "peak_cuda_gb", "block_size", "fallback_used",
               "time_wall", "codine_published_snr", "codine_published_time",
               "perm", "signs", "pairing_gap.empirical_tau_mean",
               "pairing_gap.mixing_condition_number"]
    fields += [f for f in extras if f not in fields]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        flat = dict(row)
        for k in ("stop_reason", "attempted_updates", "metric_version"):
            flat["meta."+k] = row.get("meta", {}).get(k, row.get("meta."+k))
        for k, v in row.get("pairing_gaps", {}).items():
            flat["pairing_gap."+k] = v
        for k in ("perm", "signs"):
            if isinstance(flat.get(k), (list, tuple)):
                flat[k] = json.dumps(flat[k])
        writer.writerow(flat)
    atomic_text(OUT / "exp6_d3_ccca_runs.csv", output.getvalue())
    return rows

def base_row(seed):
    return {"seed": seed, "D": D, "N": N, "method": "ccca_known", "status": "running",
            "started_utc": now(), "theta": THETA, "target_kendall_tau": TAU,
            "source_file": f"d3_ccca_seed{seed}.json", "block_size": 2048,
            "fallback_used": False, "attempts": [], "pairing": "pending",
            "SNR(dB)": None, "|r|": None, "MSE": None, "Amari": None,
            "time_total": None, "time_wall": None, "peak_cuda_allocated_bytes": None,
            "peak_cuda_reserved_bytes": None, "peak_cuda_gb": None,
            "meta": {"metric_version": VERSION, "stop_reason": "running", "attempted_updates": None},
            "meta.metric_version": VERSION}

@contextmanager
def campaign_lock():
    import msvcrt
    p = OUT / "campaign_d3.lock"
    with p.open("a+b") as f:
        if p.stat().st_size == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try: yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

def worker(seed, block):
    row = E.read(result_path(seed))
    attempt = {"block_size": block, "pid": os.getpid(), "started_utc": now(), "status": "running"}
    row["attempts"].append(attempt)
    row["block_size"] = block
    torch = None
    solver_started = None
    stop_heartbeat = threading.Event()
    heartbeat_thread = None
    past_solver_time = sum(a.get("solver_seconds", 0) for a in row["attempts"][:-1])
    attempt_start = time.perf_counter()

    def memory():
        if torch is not None and torch.cuda.is_initialized():
            attempt["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            attempt["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            for key in ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes"):
                row[key] = max(a.get(key, 0) for a in row["attempts"])
            row["peak_cuda_gb"] = row["peak_cuda_allocated_bytes"]/1e9

    def heartbeat():
        while not stop_heartbeat.wait(30):
            try:
                memory()
                row["last_heartbeat_utc"] = now()
                row["time_total"] = past_solver_time + time.perf_counter()-solver_started
                row["memory_measurement"] = "periodic, lower bound until finalized"
                atomic_json(result_path(seed), row)
                print(f"RUNNING seed={seed} block={block} solver_s={row['time_total']:.1f}", flush=True)
            except Exception:
                print("Heartbeat error: " + traceback.format_exc(), flush=True)

    try:
        row["validated_implementation_sha256"] = verify_validated()
        hashes = source_hashes()
        if hashes != row["source_sha256"]:
            raise Mismatch("MISMATCH sources changed between supervisor and worker")
        import numpy as np
        import torch as torch_module
        torch = torch_module
        from dataclasses import asdict
        from ccca_blocked_nd import Settings, solve_known_gumbel
        from experience_4.run_exp4_gumbel_tau_dimensionality import make_scenario
        from bss_metrics import METRIC_VERSION, evaluate_sources, metric_fields, retain_evaluation
        from experience_2.benchmark_utils import amari_error
        if METRIC_VERSION != VERSION:
            raise Mismatch("MISMATCH evaluator version")
        torch.set_num_threads(6)
        torch.backends.cuda.matmul.allow_tf32 = False
        pub = published_row(seed)
        s, x, a_eff, meta = make_scenario(n_src=D, seed=seed, n_samples=N, kendall_tau=TAU)
        row.update(meta)
        row["pairing_reference"] = {k: float(pub[k]) for k in KEYS}
        row["pairing_gaps"] = {k: abs(float(meta[k])-float(pub[k])) for k in KEYS}
        pairing(meta, pub)
        row["pairing"] = "ok"
        row["data_sha256"] = {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                              for k, v in {"X":x, "S":s, "A_eff":a_eff}.items()}
        previous = row.get("first_attempt_data_sha256", row["data_sha256"])
        if previous != row["data_sha256"]:
            raise Mismatch("MISMATCH regenerated fallback data")
        row["first_attempt_data_sha256"] = previous
        row["codine_published_snr"] = float(pub["SNR(dB)"])
        row["codine_published_time"] = float(pub["time_total(s)"])
        row["published_row"] = pub
        settings = Settings(block_size=block)
        row["settings"] = asdict(settings)
        row["meta"].update(asdict(settings))
        row["meta"].update(family="gumbel", target_mode="known_parameter", last_parameter=THETA)
        atomic_json(result_path(seed), row)
        print(f"PAIRING OK seed={seed}: {row['pairing_gaps']}", flush=True)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no CPU substitution")
        torch.cuda.init()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        attempt.update(driver_total_bytes=int(total), driver_free_bytes=int(free),
                       gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                       cuda=torch.version.cuda, peak_reset=True)
        row["phase"] = "solver"
        solver_started = time.perf_counter()
        heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
        heartbeat_thread.start()
        res = solve_known_gumbel(x, THETA, settings)
        torch.cuda.synchronize()
        attempt["solver_seconds"] = time.perf_counter()-solver_started
        stop_heartbeat.set()
        heartbeat_thread.join()
        row["time_total"] = past_solver_time + attempt["solver_seconds"]
        row["time_core"] = res["meta"]["elapsed"]
        row["meta"].update(res["meta"])
        row["history"] = res["history"]
        row["W"] = res["W"].tolist()

        met = evaluate_sources(res["Y"], s)
        row.update({"SNR(dB)":met["mean_snr_db"], "|r|":met["mean_abs_corr"],
                    "MSE":met["mean_mse"], "Amari":float(amari_error(res["W"][np.array(met["perm"]), :], a_eff)),
                    "perm":list(met["perm"]), "signs":[int(np.sign(p["beta"])) for p in met["per_source"]],
                    "per_source":met["per_source"]})
        row.update(metric_fields(met))
        row["evaluation_artifact"] = retain_evaluation("A8 CCCA known Gumbel D3", res["Y"], s,
                                                      res["W"], a_eff, OUT/"d3_retained")
        row["status"] = "completed" if res["meta"]["stop_reason"] in ("update_cap", "separator_tolerance") else "error"
        attempt["status"] = row["status"]
        if row["status"] == "error":
            row["error"] = "Solver stopped: " + res["meta"]["stop_reason"]
        verify_validated()
        if source_hashes() != hashes:
            raise Mismatch("MISMATCH source changed during execution")
    except BaseException as exc:
        stop_heartbeat.set()
        if heartbeat_thread is not None: heartbeat_thread.join()
        oom = torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError)
        status = "mismatch" if isinstance(exc, Mismatch) else ("out_of_memory" if oom else ("interrupted" if isinstance(exc, KeyboardInterrupt) else "error"))
        row.update(status=status, error=str(exc), traceback=traceback.format_exc())
        attempt.update(status=status, error=str(exc), traceback=row["traceback"])
        if solver_started is not None and "solver_seconds" not in attempt:
            attempt["solver_seconds"] = time.perf_counter()-solver_started
        row["time_total"] = past_solver_time + attempt.get("solver_seconds", 0)
        row["meta"]["stop_reason"] = status
        if status == "mismatch": row["pairing"] = "MISMATCH"
        print(row["traceback"], flush=True)
    finally:
        stop_heartbeat.set()
        if heartbeat_thread is not None: heartbeat_thread.join()
        memory()
        attempt["wall_seconds"] = time.perf_counter()-attempt_start
        attempt["finished_utc"] = now()
        row["finished_utc"] = now()
        row["memory_measurement"] = "final PyTorch peak"
        atomic_json(result_path(seed), row)
    print(f"RESULT seed={seed} status={row['status']} SNR={row.get('SNR(dB)')} time={row.get('time_total')} stop={row['meta']['stop_reason']}", flush=True)
    return 2 if row["status"] == "mismatch" else 0

def run_one(seed, force=False):
    with campaign_lock():
        rows = read_results()
        if any(r["status"] == "mismatch" for r in rows):
            print("MISMATCH exists: all computation blocked; investigate before any further run.", flush=True)
            aggregates()
            return 2
        path = result_path(seed)
        if path.exists() and E.read(path)["status"] in TERMINAL and not force:
            print(f"SKIP seed={seed}: terminal JSON exists; use --force only for an explicit rerun.", flush=True)
            aggregates()
            return 0
        prior = archive(path)
        row = base_row(seed)
        row["previous_json_archive"] = prior
        try:
            row["validated_implementation_sha256"] = verify_validated()
            row["source_sha256"] = source_hashes()
        except Exception as exc:
            row.update(status="mismatch", error=str(exc))
            row["meta"]["stop_reason"] = "mismatch"
            atomic_json(path, row)
            aggregates()
            return 2
        atomic_json(path, row)
        aggregates()
        started = time.perf_counter()
        deadline = started + TIMEOUT
        with (OUT/f"d3_ccca_seed{seed}.log").open("a", encoding="utf-8", buffering=1) as log:
            log.write(f"\nSTART {now()} seed={seed}; previous={prior}\n")
            block = 2048
            while True:  
                remaining = deadline-time.perf_counter()
                if remaining <= 0:
                    row = E.read(path)
                    row["status"] = "timeout"
                    row["meta"]["stop_reason"] = "timeout"
                    atomic_json(path, row)
                    break
                command = [sys.executable, "-B", str(SCRIPT), "--seed", str(seed), "--worker-block", str(block)]
                child = subprocess.Popen(command, cwd=str(E.ROOT), stdout=log, stderr=subprocess.STDOUT)
                try:
                    child.wait(timeout=remaining)
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    child.kill()
                    child.wait()
                    row = E.read(path)
                    row["status"] = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
                    row["meta"]["stop_reason"] = row["status"]
                    row["error"] = "Global seed timeout 9000 s" if row["status"]=="timeout" else "Interrupted; rerun same command"
                    row["memory_measurement"] = "last periodic PyTorch peak; lower bound"
                    row["time_total_last_observed"] = row.get("time_total")
                    row["time_total"] = time.perf_counter()-started
                    row["time_total_definition"] = "supervisor wall elapsed on timeout/interruption"
                    atomic_json(path, row)
                    break
                row = E.read(path)
                if row["status"] == "running":
                    row.update(status="error", error=f"Worker exited {child.returncode} without terminal JSON")
                    row["meta"]["stop_reason"] = "worker_exit"
                    atomic_json(path, row)
                if row["status"] == "out_of_memory" and block == 2048:
                    archive(path)
                    row.update(status="running", fallback_used=True)
                    row.pop("error", None)
                    row.pop("traceback", None)
                    row["meta"]["stop_reason"] = "fallback_after_oom"
                    atomic_json(path, row)
                    block = 1024
                    continue
                break
        row = E.read(path)
        row["time_wall"] = time.perf_counter()-started
        row["finished_utc"] = now()
        atomic_json(path, row)
        aggregates()
        print(f"STOP after seed={seed}: status={row['status']}; SNR={row.get('SNR(dB)')}; time={row.get('time_total')}; stop={row['meta']['stop_reason']}; peak={row.get('peak_cuda_allocated_bytes')}", flush=True)
        return 2 if row["status"] == "mismatch" else 0

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--seed", type=int, choices=range(5))
    selection.add_argument("--status", action="store_true")
    parser.add_argument("--force", action="store_true", help="Archive existing selected seed JSON, then rerun only that seed")
    parser.add_argument("--worker-block", type=int, choices=(2048,1024), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.status:
        if args.force or args.worker_block: parser.error("--status cannot run a worker or force a run")
        aggregates()
        return 0
    if args.worker_block:
        return worker(args.seed, args.worker_block)
    return run_one(args.seed, args.force)

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
