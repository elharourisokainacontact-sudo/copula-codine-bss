from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import argparse, contextlib, functools, json, os, subprocess, sys, time, traceback
from dataclasses import asdict
from pathlib import Path
import a7_expr3 as C
import numpy as np
import torch

def stem(d, seed):
    return f"codine_d{d}_seed{seed}"

def persist_event(path, row):
    with path.open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(C.json_safe(row),allow_nan=False)+"\n")
        stream.flush()

def worker(d, seed):
    manifest=C.read_json(C.OUT/"protocol_a7.json")
    name=stem(d,seed)
    arrays, pairing=C.load_case(d,seed)
    expected=next(r for r in manifest["pairing_checks"] if r["D"]==d and r["seed"]==seed)
    C.demand(pairing==expected,"input changed before run "+name)
    C.verify_protected(manifest)
    cfg=C.config(d,seed)
    row={"Method":"codine","series":C.SERIES,"series_id":"codine_exp3","D":d,"N_samples":1000,"seed":seed,
         "theta_pair":manifest["theta"][str(d)],"theta_ratio":manifest["theta_ratio"],
         "target_pairwise_tau":2*manifest["theta"][str(d)]/9,
         "meta.metric_version":C.METRICS.METRIC_VERSION,"status":"running",
         "input_sha256":pairing["input_sha256"],"pairing":pairing,"protocol":asdict(cfg),
         "target_reference_size":manifest["target_reference_size"],"target_seed":100000+seed,
         "mmd_seed":7919+seed,"source_labels_used_for_updates":False,
         "source_labels_used_for_checkpoint_selection":False}
    counts={"critic":0,"separator":0}
    step_trace=[]
    mmd_trace=[]
    started=None
    original_mmd=C.CODINE.copula_mmd2_score
    original_step=torch.optim.Adam.step
    try:
        torch.set_num_threads(manifest["torch_num_threads"])
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; CPU substitution is not permitted")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.init()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        row["environment"]={"torch":torch.__version__,"numpy":np.__version__,
            "device":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,
            "threads":torch.get_num_threads(),"tf32":torch.backends.cuda.matmul.allow_tf32}
        print(json.dumps({"case":name,"protocol":row["protocol"],"target_pool":row["target_reference_size"],
                          "input_sha256":row["input_sha256"],"environment":row["environment"]}),flush=True)
        started=time.perf_counter()
        xwhite,whitener=C.CODINE.pca_whiten(arrays["X"])
        a_white=whitener@arrays["A"]
        target,acceptance=C.BENCH.sample_fgm_copula_np(
            size=manifest["target_reference_size"], n_src=d,
            theta_pair=row["theta_pair"], rng=np.random.default_rng(100000+seed))
        row["target_sampler_acceptance"]=acceptance
        row["target_float64_fingerprint"]=C.array_fingerprint(target)
        row["target_float32_fingerprint"]=C.array_fingerprint(target.astype(np.float32))
        row["raw_X_before_whitening_fingerprint"]=C.array_fingerprint(arrays["X"])
        row["training_input_float64_fingerprint"]=C.array_fingerprint(xwhite)

        @functools.wraps(original_step)
        def audited_step(optimizer,*args,**kwargs):
            parameters=[p for group in optimizer.param_groups for p in group["params"]]
            kind="separator" if len(parameters)==1 else "critic"
            count=counts[kind]+1
            if count in ((1,600,601,800) if kind=="separator" else (1,1800,1801,2400)):
                step_trace.append({"kind":kind,"update":count,"lr":optimizer.param_groups[0]["lr"],
                                   "betas":optimizer.param_groups[0]["betas"]})
            result=original_step(optimizer,*args,**kwargs)
            counts[kind]=count
            return result
        def audited_mmd(y,ref,seed,max_samples=512):
            score=original_mmd(y,ref,seed=seed,max_samples=max_samples)
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite checkpoint MMD")
            event={"epoch":(len(mmd_trace)+1)*cfg.eval_every,"mmd2":score,
                "output_fingerprint":C.array_fingerprint(y),
                "target_dtype":str(ref.dtype),"target_rows":len(ref),"max_samples":max_samples,
                "elapsed_s":time.perf_counter()-started,
                "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                "updates":dict(counts)}
            mmd_trace.append(event)
            persist_event(C.OUT/f"{name}_events.jsonl",event)
            return score
        torch.optim.Adam.step=audited_step
        C.CODINE.copula_mmd2_score=audited_mmd
        y,b,history=C.CODINE.train_codine_bss(xwhite,arrays["S"],a_white,cfg,reference_uv_np=target)
        torch.cuda.synchronize()
        assert counts=={"critic":2400,"separator":800}, counts
        assert len(history["kl"])==800 and len(mmd_trace)==8
        eligible=[r for r in mmd_trace if r["epoch"]>=100]
        limit=1.25*min(r["mmd2"] for r in eligible)
        selected=max(r["epoch"] for r in eligible if r["mmd2"]<=limit)
        assert history["selected_epoch"]==selected
        assert np.isfinite(y).all() and np.isfinite(b).all()
        w=b@whitener
        metrics=C.METRICS.evaluate_sources(y,arrays["S"])
        amari=C.BENCH.amari_error(w,arrays["A"])
        torch.cuda.synchronize()
        row.update({"status":"completed","SNR(dB)":metrics["mean_snr_db"],
            "|r|":metrics["mean_abs_corr"],"MSE":metrics["mean_mse"],"Amari":amari,
            "perm":list(metrics["perm"]),"signs":[int(np.sign(v["beta"])) for v in metrics["per_source"]],
            "time_total(s)":time.perf_counter()-started,"selected_epoch":selected,
            "selected_mmd2":history["selected_mmd2"],"plateau_limit":limit,
            "mmd_selection_rechecked":True,"separator_updates":counts["separator"],
            "critic_updates":counts["critic"],"metrics":metrics,"history":history,
            "checkpoint_trace":mmd_trace,"optimization_steps":step_trace})
        row.update(C.METRICS.metric_fields(metrics))

        attempt=1
        artifact=C.OUT/f"{name}_arrays.npz"
        while artifact.exists():
            attempt+=1
            artifact=C.OUT/f"{name}_attempt{attempt}_arrays.npz"
        np.savez_compressed(artifact,X=arrays["X"],S=arrays["S"],A=arrays["A"],
            X_white=xwhite,whitener=whitener,B_white=b,W=w,Y=y,target_uv=target)
        with np.load(artifact,allow_pickle=False) as z:
            for key in ("X","S","A"):
                C.demand(C.bit_equal(z[key],arrays[key]),"saved raw arrays "+key)
        row["artifact"]=str(artifact.relative_to(C.ROOT))
        row["artifact_sha256"]=C.sha(artifact)
    except C.Mismatch as exc:
        row.update(status="mismatch",error_type=type(exc).__name__,error_message=str(exc))
        traceback.print_exc()
    except Exception as exc:
        oom=isinstance(exc,torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
        row.update(status="oom" if oom else "error",error_type=type(exc).__name__,error_message=str(exc))
        traceback.print_exc()
    finally:
        C.CODINE.copula_mmd2_score=original_mmd
        torch.optim.Adam.step=original_step
        if started is not None and "time_total(s)" not in row:
            row["time_total(s)"]=time.perf_counter()-started
        try:
            if torch.cuda.is_initialized():
                row["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
                row["cuda_peak_allocated_MiB"]=row["cuda_peak_allocated_bytes"]/2**20
                row["cuda_peak_reserved_MiB"]=torch.cuda.max_memory_reserved()/2**20
        except Exception as exc:
            row["memory_measurement_error"]=str(exc)
        try:
            current,after=C.load_case(d,seed)
            C.demand(after==pairing,"input files changed during run "+name)
            for key in ("X","S","A"):
                C.demand(C.bit_equal(arrays[key],current[key]),"in-memory input changed "+key)
            row["input_arrays_unchanged_after_run"]=True
            row["saved_X_S_A_bitwise_verified"]=row["status"]=="completed"
        except C.Mismatch as exc:
            row.update(status="mismatch",error_type=type(exc).__name__,error_message=str(exc))
        row.setdefault("separator_updates",counts["separator"])
        row.setdefault("critic_updates",counts["critic"])
        row.setdefault("checkpoint_trace",mmd_trace)
        row.setdefault("optimization_steps",step_trace)
        C.dump(C.OUT/f"{name}.json",row,exclusive=True)
    print(f"{name}: {row['status']}; SNR={row.get('SNR(dB)')}; selected={row.get('selected_epoch')}; time={row.get('time_total(s)')}",flush=True)
    return 2 if row["status"]=="mismatch" else 0

def check_completed_artifacts():
    checked=0
    for d in C.DIMS:
        for seed in C.SEEDS:
            path=C.OUT/f"{stem(d,seed)}.json"
            if not path.exists():
                continue
            row=C.read_json(path)
            if row["status"]!="completed":
                continue
            arrays,_=C.load_case(d,seed)
            artifact=C.ROOT/row["artifact"]
            C.demand(C.sha(artifact)==row["artifact_sha256"],"A7 retained artifact changed")
            with np.load(artifact,allow_pickle=False) as z:
                for key in ("X","S","A"):
                    C.demand(C.bit_equal(z[key],arrays[key]),"retained bitwise pairing "+key)
                measured=C.METRICS.evaluate_sources(z["Y"],z["S"])
                vals={"SNR(dB)":measured["mean_snr_db"],"|r|":measured["mean_abs_corr"],
                      "MSE":measured["mean_mse"],"Amari":C.BENCH.amari_error(z["W"],z["A"])}
                for k,v in vals.items():
                    C.demand(v==row[k],"A7 metric reevaluation "+k)
            checked+=1
    return checked

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--dimension",type=int)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--summary",action="store_true")
    args=parser.parse_args()
    if args.worker:
        return worker(args.dimension,args.seed)
    manifest=C.preflight()
    print("Preflight PASS: 12 bitwise paired input cases; frozen protocol and sampler found.",flush=True)
    C.summaries(manifest)
    if args.preflight:
        return 0
    import psutil
    lock=C.OUT/"campaign_lock.json"
    if lock.exists():
        prior=C.read_json(lock)
        if prior.get("active") and psutil.pid_exists(prior["pid"]):
            try:
                proc=psutil.Process(prior["pid"])
                if abs(proc.create_time()-prior["create_time"])<1:
                    print(f"A7 already running in process {prior['pid']}; no concurrent GPU run started.",flush=True)
                    return 0
            except psutil.NoSuchProcess:
                pass
    for other in psutil.process_iter(["pid","cmdline"]):
        if other.info["pid"] == os.getpid():
            continue
        command=other.info["cmdline"] or []
        if "--worker" in command and any(Path(part).name in ("run_a7.py","run_a7_expr3.py") for part in command):
            print("An A7 worker is still active; resume this command after it finishes.",flush=True)
            return 0
    if args.summary:
        C.verify_protected(manifest)
        C.summaries(manifest)
        return 0
    proc=psutil.Process()
    C.dump(lock,{"active":True,"pid":os.getpid(),"create_time":proc.create_time()})
    try:
        for d in C.DIMS:
            for seed in C.SEEDS:
                name=stem(d,seed)
                result_path=C.OUT/f"{name}.json"
                if result_path.exists():
                    try:
                        saved=C.read_json(result_path)
                    except json.JSONDecodeError:
                        backup=C.OUT/f"{name}_interrupted_{time.time_ns()}.json"
                        result_path.rename(backup)
                    else:
                        if saved["status"]=="mismatch":
                            raise C.Mismatch(saved["error_message"])
                        print("Preserving existing result:",name,saved["status"],flush=True)
                        continue
                print("Running",C.SERIES,name,flush=True)
                timeout=manifest["worker_timeout_seconds"]
                started=time.perf_counter()
                with (C.OUT/f"{name}.log").open("a",encoding="utf-8") as log:
                    log.write(f"\nA7 attempt started {time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}\n")
                    log.flush()
                    try:
                        run=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),
                            "--worker","--dimension",str(d),"--seed",str(seed)],
                            cwd=str(C.HERE),stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
                        if run.returncode == 2 and not result_path.exists():
                            C.dump(result_path, {"Method":"codine","D":d,"seed":seed,"N_samples":1000,
                                "status":"mismatch","error_message":f"MISMATCH worker {name}; see its log and MISMATCH JSON"}, exclusive=True)
                        elif not result_path.exists():
                            raise RuntimeError(f"Worker exited {run.returncode} without a result")
                    except (subprocess.TimeoutExpired,RuntimeError) as exc:
                        failure={"Method":"codine","D":d,"seed":seed,"N_samples":1000,
                            "status":"timeout" if isinstance(exc,subprocess.TimeoutExpired) else "error",
                            "error_type":type(exc).__name__,"error_message":str(exc),
                            "time_process_until_failure(s)":time.perf_counter()-started,
                            "time_total(s)":None,"meta.metric_version":C.METRICS.METRIC_VERSION}
                        events=C.OUT/f"{name}_events.jsonl"
                        if events.exists():
                            parsed=[]
                            for line in events.read_text(encoding="utf-8").splitlines():
                                try: parsed.append(json.loads(line))
                                except json.JSONDecodeError: pass
                            if parsed:
                                last=parsed[-1]
                                failure["cuda_peak_allocated_MiB"]=last["cuda_peak_allocated_bytes"]/2**20
                                failure["memory_measurement_scope"]="last checkpoint lower bound, incomplete run"
                        if not result_path.exists():
                            C.dump(result_path,failure,exclusive=True)
                result=C.read_json(result_path)
                print(f"  {result['status']}: SNR={result.get('SNR(dB)')} time={result.get('time_total(s)')}",flush=True)
                if result["status"]=="mismatch":
                    raise C.Mismatch(result["error_message"])
                C.summaries(manifest)
        checked=check_completed_artifacts()
        C.verify_protected(manifest)
        C.dump(C.OUT/"final_verification.json",{"status":"PASS","bitwise_input_cases":12,
            "completed_A7_artifacts_rechecked":checked,"A7_metrics_exactly_recomputed":checked,
            "pilot_rows_copied_verbatim":24,"protected_files_unchanged":True,
            "completed":sum(C.read_json(C.OUT/f"{stem(d,s)}.json")["status"]=="completed" for d in C.DIMS for s in C.SEEDS),
            "total_A7_statuses":12,"preserved_exp6_runs":12,"series":C.SERIES})
        C.summaries(manifest)
    finally:
        C.dump(lock,{"active":False,"pid":os.getpid(),"create_time":proc.create_time()})
    return 0

if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        raise SystemExit(main())
    except C.Mismatch as exc:
        C.dump(C.OUT/f"MISMATCH_{time.time_ns()}.json",{"status":"MISMATCH","message":str(exc)})
        print(str(exc),flush=True)
        raise SystemExit(2)
    except LookupError as exc:
        print(exc,flush=True)
        raise SystemExit(3)
