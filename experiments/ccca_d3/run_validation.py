from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import a8_env as E
import argparse,sys,time,traceback,subprocess,math
from pathlib import Path
import numpy as np
import torch
from tests import validation as V
STAGES=("T1","T2","T3","T4","B2","MEMORY")

def protected_manifest():
    path=E.OUT/"manifest.json"
    if path.exists():
        m=E.read(path)
        verify(m)
        return m
    paths = ('repo_bootstrap.py', 'src/bss_metrics.py', 'src/copula_target_samplers.py', 'src/copula_codine_bss_demo.py', 'src/codine_experiment_utils.py', 'src/run_copula_codine_main_experiments.py', 'experiments/comparisons/a1_common.py', 'comparators/methods_a1/__init__.py', 'comparators/methods_a1/ccca_variants.py', 'comparators/methods_a1/copulas_torch.py', 'comparators/methodes/ccca_paper.py', 'comparators/methodes/ccca_blocked.py', 'comparators/methodes/_utils.py', 'experiments/exp2/benchmark_utils.py', 'experiments/exp6/run_exp4_gumbel_tau_dimensionality.py', 'experiments/exp6/benchmark_utils.py', 'experiments/ccca_d2/run_a6.py', 'data/exp6_d2_ccca_runs.csv', 'artifacts/metrics/revision_20260917/experience_4/outputs/exp4_gumbel_tau030_runs.csv')
    files = {rel: E.sha(E.ROOT/rel) for rel in paths}
    own={str(p.relative_to(E.HERE)):E.sha(p) for p in E.HERE.rglob("*.py")}
    m={"protected_sha256":files,"a8_code_sha256":own,"plan_sha256":E.sha(E.HERE/"validation_plan.json"),
       "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
       "no_campaign":True,"stop_at_first_failure":True}
    E.dump(path,m,exclusive=True)
    return m
def verify(m):
    for rel,digest in m["protected_sha256"].items():
        if E.sha(E.ROOT/rel)!=digest:
            raise RuntimeError("MISMATCH protected file "+rel)
    for rel,digest in m["a8_code_sha256"].items():
        if E.sha(E.HERE/rel)!=digest:
            raise RuntimeError("A8 source changed after validation freeze: "+rel)
    if E.sha(E.HERE/"validation_plan.json")!=m["plan_sha256"]:
        raise RuntimeError("Validation plan changed")
def status_path(stage):
    return E.OUT/f"{stage}.json"
def memory_worker(d,block):
    from dataclasses import replace
    from ccca_blocked_nd import Settings,solve_known_gumbel
    from experience_4.run_exp4_gumbel_tau_dimensionality import make_scenario
    p=V.PLAN["memory"]
    row={"d":d,"block_size":block,"N":p["N"],"seed":p["seed"],"theta":p["theta"],
         "max_updates":1,"status":"error","pid":__import__("os").getpid(),
         "allocated":None,"reserved":None,"driver_total":None,"driver_free":None}
    try:
        torch.set_num_threads(6)
        if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
        _,x,_,_=make_scenario(d,p["seed"],n_samples=p["N"],kendall_tau=.3)
        row["X_sha256"]=__import__("hashlib").sha256(x.tobytes()).hexdigest()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.init()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free,total=torch.cuda.mem_get_info()
        row.update(driver_total=int(total),driver_free=int(free),gpu=torch.cuda.get_device_name(0),
                   torch=torch.__version__,cuda=torch.version.cuda,peak_reset=True)
        start=time.perf_counter()
        r=solve_known_gumbel(x,p["theta"],replace(Settings(),max_updates=1,block_size=block))
        torch.cuda.synchronize()
        row.update(status="completed",seconds=time.perf_counter()-start,updates=r["meta"]["attempted_updates"],stop_reason=r["meta"]["stop_reason"])
    except Exception as exc:
        row.update(status="out_of_memory" if isinstance(exc,torch.cuda.OutOfMemoryError) else "error",
                   error=str(exc),traceback=traceback.format_exc())
    finally:
        if torch.cuda.is_initialized():
            row.update(allocated=int(torch.cuda.max_memory_allocated()),reserved=int(torch.cuda.max_memory_reserved()))
        E.dump(E.OUT/"memory"/f"d{d}_b{block}.json",row,exclusive=True)
    print(row,flush=True)
def memory_test():
    folder=E.OUT/"memory"
    folder.mkdir(exist_ok=True)
    p=V.PLAN["memory"]
    rows=[]
    for d in p["dimensions"]:
        for block in p["block_sizes"]:
            path=folder/f"d{d}_b{block}.json"
            if path.exists():
                row=E.read(path)
            else:
                with (folder/f"d{d}_b{block}.log").open("x",encoding="utf-8") as log:
                    try:
                        r=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--memory-worker",str(d),str(block)],cwd=str(E.ROOT),stdout=log,stderr=subprocess.STDOUT,timeout=p["worker_timeout_seconds"])
                        if not path.exists(): raise RuntimeError(f"Worker exit {r.returncode}")
                    except Exception as exc:
                        row={"d":d,"block_size":block,"status":"error","error":str(exc),"allocated":None,"reserved":None}
                        E.dump(path,row,exclusive=True)
                row=E.read(path)
            rows.append(row)
            V.require(row["status"]=="completed" and row.get("updates")==1 and row.get("allocated",math.inf)<=p["max_peak_allocated_bytes"] and row.get("reserved",math.inf)<=p["max_peak_reserved_bytes"],
                      "Memory probe failed or exceeded6GiB",{"test":"MEMORY","cases":rows,"limits":p})
    return {"test":"MEMORY","cases":rows,"limits":p}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--memory-worker",nargs=2,type=int)
    args=parser.parse_args()
    if args.memory_worker:
        memory_worker(*args.memory_worker)
        return 0
    m=protected_manifest()
    functions={"T1":V.t1,"T2":V.t2,"T3":V.t3,"T4":V.t4,"B2":V.b2,"MEMORY":memory_test}
    for stage in STAGES:
        path=status_path(stage)
        if path.exists():
            result=E.read(path)
            if result["status"]=="FAIL":
                print("Stopped: existing failure",stage,flush=True)
                return 2
            print("Preserving PASS",stage,flush=True)
            continue
        print("Starting",stage,flush=True)
        start=time.perf_counter()
        try:
            details=functions[stage]()
            result={"status":"PASS","elapsed_seconds":time.perf_counter()-start,"details":details}
        except Exception as exc:
            result={"status":"FAIL","elapsed_seconds":time.perf_counter()-start,
                "error":str(exc),"traceback":traceback.format_exc(),"details":getattr(exc,"details",{})}
        E.dump(path,result,exclusive=True)
        verify(m)
        print(stage,result["status"],result.get("error",""),flush=True)
        if result["status"]=="FAIL":
            E.dump(E.OUT/"integrity.json",{"status":"PASS","protected_files_unchanged":len(m["protected_sha256"]),"no_campaign":True,"stopped_at":stage})
            return 2
    verify(m)
    E.dump(E.OUT/"integrity.json",{"status":"PASS","protected_files_unchanged":len(m["protected_sha256"]),"no_campaign":True,"all_validation_passed":True})
    print("All validation passed. No campaign launched.",flush=True)
    return 0
if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
