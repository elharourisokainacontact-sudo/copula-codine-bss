from __future__ import annotations
import argparse
import contextlib
import csv
import io
import json
import sys
from pathlib import Path
from repo_bootstrap import REPO_ROOT
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(REPO_ROOT/"experiments/exp6_fairness"))
    import common
    torch=common.torch
    result={"torch":torch.__version__,"cuda_available":torch.cuda.is_available()}
    if not result["cuda_available"]:
        raise RuntimeError("torch.cuda.is_available() is False")
    result["gpu"]=torch.cuda.get_device_name(0)
    result["power_start"]=common.power()
    if result["power_start"]["AC"]!=1:
        raise RuntimeError("AC power is required for the smoke replay")
    from materialize import make_data
    from experience_4.run_exp4_gumbel_tau_dimensionality import gumbel_dimension_config
    from copula_target_samplers import sample_target_copula
    from codine_experiment_utils import pca_whiten
    import copula_codine_bss_demo as demo
    import ctypes
    held=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if not held:
        raise RuntimeError("SetThreadExecutionState failed")
    try:
        data,_=make_data(0,2)
        x,s,ae=data["X"],data["S"],data["A_eff"]
        cfg=gumbel_dimension_config(0,len(x),1000,2)
        xw,white=pca_whiten(x)
        uv,_=sample_target_copula(size=max(4096,len(x)),n_src=2,family="gumbel",param=10/7,seed=100000)
        with contextlib.redirect_stdout(io.StringIO()):
            y,b,h=demo.train_codine_bss(xw,s,white@ae,cfg,reference_uv_np=uv)
        evaluation=demo.evaluate_demixing(y,s,b@white,ae)
        score=float(evaluation["mean_snr_db"])
        expected=42.291226948399625
        result["exp6"]={"D":2,"seed":0,"SNR":score,"expected":expected,"absolute_difference":abs(score-expected),"passed":score==expected}
        result["power_end"]=common.power()
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps(result["exp6"]),flush=True)
        if score!=expected:
            raise RuntimeError(f"Exp. 6 smoke mismatch: {score!r} != {expected!r}; difference={abs(score-expected)!r}")
        with (REPO_ROOT/"data/exp2_dependent_runs.csv").open(encoding="utf-8-sig",newline="") as stream:
            rows=[r for r in csv.DictReader(stream) if r["Method"]=="Copula-CODINE BSS"]
        if len(rows)!=5:
            raise RuntimeError(f"Table 9 expected 5 Copula-CODINE rows, found {len(rows)}")
        means={k:sum(float(r[k]) for r in rows)/len(rows) for k in ["SNR(dB)","|r|","MSE"]}
        rounded={"SNR(dB)":round(means["SNR(dB)"],2),"|r|":round(means["|r|"],6),"MSE":float(format(means["MSE"],".2e"))}
        expected_row={"SNR(dB)":38.37,"|r|":0.999564,"MSE":8.72e-4}
        result["table9"]={"n":len(rows),"means":means,"rounded":rounded,"expected":expected_row,"passed":rounded==expected_row}
        result["passed"]=result["exp6"]["passed"] and result["table9"]["passed"]
        args.report.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps(result["table9"]),flush=True)
        if rounded!=expected_row:
            raise RuntimeError(f"Table 9 smoke mismatch: {rounded!r} != {expected_row!r}")
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=="__main__":
    main()
