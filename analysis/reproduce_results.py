from pathlib import Path
import argparse
import json
import os
import shutil
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "analysis/inputs"
CATALOG = json.loads((ROOT / "analysis/result_catalog.json").read_text(encoding="utf-8"))
METRICS = ["SNR(dB)", "|r|", "MSE", "Amari", "time_total(s)"]
RES = "artifacts/metrics/revision_20260917/"
FAIR = "experiments/exp6_fairness/"
PREC = "experiments/precision_flops/results/"

def read(path):
    return pd.read_csv(ROOT / path, float_precision="round_trip")

def aggregate(df, groups, metrics, statistics=("count", "mean", "std")):
    result = df.groupby(groups, dropna=False)[metrics].agg(list(statistics))
    result.columns = ["_".join(map(str, c)) for c in result.columns]
    return result.reset_index()

def experiment(number):
    if number in (1, 2, 3, 4):
        old = {1:"baseline_exp1",2:"exp2_dependent_runs",3:"baseline_exp3",4:"baseline_exp4"}[number]
        a, b = read("data/" + old + ".csv"), read(f"data/new_methods_exp{number}.csv")
        frame = pd.concat([a, b], ignore_index=True)
        if number == 3:
            frame["N"] = frame["N_samples"].combine_first(frame["N"])
        if number == 4:
            frame["ratio"] = frame["theta_ratio_requested"].combine_first(frame["ratio"])
    elif number == 5:
        a = read("data/exp5_run_metrics.csv").rename(columns={
            "copula":"family","marginal_profile":"profile","method":"Method",
            "SNR_dB":"SNR(dB)","abs_r":"|r|","time_total_s":"time_total(s)"})
        b = read("data/new_methods_exp5.csv")
        b = b[b.method_key.eq("ccca_known")]
        frame = pd.concat([a,b],ignore_index=True)
    else:
        a = read("data/exp6_codine_runs.csv")
        b = pd.concat([read("data/exp6_d2_ccca_runs.csv"),read("data/exp6_d3_ccca_runs.csv")],ignore_index=True)
        b["Method"] = "CCCA float64"
        b["time_total(s)"] = b["time_total"]
        b32 = read("data/exp6_ccca_float32_same_session.csv")
        frame = pd.concat([a,b,b32],ignore_index=True)
        fair = read("data/exp6_codine_float32_same_session.csv")
        for _,row in fair.iterrows():
            mask = frame.D.eq(row.D) & frame.seed.eq(row.seed) & frame.Method.eq(row.Method)
            assert mask.sum()==1
            for metric in METRICS:
                frame.loc[mask,metric]=row[metric]
    return frame

def copula():
    a=read("data/copula_assessment_baseline.csv")
    b=read("data/new_methods_exp2.csv").rename(columns={
        "DC_aligned":"copula_ISE","tau_aligned":"kendall_tau","DC_raw":"raw_copula_ISE",
        "tau_raw":"raw_kendall_tau"})
    frame=pd.concat([a,b],ignore_index=True)
    frame["copula_discrepancy_x10000"]=frame["copula_ISE"]*10000
    frame["raw_discrepancy_x10000"]=frame["raw_copula_ISE"]*10000
    return frame

def resources():
    a=read(RES+"table7_resources/resource_runs.csv")
    b=read(PREC+"precision_final_runs.csv")
    b=b[b.dtype.eq("float64")].copy()
    b["method"]="ccca";b["n"]=b.N
    b["total_seconds"]=b.time_total_s;b["core_seconds"]=b.time_core_s
    b["separator_updates"]=b.updates;b["critic_updates"]=0
    b["source_draws"]=b.N*b.updates;b["target_draws"]=0
    for target,source in {
        "cuda_allocated_gib":"peak_cuda_allocated_bytes",
        "cuda_reserved_gib":"peak_cuda_reserved_bytes","peak_rss_gib":"peak_rss_bytes",
        "peak_Dedicated Usage_gib":"peak_windows_dedicated_bytes",
        "peak_Shared Usage_gib":"peak_windows_shared_bytes"}.items():
        b[target]=b[source]/2**30
    return pd.concat([a,b],ignore_index=True)

def scaling():
    frame=pd.concat([pd.read_csv(ROOT/"data/scaling_runs.csv"),
        read("data/scaling_runs_ccca_float32.csv")],ignore_index=True)
    rows=[]
    for (method,n),g in frame.groupby(["method","N"]):
        good=g[g.status.eq("ok")]
        rows.append(dict(method=method,N=n,n_completed=len(good),time_mean=good.time_train.mean(),
            time_sd=good.time_train.std(),snr_mean=good.snr.mean(),snr_sd=good.snr.std(),
            peak_GB=g.peak_gpu_gb.max(),statuses=json.dumps(g.status.value_counts().to_dict(),sort_keys=True)))
    return pd.DataFrame(rows)

def tables(rid):
    if rid in [f"T{i}" for i in range(1,7)]:
        return {}
    if rid=="T7":
        d=read("experiments/exp0/outputs/exp0_gradient_validation_runs.csv")
        return {"summary":aggregate(d,["Method","finite_difference_eps"],["absolute_gradient_error","relative_gradient_error"])}
    if rid in ["T8","T9","T10","T12","T13","T15"]:
        number={"T8":1,"T9":2,"T10":3,"T12":4,"T13":5,"T15":6}[rid]
        d=experiment(number)
        groups={1:["Method"],2:["Method"],3:["N","Method"],4:["ratio","Method"],5:["family","Method"],6:["D","Method"]}[number]
        output={"summary":aggregate(d,groups,METRICS)}
        if number==5:output["overall"]=aggregate(d,["Method"],METRICS)
        return output
    if rid=="T11":
        d=pd.concat([read("data/equal_time_budget.csv"),read("data/equal_time_budget_ccca_float32.csv")],ignore_index=True)
        return {"summary":aggregate(d,["N","method"],["snr@2s","snr@10s","snr@30s","snr@120s"])}
    if rid=="T14":
        d=read("data/exp5_paired_comparisons_runs.csv")
        out=aggregate(d,["comparator","copula","marginal_profile"],["delta_SNR_dB"])
        wins=d.assign(positive=d.delta_SNR_dB.gt(0)).groupby(["comparator","copula","marginal_profile"]).positive.sum().reset_index()
        return {"summary":out.merge(wins,on=["comparator","copula","marginal_profile"])}
    if rid=="T16":
        return {"summary":aggregate(copula(),["Method"],["copula_discrepancy_x10000","kendall_tau","abs_tau_error"])}
    if rid=="T17":
        a=read(RES+"smoothing_sensitivity/per_seed_results.csv")
        b=read(RES+"fixed_bandwidth_control/per_seed_results.csv")
        metrics=["SNR_dB","MSE","Amari","copula_ISE"]
        return {"bandwidth":aggregate(a[a.batch_size.eq(1024)],["alpha"],metrics),
            "batch_size":aggregate(b,["batch_size"],metrics)}
    if rid=="T18":
        d=read("data/failure_run_records.csv")
        d["below25"]=d.snr.lt(25).astype(int);d["below20"]=d.snr.lt(20).astype(int)
        return {"summary":d.groupby(["experiment","method"]).agg(n=("snr","count"),below25=("below25","sum"),below20=("below20","sum")).reset_index()}
    if rid in ["TS1","TS2"]:
        d=experiment(2);d=d[d.Method.str.contains("RADICAL|DDICA|FastICA|JADE|ECOPICA",regex=True)]
        metric="Amari" if rid=="TS1" else "MSE"
        return {"per_seed":d[["Method","seed",metric]],"summary":aggregate(d,["Method"],[metric])}
    if rid in ["TS3","TS4","TS5"]:
        d=resources()
        if rid=="TS3":
            for k in ["source_draws","target_draws"]:d[k]=d[k]/1e6
            return {"summary":aggregate(d,["n","method"],["separator_updates","critic_updates","source_draws","target_draws"],["min","max"])}
        if rid=="TS4":
            d["outside_loop_seconds"]=d.total_seconds-d.core_seconds
            return {"summary":aggregate(d,["n","method"],["total_seconds","core_seconds","outside_loop_seconds"])}
        return {"summary":aggregate(d,["n","method"],["cuda_allocated_gib","cuda_reserved_gib","peak_Dedicated Usage_gib","peak_Shared Usage_gib","peak_rss_gib"],["max"])}
    if rid=="TS6":
        d=read("experiments/scaling/outputs/keziou_timing/timing.csv")
        d=d[d.N.isin([1000,2000,5000,7000])].copy()
        timing=read(RES+"table7_resources/resource_runs.csv")
        timing=timing[timing.method.eq("keziou")]
        for _,r in timing.iterrows():
            mask=d.N.eq(r.n)&d.seed.eq(r.seed)&d.dtype.eq("float64")
            assert mask.sum()==1
            d.loc[mask,"wall"]=r.total_seconds
        paired=d.pivot(index=["N","seed"],columns="dtype",values="snr")
        paired["absolute_snr_difference"]=(paired["float64"]-paired["float32"]).abs()
        return {"summary":aggregate(d,["N","dtype"],["wall","peak_gpu_gb"],["mean","std","max"]),
            "paired_max_difference":paired.groupby("N").absolute_snr_difference.max().reset_index()}
    if rid=="TS7":
        return {"summary":read("experiments/codine64/exp6/outputs/summary_exp6_float64.csv"),
            "paired":read("experiments/codine64/exp6/outputs/paired_precision_deltas.csv")}
    if rid in ["TS8","TS9"]:
        d=read(PREC+"precision_final_runs.csv") if rid=="TS8" else read("analysis/inputs/ccca_precision_exp6.csv")
        groups=["N","dtype"] if rid=="TS8" else ["D","dtype"]
        if rid=="TS9":
            archived=pd.concat([read("data/exp6_d2_ccca_runs.csv"),read("data/exp6_d3_ccca_runs.csv")],ignore_index=True)
            archived=archived.rename(columns={"time_total":"time_total_s","meta.stop_reason":"stop_reason","meta.attempted_updates":"updates"})
            archived["dtype"]="float64"
            archived["peak_cuda_allocated_bytes"]=np.nan
            d=pd.concat([d[d.dtype.eq("float32")],archived],ignore_index=True)
        d["peak_allocation_GiB"]=d["peak_cuda_allocated_bytes"]/2**30
        return {"summary":aggregate(d,groups,["SNR(dB)","time_total_s","peak_allocation_GiB","updates"]),
            "stopping":d.groupby(groups+["stop_reason"]).size().rename("n").reset_index()}
    if rid=="TS10":
        d=read("experiments/ccca_budget/results_by_seed.csv")
        d=d[d.policy.eq("extended") & d.budget.isin([250,500,1000])]
        return {"summary":aggregate(d,["N","budget"],["SNR(dB)","training_time_s"])}
    if rid=="TS11":
        return {"density_validation":json.loads((ROOT/FAIR/"density_validation.json").read_text(encoding="utf-8"))}
    if rid=="TS12":
        timing=read(FAIR+"time_summary.csv")
        timing["ratio_CCCA_over_CODINE"]=1/timing["ratio_CODINE_over_CCCA"]
        memory=read(FAIR+"memory.csv")
        memory=memory[memory.task.eq("A")&memory.retained_timing.astype(str).str.lower().eq("true")].copy()
        metrics=["CUDA_peak_allocated_bytes","CUDA_peak_reserved_bytes","host_RSS_peak_bytes","Windows_dedicated_peak_bytes","Windows_shared_peak_bytes"]
        for col in metrics:memory[col.removesuffix("_bytes")+"_GB"]=memory[col]/1e9
        return {"timing":timing,"memory":aggregate(memory,["cell","method"],[col.removesuffix("_bytes")+"_GB" for col in metrics])}
    if rid=="TS13":
        return {"contrasts":read(FAIR+"paired_contrasts.csv"),"per_seed":read(FAIR+"paired_differences.csv")}
    if rid=="TS14":
        d=read(FAIR+"budget_changes.csv")
        d=d[d.from_update.eq(500)&d.to_update.eq(1000)]
        milestones=read(FAIR+"milestones.csv")
        milestones=milestones[milestones.task.eq("B")&milestones.retained_timing.astype(str).str.lower().eq("true")&milestones["update"].isin([500,1000])]
        return {"summary":aggregate(d,["cell"],["SNR_change"]),"timing":aggregate(milestones,["cell","update"],["optimization_s"])}
    inputs={"TS15":"profile_breakdown.csv","TS16":"instrumented_flops.csv","TS17":"operator_times.csv"}
    if rid in inputs:return {"summary":read("analysis/inputs/"+inputs[rid])}
    if rid=="TS18":
        return {"arithmetic":read(PREC+"flops_unified_final.csv"),"transcendentals":read(PREC+"transcendental_complete_counts.csv")}
    if rid=="TS19":
        d=copula();d=d[d.Method.str.contains("Copula-CODINE|Keziou|CCCA",regex=True)]
        return {"per_seed":d[["Method","seed","raw_discrepancy_x10000","raw_kendall_tau","copula_discrepancy_x10000","kendall_tau"]]}
    if rid=="TS20":return {"summary":scaling()}
    if rid=="TS21":
        d=read("data/stationarity_summary.csv");metrics=["relchg_eval_100","relchg_eval_1000"]
        d[metrics]=d[metrics]*100
        return {"percent_summary":aggregate(d,["D"],metrics,["median","min","max"])}
    if rid=="TS22":
        d=experiment(5);pooled=d.copy();pooled["family"]="all"
        return {"summary":aggregate(pd.concat([d,pooled],ignore_index=True),["family","profile","Method"],["SNR(dB)"])}
    raise ValueError(rid)

def figure(rid, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    if rid=="F1":
        d=resources();fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
        for method,g in d.groupby("method"):
            t=g.groupby("n").total_seconds.agg(["mean","std"])
            axes[0].errorbar(t.index,t["mean"],yerr=t["std"],fmt="o-",capsize=3,label=method)
            memory=g.groupby("n").cuda_allocated_gib.max()
            axes[1].plot(memory.index,memory.values,"o-",label=method)
        axes[0].set(yscale="log",ylabel="Total method-call time (s)")
        axes[1].set(ylabel="Maximum CUDA tensor allocation (GiB)")
        for ax in axes:ax.set_xlabel("Sample size N");ax.legend();ax.grid(alpha=.2)
    elif rid=="F2":
        d=read("analysis/inputs/anytime_curves.csv")
        fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True,layout="constrained")
        for ax,n in zip(axes,[2000,4000,7000]):
            for method,g in d[d.N.eq(n)].groupby("method"):
                g=g.sort_values("time")
                ax.step(g.time,g["median"],where="post",label=method)
                ax.fill_between(g.time,g.p25,g.p75,step="post",alpha=.1)
            ax.set(title=f"N = {n}",xscale="log",xlabel="Training time (s)");ax.grid(alpha=.2)
        axes[0].set_ylabel("SNR (dB)");axes[-1].legend(fontsize=8)
    elif rid=="F3":
        d=scaling();fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
        for method,g in d.groupby("method"):
            good=g[g.n_completed.gt(0)];failed=g[g.n_completed.eq(0)&g.peak_GB.notna()]
            line=axes[0].errorbar(good.N,good.time_mean,yerr=good.time_sd,fmt="o-",label=method)
            color=line.lines[0].get_color()
            axes[1].plot(good.N,good.peak_GB,"o-",color=color)
            axes[1].scatter(failed.N,failed.peak_GB,marker="x",color=color)
        for ax in axes:ax.set(xscale="log",yscale="log",xlabel="Sample size N");ax.grid(alpha=.2)
        axes[0].set_ylabel("Training time, mean and SD (s)")
        axes[1].set_ylabel("Maximum tensor allocation (GB)");axes[0].legend(fontsize=8)
    elif rid=="F4":
        d=experiment(4);fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
        for method,g in d.groupby("Method"):
            t=g.groupby("ratio")["SNR(dB)"].agg(["mean","std"])
            ax.errorbar(t.index,t["mean"],yerr=t["std"],fmt="o-",capsize=3,label=method)
        ax.set(xlabel="Normalized FGM dependence",ylabel="SNR (dB)");ax.legend(fontsize=8);ax.grid(alpha=.2)
    elif rid=="F5":
        d=experiment(5);families=sorted(d.family.unique())
        fig,axes=plt.subplots(1,len(families),figsize=(13,4),sharey=True,layout="constrained")
        for ax,family in zip(axes,families):
            profiles=sorted(d.profile.unique());positions=np.arange(len(profiles))
            for j,(method,g) in enumerate(d[d.family.eq(family)].groupby("Method")):
                t=g.groupby("profile")["SNR(dB)"].agg(["mean","std"]).reindex(profiles)
                ax.errorbar(positions+(j-1)*.08,t["mean"],yerr=t["std"],fmt="o-",capsize=3,label=method)
            ax.set_xticks(positions,profiles,rotation=30,ha="right");ax.set_title(family);ax.grid(alpha=.2)
        axes[0].set_ylabel("SNR (dB)");axes[-1].legend(fontsize=8)
    elif rid=="F6":
        d=read("data/exp6_codine_runs.csv");memory=read("analysis/inputs/dimension_memory.csv")
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for seed,g in d.groupby("seed"):axes[0].scatter(g.D+(seed-2)*.065,g["SNR(dB)"],label=f"Seed {seed}")
        t=d.groupby("D")["SNR(dB)"].agg(["mean","std"])
        axes[0].errorbar(t.index,t["mean"],yerr=t["std"],fmt="kD",capsize=3)
        axes[1].plot(memory.D,memory.peak_allocated_MiB,"o-")
        axes[0].set_ylabel("SNR (dB)");axes[1].set_ylabel("Peak allocated tensors (MiB), seed 0")
        for ax in axes:ax.set(xlabel="Number of sources D",xticks=[2,3,5,8,10]);ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
    elif rid=="F7":
        d=read(RES+"d8_diagnostics/original_checkpoints.csv")
        spectrum=read("analysis/inputs/d8_spectrum.csv")
        fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
        for seed,g in d.groupby("seed"):
            style="--" if seed in [1,4] else "-"
            for ax,metric in zip(axes.flat[:3],["SNR_dB","critic_objective","MMD2"]):
                ax.plot(g.iteration,g[metric],style,label=f"Seed {seed}")
                ax.set(xlabel="Separator updates",ylabel=metric)
            t=spectrum[spectrum.seed.eq(seed)]
            axes[1,1].plot(t["index"],t.singular_value,style)
        axes[1,0].set_yscale("log");axes[1,1].set(xlabel="Singular-value index",ylabel="Separator singular value")
        for ax in axes.flat[:3]:ax.axvline(700,color=".6",ls=":")
        for ax in axes.flat:ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
    elif rid=="F8":
        d=read("analysis/inputs/copula_residual_grids.csv")
        fig,axes=plt.subplots(1,4,figsize=(12,3.2),layout="constrained")
        for ax,method in zip(axes,["True sources","Copula-CODINE","Keziou 2014","JADE"]):
            grid=d[d.method.eq(method)].pivot(index="u2",columns="u1",values="residual")
            im=ax.pcolormesh(grid.columns,grid.index,grid.values,cmap="RdBu_r",vmin=-.07,vmax=.07,rasterized=True)
            ax.set(title=method,xlabel="u1",ylabel="u2",aspect="equal",xticks=[0,.5,1],yticks=[0,.5,1])
        fig.colorbar(im,ax=axes,label="Empirical CDF minus target CDF",shrink=.8)
    elif rid=="FS1":
        d=read("analysis/inputs/stationarity_curves.csv")
        fig,axes=plt.subplots(2,3,figsize=(12,6),layout="constrained")
        for ax,dimension in zip(axes.flat,[2,3,5,8,10]):
            for seed,g in d[d.D.eq(dimension)].groupby("seed"):
                ax.plot(g["update"],g.relative_change,"--" if dimension==8 and seed in [1,4] else "-",label=f"Seed {seed}")
            ax.set(title=f"D = {dimension}",yscale="log",xlabel="Separator update",ylabel="Relative Frobenius change",
                xticks=[100,300,500,700,1000])
            for value in [.01,.001]:ax.axhline(value,color=".6",ls=":",lw=.7)
            ax.grid(alpha=.2)
        axes.flat[-1].axis("off");axes.flat[0].legend(fontsize=8)
    else:raise ValueError(rid)
    for extension in ["pdf","png"]:fig.savefig(output/(rid+"."+extension),bbox_inches="tight",dpi=160)
    plt.close(fig)

def produce(rid, output):
    output.mkdir(parents=True,exist_ok=True)
    entry=CATALOG[rid]
    if entry["kind"]=="figure":
        figure(rid,output)
        return
    shutil.copyfile(ROOT/entry["reference"],output/(rid+"_reference.tex"))
    for name,value in tables(rid).items():
        if isinstance(value,pd.DataFrame):value.to_csv(output/(rid+"_"+name+".csv"),index=False)
        else:(output/(rid+"_"+name+".json")).write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result",choices=["all",*CATALOG])
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    for rid in CATALOG if args.result=="all" else [args.result]:
        produce(rid,args.out)
        print(rid,"done",flush=True)

if __name__=="__main__":
    main()