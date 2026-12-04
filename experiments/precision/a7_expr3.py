from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import a7_common as BASE
from a7_common import *
from dataclasses import asdict, replace
import copy, statistics

LEGACY_OUT = BASE.OUT
OUT = LEGACY_OUT / "protocol_expr3"
OUT.mkdir(exist_ok=True)
ARCHIVE = OUT / "archive"
ARCHIVE.mkdir(exist_ok=True)
SERIES = "protocole N = 1000 (Exp. 3)"
LEGACY_SERIES = "protocole dimensionnel (Exp. 6)"
SERIES_IDS = ("codine_exp6", "codine_exp3", "ccca", "keziou")
DISPLAY = {"codine_exp6": "Copula-CODINE — " + LEGACY_SERIES,
           "codine_exp3": "Copula-CODINE — " + SERIES,
           "ccca": "CCCA-FGM-ND", "keziou": "Keziou"}
NEW_CODE = ("a7_expr3.py", "run_a7_expr3.py")

def protect_legacy_writes(event, args):
    if event != "open":
        return
    path, mode, flags = args
    writing = (isinstance(mode, str) and any(c in mode for c in "wax+"))
    writing |= isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    if not writing or isinstance(path, int) or path is None:
        return
    resolved = Path(os.fsdecode(path)).resolve()
    if (resolved.is_relative_to(LEGACY_OUT) and not resolved.is_relative_to(OUT)
            and resolved != LEGACY_OUT / "RESULTATS_A7.md"):
        raise PermissionError("Existing A7 outputs are immutable: " + str(resolved))

sys.addaudithook(protect_legacy_writes)

def config(d, seed):
    return replace(BASE.config(d, seed), num_epochs=800, milestones=(600,),
                   checkpoint_min_epoch=100)

def source_record(first, last, purpose):
    records = read_json(PROTOCOL_REFERENCE)["source_provenance"]
    matches = [record for record in records if record["first_line"] == first
               and record["last_line"] == last and record["purpose"] == purpose]
    demand(len(matches) == 1, "missing or ambiguous frozen protocol excerpt: " + purpose)
    return copy.deepcopy(matches[0])

def provenance():
    return [
        source_record(3294,3294,"800 separator / 2400 critic; LR step 600; free separator; target pool 4096 at N=1000; plateau E100"),
        source_record(3311,3315,"E100={100,...,800}; pool sizes follow the order of N"),
        source_record(1045,1059,"No labels in updates/selection; three ReLU hidden layers width128; 3 critic steps; LR=1e-3 and gamma0.1"),
        source_record(1061,1074,"Identity; Adam betas(.9,.99); gradient EMA .9; clipping norm5; evaluation EMA .96; row normalization"),
        source_record(857,867,"Symmetric whitening, covariance divisor N and ridge1e-12"),
        source_record(1080,1099,"Gaussian CDF smoothing and adaptive bandwidth; numerical safeguards"),
        source_record(3537,3565,"Checkpoints every100; ranks; m=min(1024,N); seed7919+s; biased MMD; latest within 1.25 minimum; no source selection"),
        source_record(3956,3963,"Independent target RNG100000+s; max(4096,N) pool"),
        source_record(1754,1763,"Published Exp.3 is D=2, FGM theta=.9, G1/G2; freshly generated data"),
        source_record(1773,1796,"Table9: published N=1000 SNR35.50 +/-10.01 over five seeds; nonpaired reference"),
        source_record(3300,3300,"Preserved Exp.6 series:1000/3000,LR700,pool20000,E200"),
        source_record(3580,3630,"Pairwise FGM sampler reused; no new sampler"),
    ]

def snapshot():
    path = OUT / "preserved_exp6_sha256.json"
    if path.exists():
        saved = read_json(path)
        for relative, expected in saved.items():
            demand(sha(ROOT / relative) == expected, "existing Exp.6 artifact changed: " + relative)
        return saved
    paths = [p for p in LEGACY_OUT.iterdir() if p.is_file() and p.name != "RESULTATS_A7.md"]
    paths += [HERE/name for name in ("a7_common.py","run_a7.py")]
    paths += [p for p in (HERE/"source_execution").rglob("*") if p.is_file()]
    saved = {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    dump(path, saved, exclusive=True)
    return saved

def verify_protected(manifest):
    BASE.verify_protected(manifest)
    for relative, expected in manifest["preserved_exp6_sha256"].items():
        demand(sha(ROOT/relative)==expected, "existing Exp.6 file changed: "+relative)
    for relative, expected in manifest["a7_code_sha256"].items():
        demand(sha(ROOT/relative)==expected, "A7 implementation changed: "+relative)
    return True

def preflight():
    old = read_json(LEGACY_OUT/"protocol_a7.json")
    BASE.verify_protected(old)
    for name, expected in old["a7_code_sha256"].items():
        demand(sha(ROOT/name)==expected, "existing A7 code changed: "+name)
    saved = snapshot()
    pilot = read_json(PILOT/"protocol.json")
    demand(pilot["evaluation"] == METRICS.METRIC_VERSION == "centered-reference-ls-v1", "metric version")
    demand(pilot["theta"]=="0.9 / binomial(D,2)" and pilot["theta_ratio"]==.9, "FGM protocol")
    demand(sha(PILOT/"runs.csv")==old["pilot_runs_sha256"], "pilot CSV changed")
    if not callable(getattr(BENCH,"sample_fgm_copula_np",None)):
        raise LookupError()
    checks=[]
    for d in DIMS:
        for seed in SEEDS:
            arrays, info = load_case(d,seed)
            expected = next(r for r in old["pairing_checks"] if r["D"]==d and r["seed"]==seed)
            demand(info==expected, "Exp.3 / Exp.6 input pairing")
            prior = read_json(LEGACY_OUT/f"codine_d{d}_seed{seed}.json")
            demand(prior["status"]=="completed", "preserved run missing")
            with np.load(ROOT/prior["artifact"],allow_pickle=False) as z:
                for key in ("X","S","A"):
                    demand(bit_equal(z[key],arrays[key]), "Exp.6 / pilot "+key)
            demand(prior["theta_pair"]==theta_from_ratio(d,pilot["theta_ratio"])[0], "theta float representation")
            checks.append(info)
    cfg_old, cfg_new = asdict(BASE.config(2,5001)), asdict(config(2,5001))
    delta={k:{"exp6":cfg_old[k],"exp3":cfg_new[k]} for k in cfg_old if cfg_old[k]!=cfg_new[k]}
    demand(set(delta)=={"num_epochs","milestones","checkpoint_min_epoch"},"unexpected config changes")
    manifest=copy.deepcopy(old)
    manifest.update(version="A7-Exp3-v1",series=SERIES,series_id="codine_exp3",
        preserved_series=LEGACY_SERIES,target_reference_size=4096,
        target_pool_reason="Explicit Table B.1 Exp.3 N=1000 entry; same target seed and sampler as Exp.6.",
        config_example=asdict(config(2,5001)), config_changes=delta,
        scope_note="Exp.3 settings extended from the manuscript D=2 to pilot D=2,3,5,10 at user request; no retuning.",
        source_provenance=provenance(),pairing_checks=checks,
        preserved_exp6_sha256=saved,
        a7_code_sha256={**old["a7_code_sha256"],**{(HERE/name).relative_to(ROOT).as_posix():sha(HERE/name) for name in NEW_CODE}},
        published_reference={"snr_db":35.50,"std_db":10.01,"N":1000,"D":2,"theta":.9,
            "n_seeds":5,"table":"Exp.3, Table9, tab:exp3_scalability","paired":False,
            "note":"Different datasets and marginals; a contextual reference only."})
    manifest["source_sha256"].update({
        'comparators/methodes/ccca_fgm_nd.py':sha(REPO_ROOT/'comparators/methodes/ccca_fgm_nd.py'),
        'experiments/exp6/run_ccca_nd_pilot.py':sha(REPO_ROOT/'experiments/exp6/run_ccca_nd_pilot.py')})
    path=OUT/"protocol_a7.json"
    if path.exists():
        demand(read_json(path)==json_safe(manifest),"frozen Exp.3 protocol changed on resume")
    else:
        dump(path,manifest,exclusive=True)
    verify_protected(manifest)
    dump(OUT/"pairing_verification.json",{"status":"PASS","cases":checks,
        "checks":"dtype, shape, exact C-order bytes: new raw inputs = pilot CCCA = pilot Keziou = preserved Exp.6 archives"})
    return manifest

def stat(values):
    return {"n":len(values), "mean":float(np.mean(values)) if values else None,
            "std":float(np.std(values,ddof=1)) if len(values)>1 else None}
def fmt(values):
    s=stat(values)
    return "—" if not s["n"] else (f'{s["mean"]:.6g} ± {s["std"]:.6g}' if s["n"]>1 else f'{s["mean"]:.6g} (n=1)')
def values(group,key):
    return [float(r[key]) for r in group if r.get(key) not in (None,"")]
def label(key):
    return "abs(r)" if key=="|r|" else key

def collect():
    paired=[]
    for folder, sid, title in ((LEGACY_OUT,"codine_exp6",LEGACY_SERIES),(OUT,"codine_exp3",SERIES)):
        for d in DIMS:
            for seed in SEEDS:
                path=folder/f"codine_d{d}_seed{seed}.json"
                row=flat(read_json(path)) if path.exists() else {"Method":"codine","D":d,"seed":seed,"N_samples":1000,"status":"pending"}
                row.update(series_id=sid,series=title,method_display=DISPLAY[sid],
                           origin=str(path.relative_to(ROOT)),
                           origin_sha256=sha(path) if path.exists() else None)
                paired.append(row)
    for row in pilot_rows():
        row=dict(row)
        row.update(series_id=row["Method"],series="pilote 24/09/2026",method_display=DISPLAY[row["Method"]],
                   origin=str((PILOT/"runs.csv").relative_to(ROOT)),origin_sha256=sha(PILOT/"runs.csv"))
        paired.append(row)
    return sorted(paired,key=lambda r:(int(r["D"]),int(r["seed"]),SERIES_IDS.index(r["series_id"])))

def summaries(manifest):
    verify_protected(manifest)
    paired=collect()
    runs=[r for r in paired if r["series_id"]=="codine_exp3"]
    write_csv(OUT/"runs_a7.csv",runs)
    write_csv(OUT/"paired_nd.csv",paired)
    with (OUT/"paired_nd.csv").open(encoding="utf-8",newline="") as stream:
        exported=list(csv.DictReader(stream))
    for old in pilot_rows():
        row=next(r for r in exported if r["series_id"]==old["Method"] and r["D"]==old["D"] and r["seed"]==old["seed"])
        demand(all(row[k]==v for k,v in old.items()),"baseline export changed")
    aggregates=[]
    for d in DIMS:
        for sid in SERIES_IDS:
            group=[r for r in paired if int(r["D"])==d and r["series_id"]==sid and r["status"]=="completed"]
            row={"D":d,"series_id":sid,"method_display":DISPLAY[sid],"completed":len(group)}
            for key in METRIC_KEYS:
                s=stat(values(group,key))
                row[key+"_mean"],row[key+"_std"]=s["mean"],s["std"]
            aggregates.append(row)
    write_csv(OUT/"summary_a7.csv",aggregates)
    differences=[]
    details=[]
    for d in DIMS:
        for sid in SERIES_IDS[:2]:
            for key in METRIC_KEYS:
                delta=[]
                for seed in SEEDS:
                    a=next(r for r in paired if int(r["D"])==d and int(r["seed"])==seed and r["series_id"]==sid)
                    b=next(r for r in paired if int(r["D"])==d and int(r["seed"])==seed and r["series_id"]=="ccca")
                    if a["status"]==b["status"]=="completed" and a.get(key) not in (None,""):
                        value=float(a[key])-float(b[key])
                        delta.append(value)
                        details.append({"D":d,"seed":seed,"series_id":sid,"metric":key,"difference":value})
                s=stat(delta)
                differences.append({"D":d,"series_id":sid,"metric":key,"n_pairs":s["n"],
                    "positive":sum(v>0 for v in delta),"mean":s["mean"],"std":s["std"]})
    write_csv(OUT/"paired_differences.csv",differences)
    write_csv(OUT/"paired_differences_by_seed.csv",details)

