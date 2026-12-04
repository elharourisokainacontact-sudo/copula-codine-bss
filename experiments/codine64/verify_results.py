from pathlib import Path
import csv
import json
import math
import statistics

HERE = Path(__file__).resolve().parent

def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def require_close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")

def main():
    raw = read("exp6/outputs/runs_exp6_float64.csv")
    pairs = read("exp6/outputs/paired_exp6.csv")
    deltas = read("exp6/outputs/paired_precision_deltas.csv")
    summaries = read("exp6/outputs/summary_exp6_float64.csv")
    assert len(raw) == 10 and len(pairs) == 30 and len(deltas) == 10 and len(summaries) == 2
    results = []
    for d in ["2", "3"]:
        g = [r for r in raw if r["D"] == d]
        delta = [r for r in deltas if r["D"] == d]
        row = next(r for r in summaries if r["D"] == d)
        assert sorted(int(r["seed"]) for r in g) == list(range(5))
        assert sorted(int(r["seed"]) for r in delta) == list(range(5))
        assert all(r["status"] == "completed" for r in g)
        out = {}
        for col, stem in [("SNR(dB)", "snr_float64"), ("time_total_s", "time_total_s")]:
            values = [float(r[col]) for r in g]
            out[stem + "_mean"] = statistics.mean(values)
            out[stem + "_sd"] = statistics.stdev(values)
        out["paired_snr_difference_mean"] = statistics.mean(float(r["snr_difference_db"]) for r in delta)
        out["paired_snr_difference_sd"] = statistics.stdev(float(r["snr_difference_db"]) for r in delta)
        out["mean_paired_time_ratio_64_32"] = statistics.mean(float(r["time_ratio"]) for r in delta)
        out["paired_snr_positive_count"] = sum(float(r["snr_difference_db"]) > 0 for r in delta)
        for key, value in out.items():
            require_close(value, row[key], f"D={d} {key}")
        for r in g:
            matched = [t for t in pairs if t["D"] == d and t["seed"] == r["seed"] and t["method"] == "Copula-CODINE float64"]
            assert len(matched) == 1
            for key in ["SNR(dB)", "|r|", "MSE", "Amari", "time_total(s)", "time_total_s"]:
                require_close(r[key], matched[0][key], f"D={d} seed={r['seed']} {key}")
            a = next(t for t in delta if t["seed"] == r["seed"])
            require_close(r["SNR(dB)"], a["snr_float64_db"], "paired SNR")
            require_close(float(a["snr_float64_db"]) - float(a["snr_float32_published_db"]), a["snr_difference_db"], "paired difference")
            require_close(float(a["time_float64_s"]) / float(a["time_float32_published_s"]), a["time_ratio"], "paired time ratio")
        results.append(dict(D=int(d), n=5, **out))
    values = read("outputs/paired_comparison.csv")
    summary = read("outputs/summary_comparison.csv")
    run_rows = read("outputs/runs_codine64.csv")
    assert len(values) == 120 and len(run_rows) == 30 and len(summary) == 24
    assert all(r["status"] == "completed" and r["precision"] == "64" for r in run_rows)
    exp123 = []
    for exp, n in sorted({(r["experiment"], r["N"]) for r in values}, key=lambda t: tuple(map(int, t))):
        selected = [r for r in values if (r["experiment"], r["N"]) == (exp, n)]
        for method in sorted({r["method"] for r in selected}):
            group = [r for r in selected if r["method"] == method]
            assert sorted(int(r["seed"]) for r in group) == list(range(5))
            saved = next(r for r in summary if (r["experiment"], r["N"], r["method"]) == (exp, n, method))
            for key in ["SNR(dB)", "|r|", "MSE", "Amari", "time_total(s)"]:
                sequence = [float(r[key]) for r in group]
                require_close(statistics.mean(sequence), saved[key + "_mean"], f"{exp}/{n}/{method}/{key}/mean")
                require_close(statistics.stdev(sequence), saved[key + "_sd"], f"{exp}/{n}/{method}/{key}/sd")
        a = {r["seed"]: r for r in selected if r["method"] == "Copula-CODINE float64 (new)"}
        b = {r["seed"]: r for r in selected if r["method"] == "Copula-CODINE float32 (archive)"}
        exp123.append(dict(experiment=int(exp), N=int(n), n=5,
            mean_paired_time_ratio=statistics.mean(float(a[s]["time_total(s)"]) / float(b[s]["time_total(s)"]) for s in a),
            mean_snr_difference=statistics.mean(float(a[s]["SNR(dB)"]) - float(b[s]["SNR(dB)"]) for s in a)))
    output = dict(status="passed", exp123=exp123, table_S7=results,
        note="Sample SD; mean of per-seed time ratios; archived sessions differ; no training performed.")
    print(json.dumps(output, indent=2))
    return output

if __name__ == "__main__":
    main()
