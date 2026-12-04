# Copula-CODINE BSS

Code, archived measurements and analysis for **Copula-CODINE for Blind Source Separation with Prescribed Dependence**, by **Soukaina Elharouri and Abdelghani Ghazdali**, *Applied Soft Computing, under revision* (2026), manuscript ASOC-D-26-12196, revision R2.

Copula-CODINE BSS estimates a linear separator using samples from a prescribed target copula, a neural density-ratio critic and smoothed marginal transforms. This release provides the implemented solver, experiment protocols, comparator implementations where redistribution is supported, and numerical records behind the article and supplement. See [CITATION.cff](CITATION.cff) for citation metadata; the repository URL and DOI are intentionally unset.

## Installation

The recorded training environment is Windows, Python 3.10, PyTorch 2.5.1+cu118 and CUDA 11.8 on an NVIDIA GeForce RTX 2060 with 6 GiB of device memory. Install into a separate environment from the repository root:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

The pinned dependencies are torch 2.5.1+cu118, numpy 1.23.5, scipy 1.14.1, scikit-learn 1.6.1, pandas 2.2.3, matplotlib 3.10.1, numba 0.62.1, psutil 5.9.8, tqdm 4.62.3, mpmath 1.3.0 and sympy 1.13.1. The PyTorch CUDA wheel index is specified in [requirements.txt](requirements.txt). Use the environment's Python for the commands below.

CSV aggregation and figure generation run on the CPU and do not train models. Training replay requires the recorded CUDA environment. The smoke command uses Windows power-management functions, requires AC power and holds a system-awake request during its single training run. Exact numerical agreement across different hardware or library versions has not been established.

## Layout

| Directory or file | Contents |
|---|---|
| src/ | Solver, target-copula samplers, shared evaluation and experiment utilities |
| comparators/ | Included local comparator implementations and provenance notices |
| experiments/ | Exp. 0–8 scripts and additional comparison, precision, scaling, fairness and stationarity campaigns |
| experiments/codine64/ | Float64 solver, campaign scripts, paired precision records and a CSV-only verifier |
| analysis/reproduce_results.py | Common entry point for the result catalogue below |
| analysis/inputs/ | Compact numeric inputs for figures and recorded profiling results; provenance.json identifies their sources |
| analysis/reference_tables/ | Individual archived table snippets for comparison, including descriptive and analytical tables |
| analysis/result_catalog.json | Result numbers and labels checked against the compiled R2 article and supplement |
| artifacts/ | Selected experiment measurements and checkpoint diagnostics |
| data/ | Shared supplementary data: existing CSVs preserved byte for byte, four additional float32 CSVs and updated documentation |
| repo_bootstrap.py | Relative-path and legacy-module compatibility |
| smoke_test.py | The two release smoke checks |

## Data and aggregation

[data/README.md](data/README.md) describes the run-level columns, method identifiers, metrics, failure thresholds and timing conventions. The shared evaluator centers sources, matches components by absolute correlation and fits estimates to the reference scale. Summaries use arithmetic means and sample standard deviations across runs; paired contrasts use matched seeds.

The existing CSVs in the original data package are preserved byte for byte. Some historical source identifiers in its metadata describe the archived experiment layout. The commands below resolve the release layout and do not treat those identifiers as executable paths.

The float32 records used by Tables 11 and 15, Figure 3 and Table S20 are included in data/. Table 11 combines equal_time_budget.csv with equal_time_budget_ccca_float32.csv (15 additional runs). Figure 3 and Table S20 combine scaling_runs.csv with scaling_runs_ccca_float32.csv (25 additional records). For Table 15, exp6_ccca_float32_same_session.csv adds ten CCCA runs; exp6_codine_float32_same_session.csv supplies the ten corresponding Copula-CODINE measurements at D = 2 and 3, replacing those metrics and timings in exp6_codine_runs.csv for this table only. The original exp6_d2_ccca_runs.csv and exp6_d3_ccca_runs.csv supply the CCCA float64 rows. The shared data README specifies the grouping and column conventions. Same-session measurements must not be pooled with the budget-extension study. Table S6 retains the article's float64 total-call timings and the dedicated float32 precision timings.

The compact Figure 7, Figure 8 and Figure S1 inputs contain separator singular values, residual grids and rolling changes extracted from archived outputs. Figure S1 uses every update from 100 through 1000, and its values at multiples of 100 were checked against data/stationarity_summary.csv. These inputs allow plotting without the large binary archives. Plotting the saved JADE residual grid does not run JADE.

## Reproduce the reported summaries and figures

Run commands from the repository root. Outputs go to results/; an alternative can be supplied with --out. Generate the entire catalogue without training:

    python -B analysis/reproduce_results.py all --out results

Result numbers below follow the compiled R2 documents: main Tables 1–18 and Figures 1–8; Supplementary Tables S1–S22 and Figure S1.

For Tables 1–6, the output is the archived analytical or protocol table, not a numerical recomputation or proof. For the methodological comparison, the exported Table 2 contains only the methods implemented in this repository. Every table command also copies its individual reference snippet. These snippets retain manuscript macros and are comparison references, not standalone LaTeX documents. Numeric tables produce unrounded CSVs; round only for comparison with the article. Recorded validation/profiling tables export their archived measurements rather than repeat the original profiling or validation campaign. Figures are replotted from the recorded values; their layout is not a pixel-identical copy of the submission PDF.

| Result | Command | Expected output in results/ |
|---|---|---|
| Table 1: Arithmetic work and workspace (analytical specification) | python -B analysis/reproduce_results.py T1 | T1_reference.tex (specification export) |
| Table 2: Methodological comparison (descriptive specification) | python -B analysis/reproduce_results.py T2 | T2_reference.tex (specification export) |
| Table 3: Experimental design (protocol specification) | python -B analysis/reproduce_results.py T3 | T3_reference.tex (specification export) |
| Table 4: Marginal distributions (source specification) | python -B analysis/reproduce_results.py T4 | T4_reference.tex (specification export) |
| Table 5: Comparator hyperparameters (protocol specification) | python -B analysis/reproduce_results.py T5 | T5_reference.tex (specification export) |
| Table 6: Copula-CODINE training settings (protocol specification) | python -B analysis/reproduce_results.py T6 | T6_reference.tex (specification export) |
| Table 7: Finite-difference gradient checks | python -B analysis/reproduce_results.py T7 | T7_summary.csv |
| Table 8: Independent sources: five-run recovery summaries | python -B analysis/reproduce_results.py T8 | T8_summary.csv |
| Table 9: Dependent FGM sources: five-run recovery summaries | python -B analysis/reproduce_results.py T9 | T9_summary.csv; Copula-CODINE: 38.37 dB, 0.999564, MSE 8.72e-4 |
| Figure 1: Total-call time and peak tensor memory | python -B analysis/reproduce_results.py F1 | F1.pdf and F1.png |
| Table 10: Sample-size recovery study | python -B analysis/reproduce_results.py T10 | T10_summary.csv |
| Figure 2: Anytime SNR curves and interquartile bands | python -B analysis/reproduce_results.py F2 | F2.pdf and F2.png |
| Table 11: Five methods at common training-time budgets | python -B analysis/reproduce_results.py T11 | T11_summary.csv; 15 method/sample-size groups |
| Figure 3: Scaling to N = 50000; recorded failures | python -B analysis/reproduce_results.py F3 | F3.pdf and F3.png |
| Table 12: FGM dependence sensitivity | python -B analysis/reproduce_results.py T12 | T12_summary.csv |
| Figure 4: Recovery versus FGM dependence | python -B analysis/reproduce_results.py F4 | F4.pdf and F4.png |
| Table 13: Copula-family recovery, including pooled summaries | python -B analysis/reproduce_results.py T13 | T13_overall.csv, T13_summary.csv |
| Table 14: Paired SNR differences and positive counts | python -B analysis/reproduce_results.py T14 | T14_summary.csv |
| Figure 5: Recovery by copula family and marginal profile | python -B analysis/reproduce_results.py F5 | F5.pdf and F5.png |
| Table 15: Gumbel dimensional study; both CCCA precisions | python -B analysis/reproduce_results.py T15 | T15_summary.csv |
| Figure 6: Recovery and memory versus dimension | python -B analysis/reproduce_results.py F6 | F6.pdf and F6.png |
| Figure 7: D = 8 checkpoint diagnostics and separator spectrum | python -B analysis/reproduce_results.py F7 | F7.pdf and F7.png |
| Table 16: Unsmoothed-rank copula assessment | python -B analysis/reproduce_results.py T16 | T16_summary.csv |
| Figure 8: Archived empirical-copula residual grids | python -B analysis/reproduce_results.py F8 | F8.pdf and F8.png |
| Table 17: Bandwidth and batch-size sensitivity | python -B analysis/reproduce_results.py T17 | T17_bandwidth.csv, T17_batch_size.csv |
| Table 18: Counts below the descriptive SNR thresholds | python -B analysis/reproduce_results.py T18 | T18_summary.csv |
| Table S1: Per-seed Amari scores | python -B analysis/reproduce_results.py TS1 | TS1_per_seed.csv, TS1_summary.csv |
| Table S2: Per-seed reference-scale MSE | python -B analysis/reproduce_results.py TS2 | TS2_per_seed.csv, TS2_summary.csv |
| Table S3: Training updates and row visits | python -B analysis/reproduce_results.py TS3 | TS3_summary.csv |
| Table S4: Total-call, optimization-loop and outside-loop time | python -B analysis/reproduce_results.py TS4 | TS4_summary.csv |
| Table S5: Tensor, allocator, process and host memory | python -B analysis/reproduce_results.py TS5 | TS5_summary.csv |
| Table S6: Keziou precision comparison | python -B analysis/reproduce_results.py TS6 | TS6_paired_max_difference.csv, TS6_summary.csv |
| Table S7: Copula-CODINE float64 precision control | python -B analysis/reproduce_results.py TS7 | TS7_paired.csv, TS7_summary.csv |
| Table S8: Bivariate CCCA precision control | python -B analysis/reproduce_results.py TS8 | TS8_stopping.csv, TS8_summary.csv |
| Table S9: Exp. 6 CCCA precision control | python -B analysis/reproduce_results.py TS9 | TS9_stopping.csv, TS9_summary.csv |
| Table S10: CCCA update-budget study | python -B analysis/reproduce_results.py TS10 | TS10_summary.csv |
| Table S11: Recorded three-source Gumbel density checks | python -B analysis/reproduce_results.py TS11 | TS11_density_validation.json |
| Table S12: Same-session timing ratios and memory | python -B analysis/reproduce_results.py TS12 | TS12_memory.csv, TS12_timing.csv |
| Table S13: Same-session paired recovery contrasts | python -B analysis/reproduce_results.py TS13 | TS13_contrasts.csv, TS13_per_seed.csv |
| Table S14: CCCA: 500 versus 1000 updates | python -B analysis/reproduce_results.py TS14 | TS14_summary.csv, TS14_timing.csv |
| Table S15: Recorded blocking cProfile breakdown | python -B analysis/reproduce_results.py TS15 | TS15_summary.csv |
| Table S16: Analytical and instrumented FLOPs | python -B analysis/reproduce_results.py TS16 | TS16_summary.csv |
| Table S17: Recorded operator timings | python -B analysis/reproduce_results.py TS17 | TS17_summary.csv |
| Table S18: Comparator arithmetic and transcendental counts | python -B analysis/reproduce_results.py TS18 | TS18_arithmetic.csv, TS18_transcendentals.csv |
| Table S19: Raw and aligned copula discrepancies per seed | python -B analysis/reproduce_results.py TS19 | TS19_per_seed.csv |
| Table S20: Extended scaling results and statuses | python -B analysis/reproduce_results.py TS20 | TS20_summary.csv |
| Table S21: Separator change: median, minimum and maximum | python -B analysis/reproduce_results.py TS21 | TS21_percent_summary.csv; percent changes for five dimensions |
| Figure S1: Rolling 100-update separator change for 25 runs | python -B analysis/reproduce_results.py FS1 | FS1.pdf and FS1.png |
| Table S22: Recovery by family and profile, including pooled runs | python -B analysis/reproduce_results.py TS22 | TS22_summary.csv |

The numerical exports include counts alongside means and sample SDs, where applicable. Allocation units are explicit in the column names: GiB uses 2^30 bytes and GB uses 10^9 bytes. Table S12 time ratios are CCCA divided by Copula-CODINE. Operator timings in Table S17 are profiler operator measurements; they are not isolated CUDA-kernel durations. Failed and skipped scaling runs retain different statuses and are not converted to zero-valued measurements.

## Release checks

The smoke command executes exactly one Exp. 6 training run (D = 2, seed 0), then checks the Table 9 row from data/:

    python -B smoke_test.py --report results/smoke_results.json

Expected retained-output SNR: **42.291226948399625 dB**, compared by exact equality. Expected Table 9 means after article rounding: **38.37 dB**, **0.999564**, **8.72e-4**. The release check passed in the environment above, with an SNR difference of zero. It does not execute a full campaign.

The float64 verifier reads the archived CSVs without training:

    python -B experiments/codine64/verify_results.py

Expected output: JSON with status equal to passed. It verifies the Exp. 1–3 summaries and the five paired seeds in each Exp. 6 dimension. The Table S7 float64 total-time means are 39.99 s at D = 2 and 49.23 s at D = 3. These precision comparisons include measurements from different sessions.

## Protocol and integrity

The fairness protocol's source identifiers use release-relative paths. The SHA-256 in experiments/exp6_fairness/protocol_frozen.sha256 matches the distributed protocol JSON. Its numerical settings are unchanged. File inventories refer to included release files, and their checksums are refreshed after packaging changes; they are not the historical hashes of the original development tree.

The float64 release checksum list is limited to its campaign code and generation/evaluation dependencies. Its manifest hashes and source checksums are checked by the campaign's integrity functions. No whole-project development inventory is distributed.

## Indicative durations

Aggregation and replotting usually take seconds to a few minutes and do not require a GPU. Training times depend on the specified clock, precision, dimension and diagnostic workload. Recorded examples on the RTX 2060 are:

- Copula-CODINE fixed-batch scaling: mean training time about 22–26 s per run from N = 7000 to 50000.
- Exp. 6 Copula-CODINE: mean total-call time about 31 s at D = 2, 39 s at D = 3, 54 s at D = 5, 76 s at D = 8 and 92 s at D = 10.
- Same-session CCCA float32: about 452 s at D = 2 and 582 s at D = 3 for the corresponding Table 15 profiles.
- Dense scaling runs may fail allocation or reach the recorded 900 s process limit. A skipped run has no measured runtime.

These are archived measurements, not timing guarantees. Instrumented runs can take longer, and their durations must not replace the article's training-time measurements.

## Not redistributed

- **CorInfoMax:** the original code has no licence permitting redistribution, so neither the original code nor our adaptation is included. Original code: [Biologically Plausible Correlative Information Maximization for Blind Source Separation](https://github.com/BariscanBozkurt/Biologically-Plausible-Correlative-Information-Maximization-for-Blind-Source-Separation). See [the local notice](comparators/corinfomax/README.md).
- **JADE:** our Python implementation is a translation of J.-F. Cardoso's MATLAB code, which has no licence permitting redistribution, so it is not included. J.-F. Cardoso and A. Souloumiac, "Blind beamforming for non-Gaussian signals", IEE Proceedings F, 140(6):362–370, 1993. https://doi.org/10.1049/ip-f-2.1993.0054 See [the local notice](comparators/jade/README.md).

Their saved measurements remain readable and aggregatable in data/. New separation runs for these two methods cannot be reproduced with this release alone.

Large binary output/input archives and full checkpoint histories are not bundled. The planned external archive has no release URL or DOI yet. Commands in the result catalogue use the distributed records and compact inputs, and do not need those archives. Historical full-training and precision-campaign scripts can require the omitted frozen input archives; do not infer that every historical campaign is runnable from this repository alone. The single authorized smoke replay reconstructs its data without those archives.

## License and third-party code

The authors' code is distributed under the [MIT License](LICENSE), copyright 2026 Soukaina Elharouri and Abdelghani Ghazdali. CODINE-derived components preserve the MIT notice of Nicola Novello (2025); see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and the [original CODINE repository](https://github.com/nuletizia/CODINE-copula-estimator).

The included CCCA and ECOPICA implementations are the project's documented equation-based reconstructions. The three-source CCCA implementation is a local extension. The older GPL CoS translation and author-code CCCA ports are excluded; consult the [CCCA](comparators/ccca/README.md) and [ECOPICA](comparators/ecopica/README.md) notices for the implementation distinctions. External Python packages retain their own licences and are installed as dependencies, not vendored.

RADICAL is included as Soukaina Elharouri's Python translation of the MATLAB RADICAL 1.2 code by Learned-Miller and Fisher. The authors describe the original code as public domain in their [JMLR article](https://jmlr.org/papers/v4/learned-miller03a.html), **4** (2003), 1271–1295. See the [RADICAL project page](https://people.cs.umass.edu/~elm/ICA/) and the [local notice](comparators/radical/README.md).
