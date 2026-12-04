# Data accompanying the revised manuscript

These CSV files provide the records used in the manuscript tables and supplementary analyses, together with the Exp. 6 separator-variation diagnostic reported in Section 3.12 and Supplementary Section S7.3. The recovery exports preserve existing experimental records. The additional stationarity file contains measurements from instrumented replays of the 25 published Exp. 6 runs, as described below. Each run is identified by its method, seed and experimental condition.

## Files and manuscript locations

| File | Rows | Manuscript location | Contents |
|---|---:|---|---|
| `baseline_exp1.csv` | 45 | 8 | Original comparison methods in Exp. 1, including Copula-CODINE and Keziou. |
| `exp2_dependent_runs.csv` | 45 | 9 | Baseline methods in Exp. 2, including the retained 800-update DV-ICA runs, with individual-source metrics and recorded configurations. |
| `baseline_exp3.csv` | 40 | 10 | Copula-CODINE and Keziou metrics; total and core times are joined from the synchronized resource measurements by method, sample size and seed. |
| `baseline_exp4.csv` | 50 | 12 | Copula-CODINE and Keziou at each dependence level in Exp. 4. |
| `exp5_run_metrics.csv` | 120 | 13, 14; Supplementary Table S22 | Copula-CODINE and Keziou for every copula family, marginal profile and seed. |
| `exp5_source_metrics.csv` | 240 | 13, 14 | Individual-source metrics underlying the Exp. 5 run records. |
| `exp5_paired_snr_runs.csv` | 60 | 14, Keziou columns | Original Copula-CODINE minus Keziou paired records, preserved unchanged. |
| `exp5_paired_snr_summary.csv` | 12 | 14, Keziou columns | Original Keziou-only paired summaries; values retained in the expanded table. |
| `exp5_paired_comparisons_runs.csv` | 120 | 14 | Copula-CODINE minus Keziou or known-parameter CCCA, matched by copula family, marginal profile and seed. |
| `exp5_paired_comparisons_summary.csv` | 24 | 14 | Mean and sample SD of the five paired differences, with positive, negative and zero counts for each comparator and condition. |
| `per_source_metrics.csv` | 740 | 9; historical source records | For Table 9, select experiment_folder = 2. Other experiment folders are retained historical records; use exp5_source_metrics.csv for current Exp. 5 results. |
| `new_methods_exp1.csv` | 15 | 8 | CCCA with the independence target, ECOPICA and CorInfoMax. |
| `new_methods_exp2.csv` | 15 | 9, 16 | CCCA with the prescribed target parameter, ECOPICA and CorInfoMax; includes raw and aligned copula metrics. |
| `new_methods_exp3.csv` | 20 | 10 | CCCA with the known target parameter at each sample size. |
| `new_methods_exp4.csv` | 25 | 12 | CCCA with the known target parameter at each dependence level. |
| `new_methods_exp5.csv` | 60 | 13, 14; Supplementary Table S22 | CCCA with the prescribed target parameter. |
| `exp6_codine_runs.csv` | 25 | 15 | Copula-CODINE at all reported dimensions, including individual-source metrics and retained-checkpoint identifiers. |
| `stationarity_summary.csv` | 25 | Section 3.12; Supplementary Section S7.3 | Instrumented replay checks, separator changes and gradient norms for the same 25 Copula-CODINE runs. Reported in Section 3.12 and Supplementary Section S7.3. |
| `exp6_d2_ccca_runs.csv` | 5 | 15 | CCCA float64 at D = 2: run-level recovery metrics, total runtime, individual-source metrics and stopping diagnostics; empirical source dependence from the paired dataset. |
| `exp6_d3_ccca_runs.csv` | 5 | 15 | Local CCCA float64 extension at D = 3: run-level and individual-source recovery metrics, runtime, stopping diagnostics and source-record hashes. |
| `copula_assessment_baseline.csv` | 55 | 16 | Original comparison methods and the two reference controls, evaluated with unsmoothed ranks. |
| `equal_time_budget.csv` | 60 | 11 | Run-level SNR observations at the recorded training-time budgets; includes the final and last-iterate distinctions. |
| `scaling_runs.csv` | 100 | Figure 3; Supplementary Table S20 | Successful, failed and skipped scaling runs, with timing and tensor-allocation measurements where recorded. |
| `failure_run_records.csv` | 380 | 18 | Run-level SNRs for the method groups counted in the failure table, including CCCA at D = 2 and D = 3, with strict threshold flags. |
| `failure_counts.csv` | 17 | 18 | Counts below each threshold and the corresponding numbers of available runs. |
| `five_start_summary.csv` | 85 | Supplementary Section S7 | Case-level single-start, blind-selection and source-informed ceiling results, times, mixed/all-failed indicators and rank correlations. |
| `exp5_profile_summary.csv` | 48 | Supplementary Table S22 | Run counts, mean SNR and sample SD by family, profile and method; family = all pools the three families within a profile. |
| equal_time_budget_ccca_float32.csv | 15 | 11 | CCCA float32 SNR at the same training-time budgets, for N = 2000, 4000 and 7000 and seeds 0-4. |
| scaling_runs_ccca_float32.csv | 25 | Figure 3; Supplementary Table S20 | CCCA float32 scaling records, with measured times, allocation and status. |
| exp6_ccca_float32_same_session.csv | 10 | 15 | CCCA float32 recovery and total-call times from the retained same-session comparisons at D = 2 and 3. |
| exp6_codine_float32_same_session.csv | 10 | 15 | Corresponding Copula-CODINE float32 measurements at D = 2 and 3; substitute these metrics and times for Table 15. |

The original exp6_d2_ccca_runs.csv and exp6_d3_ccca_runs.csv contain five runs each and reproduce the CCCA float64 rows of Table 15. They retain SNR, correlation, MSE, Amari and runtime, together with each source's variance, MSE, absolute correlation, SNR and least-squares coefficient. Stopping diagnostics, evaluator versions and source filenames identify the corresponding records. The D = 3 export comes from the five archived per-seed result records; it also includes the SHA-256 hash of each source record. Its mean SNR and runtime are 22.08 +/- 3.27 dB and 3579.28 +/- 556.58 s. Empirical source dependence agrees with the paired records in `exp6_codine_runs.csv`, which supplies the original Copula-CODINE dimensional records. Historical Copula-CODINE summary fields embedded in the CCCA records are excluded.

For Table 15, combine exp6_codine_runs.csv, exp6_d2_ccca_runs.csv, exp6_d3_ccca_runs.csv and exp6_ccca_float32_same_session.csv. Label the two original CCCA files as CCCA float64 and map their time_total column to time_total(s). For Copula-CODINE at D = 2 and 3, replace SNR(dB), |r|, MSE, Amari and time_total(s) by the matching D/seed rows of exp6_codine_float32_same_session.csv; do not append these ten rows as additional independent runs. Keep the original Copula-CODINE rows at D = 5, 8 and 10. Group the resulting 45 method runs by dimension and method, using arithmetic means and sample SDs.

The two same-session exports use seed, D, N and Method as identifiers; SNR(dB), |r|, MSE and Amari as recovery measures; time_total(s) and time_core(s) as distinct timing fields in seconds; and updates and stop_reason as stopping diagnostics. source_file, source_tag and selected_output identify the retained task-A records in the repository fairness campaign. These CSVs preserve the primary output and retained timing for each method/condition/seed; no training was repeated for this export.


## Exp. 6 separator-variation diagnostic

`stationarity_summary.csv` contains 25 rows, identified by `D` (2, 3, 5, 8 or 10) and `seed` (0 through 4), for Exp. 6 with the Gumbel copula, N = 20000 and 1000 separator updates. Reported in Section 3.12 and Supplementary Section S7.3.

- `SNR_replay` and `SNR_published`: retained-output SNRs in dB; `SNR_abs_diff`: their absolute difference. The maximum difference is 3.6e-15 dB after rounding.
- `selected_update`: update of the retained checkpoint, which need not be the final iterate.
- `relchg_eval_t`: `||B_eval(t) - B_eval(t-100)||_F / ||B_eval(t)||_F`, for t = 100, 200, ..., 1000, with `B_eval(0) = I`. The evaluation separator is the row-normalized moving average.
- `gradnorm_mean_t`: mean separator-gradient norm after exponential averaging and before clipping over updates t-99 through t. It is not a stationarity residual for the exact population criterion.
- `relchg_raw_per_update_last100`: mean of `||B_raw(t) - B_raw(t-1)||_F / ||B_raw(t)||_F` over updates 901 through 1000.
- `elapsed_s`: duration of the instrumented replay in seconds; it must not replace the published training-time measurements.

## Method identifiers and experimental scope

`ccca_known` denotes CCCA supplied with the prescribed target parameter; its Exp. 1 target is independence. `ecopica` and `corinfomax` are the independence and bounded-domain controls reported in Exps. 1 and 2; their Exp. 2 outputs also contribute to Table 16.

In historical files, `Standard DV` is displayed as DV-ICA, `DDICA` as DDICA-linear, and the Keziou labels refer to the corresponding prescribed target. In the equal-time and scaling files, `codine`, `ccca_known`, `keziou32` and `keziou64` identify Copula-CODINE, known-parameter CCCA, Keziou float32 and Keziou float64, respectively. The true-source and permuted-source entries in the copula-assessment file are reference controls, not separation methods.

## Recovery metrics and aggregation

The shared evaluator is `centered-reference-ls-v1`. It centers the sources, matches components by absolute correlation and fits each estimated component to the reference scale by least squares. Source-level correlation, MSE, source power and SNR are retained where available. Metrics are computed for each source before averaging across sources within a run.

Tables report the arithmetic mean of run-level values and the sample standard deviation (`ddof=1`). Group by method for Tables 8 and 9; by sample size and method for Table 10; by dependence level and method for Table 12; by copula family and method, then by method alone, for Table 13; and by dimension and method for Table 15. Combine the matching baseline and new-method files. Use the `SNR(dB)`, `|r|`, `MSE`, `Amari` and `time_total(s)` columns where present; the Exp. 5 equivalents are `SNR_dB`, `abs_r`, `MSE`, `Amari` and `time_total_s`. The original CCCA float64 dimensional exports use `time_total`; the new same-session exports use `time_total(s)`.

For Exp. 5, do not average profile standard deviations. Compute each family SD from its individual runs and the overall SD from all runs of that method. The profile-summary file similarly uses individual runs for the pooled-family rows. The paired-difference summaries use the differences for matching family, profile and seed keys.

For the expanded Table 14, use `exp5_paired_comparisons_runs.csv` and `exp5_paired_comparisons_summary.csv`. The `comparator` field is `keziou` or `ccca_known`; each paired difference is `codine_SNR_dB - comparator_SNR_dB`. Both comparisons use the same 60 Copula-CODINE runs from `exp5_run_metrics.csv`. The Keziou scores come from that file, and the CCCA scores come from the 60 rows of `new_methods_exp5.csv`. CCCA uses float64 and the prescribed target parameter. All source records have N = 4000 and D = 2; each family/profile/comparator group contains seeds 0 through 4 exactly once. The recorded CCCA pairing checks have status `ok`. These are 180 distinct method runs underlying 120 differences and 24 summaries; Copula-CODINE is reused as the reference in both comparisons.

Calculate the sample SD from the five paired differences (`ddof=1`), rather than from the two methods' marginal SDs. Positive counts use the strict condition `delta_SNR_dB > 0`. Copula-CODINE has 45/60 positive pairs and 9/12 positive condition means against Keziou, compared with 37/60 and 8/12 against CCCA. Neither comparison contains a zero difference. The original `exp5_paired_snr_*.csv` files remain the Keziou-only export. No additional training or recalculation of individual recovery scores was performed.

For Table 16, multiply `copula_ISE` or `DC_aligned` by 10,000 before aggregation, then average `kendall_tau` or `tau_aligned`, and `abs_tau_error`. Raw copula discrepancies and raw Kendall coefficients are separate columns. The error column is the mean of the individual absolute errors, not the absolute error of the mean coefficient.

## Timing, scaling and failure counts

Tables 8 and 9 use `time_total(s)` for every method. Table 10 uses the synchronized total-call timings included in baseline_exp3.csv. Core time is retained only as a separate measurement and must not be substituted for total-call time. The equal-time comparison uses the training-time clock described in Section 3.5, which excludes diagnostic evaluation. These clocks have different boundaries.

To reproduce Table 11, concatenate equal_time_budget.csv and equal_time_budget_ccca_float32.csv (75 runs in total), then group by `N` and `method`, then average `snr@2s`, `snr@10s`, `snr@30s` and `snr@120s`. Each field records the last iterate available at that budget; a completed run carries its last iterate forward. The published Copula-CODINE retained checkpoint is a separate result.

For Figure 3 and Supplementary Table S20, concatenate scaling_runs.csv and scaling_runs_ccca_float32.csv (125 records in total), then group by `N` and `method`. Compute mean and sample SD of `time_train` over records with `status = ok`; take the maximum recorded `peak_gpu_gb`, including a failed attempt where measured. Allocation is in decimal GB and is not a measurement of dedicated GPU residency. Keep observed failures and skipped runs distinct. Blank measurements are not imputed. The additional method identifier ccca32 denotes CCCA float32. To reproduce the existing repository CSV exports byte for byte with pandas, read scaling_runs.csv with the default float parser and scaling_runs_ccca_float32.csv with float_precision='round_trip'; this preserves the parsing convention of the archived combined input without altering either CSV.

For Table 18, group failure_run_records.csv by experiment and method. Count strict SNR values below 25 dB and below 20 dB; the denominator is the number of reported runs in that group. CCCA uses the known target parameter. Exp. 6 pools all five reported dimensions for Copula-CODINE and the five runs at each of D = 2 and D = 3 for CCCA. The CCCA counts are 8/10 below 25 dB and 2/10 below 20 dB. An absent method/experiment is not a zero-failure result.

In five_start_summary.csv, `single` is the actual start-0 score; `multi5` is the score chosen by the blind MMD rule; and `oracle5` is the best reference SNR, shown only as a source-informed ceiling. `published` and `single_gap` distinguish the original retained score from the new start-0 execution. `mixed` and `all_failed` describe the five starts relative to the stated threshold. `rho_above25` is the within-case rank correlation restricted to starts at or above that threshold; it differs from the all-start correlation `spearman5`.

## Recorded provenance and missing fields

The original-method CSVs retain their recorded evaluator, configuration and checkpoint identifiers where available. The Exp. 5 source and run files contain scores from retained outputs under the corrected evaluator; their execution times belong to the corresponding training runs. The filtered new-method files preserve their recorded source metrics, timing boundaries and numerical settings.

Historical immutable implementation identifiers that are absent from the records are not recorded. Blank numeric fields mean that the measurement is not recorded or is inapplicable under the stated status; they do not mean zero. In scaling runs, the status and error fields distinguish an observed failure from a run that was not attempted.


## DV-ICA outputs shared by Exps. 2 and 7

The DV-ICA rows in `exp2_dependent_runs.csv`, `copula_assessment_baseline.csv` and the Exp. 2 subset of `per_source_metrics.csv` use the same five final outputs after 800 updates. Their source records are `experience_2/outputs/dvica_800/dvica_800_seed0.json` through `dvica_800_seed4.json` and the corresponding NPZ files. Recovery metrics and rank-based copula diagnostics were checked against those arrays. The recorded configuration uses PyTorch seed 42, one critic update per separator update and a learning-rate reduction at step 600.

The resulting mean SNR is 23.72 +/- 1.09 dB and total-call time is 10.17 +/- 2.44 s. For Table 16, the same outputs give 10000 * copula_ISE = 7.649 +/- 0.368, Kendall tau = 0.0221 +/- 0.0042 and mean absolute Kendall error = 0.1779 +/- 0.0042. The source-level case identifiers are `dvica_800_seed0` through `dvica_800_seed4`. The former 8000-update records are not used in the current Exp. 2 or Exp. 7 exports.

## ECOPICA search and timing records

The exact `exact-rank-interval-v1` search replaces the earlier grid-plus-Brent angular optimizer while preserving the criterion and symmetric whitening. The `meta.optimizer` column identifies this search; `meta.grid_points` is blank because the interval search does not use an angular grid. Section 3.1 summarizes the implementation; the search details and validity conditions are retained here.

ECOPICA minimizes `sqrt(max(a, 0) / b)`, where `a` measures the empirical-copula discrepancy from independence and `b` is its comonotone normalization. The criterion is averaged over contiguous batches after symmetric whitening. In two dimensions, the separator is parameterized by a rotation angle, and all rank-change angles on `[0, pi/2)` are enumerated across the batches. Each intervening interval is evaluated at its midpoint, and the minimizing midpoint is retained; ties within `1e-12` are resolved by the smallest angle. Kernel sums are updated incrementally, recomputed every 512 crossings, and checked at the retained angle with the original criterion evaluator. At an isolated crossing, ordinal ranks agree with an adjacent interval. All crossings are isolated in the ten reported runs, so this search covers the global minimum of the implemented criterion, subject to floating-point precision. Input ties or coincident crossings requiring separate treatment raise an error. The search replaces the published grasshopper optimizer and uses no reference sources; minimizing the criterion does not guarantee optimal source recovery.

The ECOPICA rows in `new_methods_exp1.csv` and `new_methods_exp2.csv` use the timing records in `checks_R2/ecopica_timing/outputs/exp1/ecopica/` and `exp2/ecopica/` from the `applied_soft_computing` project. Each measurement uses a fresh CPU process with six threads. An untimed call on dummy data completes imports and Numba compilation before the measured method call; no new JIT specialization occurs during that call. The supplied times are 0.4542 +/- 0.0099 s in Exp. 1 and 0.4470 +/- 0.0043 s in Exp. 2, matching Tables 8 and 9. The recorded core times and host-memory peaks come from the same timing campaign.

For all ten runs, the source, observation, mixing, separator and recovered-output arrays are bitwise identical to those in the original `A1/outputs/ecopica_exact_v1/` records. Recovery and copula metrics are unchanged: SNR remains 37.07 +/- 5.70 dB in Exp. 1 and 17.92 +/- 0.82 dB in Exp. 2. The earlier times of 2.18 and 2.23 s included compilation and are not used in the current tables or CSV exports.

Table 16 combines 45 baseline outputs with 15 added-method outputs (known-parameter CCCA, ECOPICA and CorInfoMax), giving 60 outputs from twelve methods. The two five-seed reference-control groups are separate.

## CorInfoMax implementation details

The authors' public "Online CorInfoMax Setup 1", originally defined for five sources and ten mixtures, is adapted to two sources and two mixtures with standardized inputs. The 125 passes through the observations yield 500,000 synaptic updates at `N = 4000`, matching the update count of the original single pass over 500,000 observations, but not its data exposure. Samples retain their original order, and the learned linear transformation is applied to the standardized, unclipped observations. The bounded antisparse source assumption is violated by the unbounded benchmark marginals, so CorInfoMax serves as a control. Neither ECOPICA nor CorInfoMax receives the prescribed copula family or its parameter. Numerical settings are listed in Table 5 of the main article.

## Historical timing records for response R3.2

The `timing_history/` directory contains byte-for-byte copies of the two
historical Exp. 5 CSVs cited in the response letter:

| Packaged file | Original project path | Total rows | Copula-CODINE BSS rows | Mean total-call time (s) |
| --- | --- | ---: | ---: | ---: |
| `timing_history/exp5_original_runs.csv` | `experience_6/outputs/exp6_multi_copula_runs.csv` | 180 | 60 | 31.95540576333151 |
| `timing_history/exp5_rerun_20260917.csv` | `audit_metrics/revision_20260917/experience_6/outputs/exp6_multi_copula_runs.csv` | 120 | 60 | 26.2052236350098 |

Select `Method = Copula-CODINE BSS` and average `time_total(s)` to recover
31.96 s and 26.21 s after rounding. Match the records by
`source_copula_family`, `source_profile` and `seed`.
`timing_history/exp5_paired_timing.csv` gives those 60 matched timing records;
`timing_history/manifest.json` records original paths, file hashes and counts.
Timing starts before whitening and ends when training returns, before final
common evaluation. The measurements belong to different execution sessions;
their difference is not an algorithmic speedup. These files preserve the
historical records and must not replace the current recovery/comparator
exports listed above. The timing and evaluator history is explained in
Supplementary Sections S3.1--S3.3. No new training was performed to prepare
these copies or the paired timing table.
