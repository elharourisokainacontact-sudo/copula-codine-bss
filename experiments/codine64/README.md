# Copula-CODINE float64 precision controls

These files accompany *Copula-CODINE for Blind Source Separation with Prescribed Dependence*, Soukaina Elharouri and Abdelghani Ghazdali, Applied Soft Computing, under revision (ASOC-D-26-12196).

The archived control contains 30 float64 runs for Exps. 1--3 and ten for Exp. 6. Exp. 1 and Exp. 2 use N = 4000. Exp. 3 uses N = 1000, 2000, 5000 and 7000. Exp. 6 uses N = 20000, D = 2 and 3, Gumbel dependence with theta = 10/7, and seeds 0--4. Supplementary Table S7 reports the Exp. 6 control; the surrounding text describes Exps. 1--3.

## Verify the archived numbers without training

From the repository root:

    python -B experiments/codine64/verify_results.py

This checks 30 float64 records for Exps. 1--3, all 24 method/condition summaries, ten float64 Exp. 6 records, the paired differences, and the two Table S7 summaries. It only reads the CSVs and prints JSON; it does not start training or overwrite results.

| Dimension | Float64 SNR, mean and sample SD (dB) | Total-call time, mean and sample SD (s) |
|---|---:|---:|
| 2 | 37.38 +/- 11.90 | 39.99 +/- 0.77 |
| 3 | 28.13 +/- 2.32 | 49.23 +/- 0.53 |

Across the six conditions in Exps. 1--3, the mean paired float64/float32 runtime ratio ranges from 0.97 to 1.16. The Exp. 6 ratios are 1.31 and 1.26. These are means of per-seed ratios. Float32 reference times belong to an earlier session, so these comparisons do not isolate a causal effect of numerical precision on runtime.

## Files

| File | Records | Content |
|---|---:|---|
| outputs/paired_comparison.csv | 120 | Four method/precision series across thirty cases |
| outputs/runs_codine64.csv | 30 | Individual float64 results and numerical settings |
| outputs/summary_comparison.csv | 24 | Means and sample SDs by method and condition |
| exp6/outputs/runs_exp6_float64.csv | 10 | Individual float64 Exp. 6 results |
| exp6/outputs/paired_exp6.csv | 30 | Float64, archived float32 and archived CCCA records |
| exp6/outputs/paired_precision_deltas.csv | 10 | Per-seed SNR differences and time ratios |
| exp6/outputs/summary_exp6_float64.csv | 2 | Dimension-level summaries used in Table S7 |
| exp6/outputs/checkpoints_exp6.csv | 10 | Retained checkpoint and plateau diagnostics |

All eight CSVs are byte-for-byte copies of the supplied results. Missing historical observation-array comparisons remain blank; they are not replaced with zero. The repository's existing data/ CSVs are unchanged.

## Solver and campaign scripts

The numerical float64 solver is solver_float64.py. The original float32 reference solver is retained in source_snapshot/copula_codine_bss_demo.py. solver_float64.diff records the original precision changes; its line numbers predate the removal of comments. Critic weights are initially sampled in float32 and promoted to float64 before training, preserving the original random initialization.

run_case.py and run_campaign.py implement the Exp. 1--3 workers and serial orchestration. run_exp6_case.py and run_exp6.py implement the Exp. 6 workers and single-case controller. The exp6/ scripts retain the numerical checks, CSV/JSON exports and completion workflow. Internal Markdown report generation has been removed; archived internal reports and backups are not distributed.

Paths are resolved within this repository. The two campaign manifests retain the recorded configuration, seed rules, input hashes and pairing metadata. Their @repo/ path markers are expanded at load time. release_checksums.json protects the 32 campaign-code and generation/evaluation dependency files; the two Exp. 6 checksum files protect its campaign manifests and solver/controller files. These hashes validate the released copies, rather than the author's former filesystem. The float64 campaigns were not rerun during packaging. The root release smoke check runs one float32 Exp. 6 case.

Full campaign replay and comparisons against original output arrays require binary archives that are not bundled in this release. The campaign manifests retain configurations, input hashes and pairing metadata, but list only files included in the repository. Validation that requires unavailable original arrays stops with an explicit error; it is not reported as passed. No external download URL has been assigned to these archives. The standalone CSV verification command above needs none of these archives. The release smoke checks and the standalone float64 CSV verification passed; see the root README for their scope.

The required environment is Python 3.10 with the versions in the root requirements.txt, including PyTorch 2.5.1+cu118. The experiments used CUDA 11.8 and an RTX 2060 with 6 GiB; no CPU training substitution is made by the workers.

## Licence

The authors' code is covered by the root MIT licence. CODINE-derived modules retain the Nicola Novello 2025 MIT notice, with the full notice in THIRD_PARTY_LICENSES.md. The unrelated JADE routine in the copied solver modules is replaced with the same explicit unavailable-comparator stub used elsewhere in the repository, because our Python translation of J.-F. Cardoso's MATLAB code has no licence permitting redistribution. All other solver functions and classes, including the complete float64 training routine, were checked for AST identity against the supplied source.
