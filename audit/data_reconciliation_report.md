# DR-AMDP saved-data reconciliation audit

## Verdict and scope

**Saved-data reconciliation: PASS.** All configuration, instance, sample-index, count, raw-row, summary, and slope checks passed at the recorded tolerance.

This verdict is intentionally narrow. It proves that the saved files are mutually consistent and that the saved samples are exactly reproducible from the recorded seeds and fixed instances. It does **not** prove that the specialized robust Bellman operator or the gains in `truth.json` solve the manuscript's mathematical problems; those require the independent oracle/analytic audits.

## Frozen revision, runtime, and tolerances

- Git revision at audit: `82849dece9326a8c58af0e46c25e12bfaa278c57`.
- Tracked production/config/results differences from that revision: `none`.
- Audit runtime: Python `3.11.15`, NumPy `1.26.4`, SciPy `1.11.4`, platform `macOS-26.6.2-arm64-arm-64bit`.
- Numeric comparison rule: `abs(actual-expected) <= 1e-12 + 1e-12 * max(abs(actual),abs(expected))`.
- Integer counts, index sets, strings, model maps, and RNG-reproduced counts were checked exactly.
- Recommended reproduction command (matches the recorded Python/NumPy/SciPy versions): `uv run --python 3.11 --with numpy==1.26.4 --with scipy==1.11.4 python audit/data_reconciliation.py`.

- `hard-instance` recorded runtime: Python `3.11.15`, NumPy `1.26.4`, SciPy `1.11.4`, platform `macOS-26.6.2-arm64-arm-64bit`.
- `large-scale` recorded runtime: Python `3.11.15`, NumPy `1.26.4`, SciPy `1.11.4`, platform `macOS-26.6.2-arm64-arm-64bit`.

Every relevant source, config, data file, and PNG hash is recorded in `data_reconciliation_manifest.csv`. Both result directories' six recorded production-source hashes match the current files and the current `HEAD` bytes.

## Configuration-derived cardinalities

| experiment | cases | unique n | trials | models | kernels expected/actual | raw expected/actual | summary expected/actual | slopes expected/actual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hard-instance | 3 | 20 | 30 | 8 | 1800/1800 | 14400/14400 | 480/480 | 24/24 |
| large-scale | 1 | 30 | 20 | 8 | 600/600 | 4800/4800 | 240/240 | 8/8 |

The actual JSON grids are already sorted and duplicate-free. Thus the specification counts are confirmed: hard-instance has 1,800 empirical kernels, 14,400 raw rows and 480 summary points; large-scale has 600 empirical kernels, 4,800 raw rows and 240 summary points.

### Stored model axis and independently derived radii

| experiment | model_index | model name from NPZ | derived radius by case |
|---|---:|---|---|
| hard-instance | 0 | `sa_kl` | p=0.1: 0.01; p=0.5: 0.01; p=0.9: 0.01 |
| hard-instance | 1 | `sa_fk` | p=0.1: 0.01; p=0.5: 0.01; p=0.9: 0.01 |
| hard-instance | 2 | `sa_tv` | p=0.1: 0.10000000000000001; p=0.5: 0.10000000000000001; p=0.9: 0.10000000000000001 |
| hard-instance | 3 | `sa_wasserstein` | p=0.1: 0.10000000000000001; p=0.5: 0.10000000000000001; p=0.9: 0.10000000000000001 |
| hard-instance | 4 | `s_kl` | p=0.1: 0.01; p=0.5: 0.01; p=0.9: 0.01 |
| hard-instance | 5 | `s_fk` | p=0.1: 0.01; p=0.5: 0.01; p=0.9: 0.01 |
| hard-instance | 6 | `s_tv` | p=0.1: 0.10000000000000001; p=0.5: 0.10000000000000001; p=0.9: 0.10000000000000001 |
| hard-instance | 7 | `s_wasserstein` | p=0.1: 0.10000000000000001; p=0.5: 0.10000000000000001; p=0.9: 0.10000000000000001 |
| large-scale | 0 | `sa_kl` | seed=20260828: 3.2748865441910323e-06 |
| large-scale | 1 | `sa_fk` | seed=20260828: 1.637437909666285e-06 |
| large-scale | 2 | `sa_tv` | seed=20260828: 0.10000000000000001 |
| large-scale | 3 | `sa_wasserstein` | seed=20260828: 0.10000000000000001 |
| large-scale | 4 | `s_kl` | seed=20260828: 1.0916288480636774e-07 |
| large-scale | 5 | `s_fk` | seed=20260828: 5.4581263655542831e-08 |
| large-scale | 6 | `s_tv` | seed=20260828: 0.10000000000000001 |
| large-scale | 7 | `s_wasserstein` | seed=20260828: 0.10000000000000001 |

## Fixed instances and samples

| experiment | P shape | R shape | P range | max row-sum error | R range | regenerated instance max diff | RNG count mismatched entries | duplicate sample keys | duplicate seeds |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| hard-instance | `(3, 2, 2, 2)` | `(3, 2, 2, 2)` | [0.099999999999999978, 0.90000000000000002] | 0 | [0, 1] | 0 | 0 | 0 | 0 |
| large-scale | `(1, 20, 30, 20)` | `(1, 20, 30, 20)` | [6.5497516386651399e-06, 0.41716263518202079] | 4.4408920985006262e-16 | [0, 1] | 0 | 0 | 0 | 0 |

`instance.npz` uses `(case,S,A,S)` and `samples.npz` uses `counts[sample_index,S,A,S]` plus `scaled_value[sample_index,model_index,S]`. The stored model-name axis—not alphabetical order—was used to resolve every model index. Each sample index has exactly eight raw rows, one for each unique stored model index/name.

For every saved sample, the audit independently derived its seed, replayed one multinomial draw per `(s,a)` row from the corresponding fixed `P`, and compared the complete count tensor exactly. It then formed `P_hat=counts/n`; all count rows sum exactly to `n`, all entries are nonnegative integers, and no nominal-zero entry was sampled. Exact replay also rules out copied hard-instance action rows and per-trial large-scale environment regeneration in these saved artifacts.

In 15 of the 1800 hard-instance samples, both actions happened to have identical complete count rows. These are not evidence of copying: every one also equals the independently replayed, sequential per-action multinomial output for its seed; all other samples have differing action counts.

## Raw metric reconciliation

| experiment | metric | maximum absolute difference | location | failing rows |
|---|---|---:|---|---:|
| hard-instance | `raw_error_recomputed` | 0 | `hard-instance:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| hard-instance | `raw_gain_vs_truth` | 0 | `hard-instance:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| hard-instance | `raw_radius_vs_config` | 0 | `hard-instance:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| hard-instance | `raw_gamma` | 0 | `hard-instance:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| hard-instance | `raw_estimate_min` | 0 | `hard-instance:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| hard-instance | `raw_estimate_max` | 0 | `hard-instance:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| hard-instance | `raw_average_residual_vs_truth` | 0 | `hard-instance:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| large-scale | `raw_error_recomputed` | 0 | `large-scale:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| large-scale | `raw_gain_vs_truth` | 0 | `large-scale:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| large-scale | `raw_radius_vs_config` | 0 | `large-scale:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| large-scale | `raw_gamma` | 0 | `large-scale:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| large-scale | `raw_estimate_min` | 0 | `large-scale:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| large-scale | `raw_estimate_max` | 0 | `large-scale:raw_csv_line=2,sample_index=0,model_index=0` | 0 |
| large-scale | `raw_average_residual_vs_truth` | 0 | `large-scale:raw_csv_line=2,sample_index=0,model_index=0` | 0 |

For every raw row, the recomputation was `max_s abs(scaled_value[s]-gain_saved)` after resolving both NPZ axes through the saved indices. `gamma` was independently checked as `1-n**(-1/2)` using the per-`(s,a)` count `n`; `total_samples=n*S*A`, radius, truth gain/residual, zero-entry count, estimate minimum/maximum, model metadata, case metadata, status, and residual threshold were also checked.

## Independent summaries and slopes

| experiment | metric | maximum absolute difference | location | failing cells |
|---|---|---:|---|---:|
| hard-instance | `summary_mean_recomputed` | 0 | `hard-instance:summary_csv_line=302,case=p=0.1,model=sa_kl,n=10` | 0 |
| hard-instance | `summary_sample_std_recomputed` | 0 | `hard-instance:summary_csv_line=302,case=p=0.1,model=sa_kl,n=10` | 0 |
| hard-instance | `slope_recomputed` | 1.1102230246251565e-16 | `hard-instance:slope_csv_line=11,case=p=0.1,model=s_wasserstein` | 0 |
| hard-instance | `intercept_recomputed` | 1.7763568394002505e-15 | `hard-instance:slope_csv_line=11,case=p=0.1,model=s_wasserstein` | 0 |
| hard-instance | `r_squared_recomputed` | 6.6613381477509392e-16 | `hard-instance:slope_csv_line=25,case=p=0.9,model=sa_wasserstein` | 0 |
| hard-instance | `epsilon_exponent_recomputed` | 4.4408920985006262e-16 | `hard-instance:slope_csv_line=17,case=p=0.1,model=sa_kl` | 0 |
| large-scale | `summary_mean_recomputed` | 0 | `large-scale:summary_csv_line=152,case=seed=20260828,model=sa_kl,n=100` | 0 |
| large-scale | `summary_sample_std_recomputed` | 0 | `large-scale:summary_csv_line=152,case=seed=20260828,model=sa_kl,n=100` | 0 |
| large-scale | `slope_recomputed` | 2.2204460492503131e-16 | `large-scale:slope_csv_line=8,case=seed=20260828,model=sa_tv` | 0 |
| large-scale | `intercept_recomputed` | 1.7763568394002505e-15 | `large-scale:slope_csv_line=8,case=seed=20260828,model=sa_tv` | 0 |
| large-scale | `r_squared_recomputed` | 7.7715611723760958e-16 | `large-scale:slope_csv_line=2,case=seed=20260828,model=s_fk` | 0 |
| large-scale | `epsilon_exponent_recomputed` | 8.8817841970012523e-16 | `large-scale:slope_csv_line=8,case=seed=20260828,model=sa_tv` | 0 |

The audit bypassed `results.py`. It first took the statewise maximum within each saved trial, then computed the trial mean and Bessel-corrected sample standard deviation (`ddof=1`). Log-log OLS was implemented directly from centered sums, using only actual grid points meeting `n >= fit_min_n`. No epsilon was added and all fitted means were positive.

The hard-instance configured cutoff is 1,000, so the ten actual fitted points start at `n=1274`; the plot code nevertheless draws that fitted line over the full `n=10..100000` range. Therefore the segments at `n < 1000` are extrapolations, even though their numerical line parameters reconcile. Large-scale fits use all 30 points (`n >= 100`).

## Effect on existing figures

No saved raw error, mean/std point, or fitted slope/intercept/R-squared discrepancy was found, so this reconciliation identifies **no graph whose plotted source numbers require correction**. This does not validate the mathematical truth values used by those curves.

## Provenance and cache findings

- Confirmed: `truth.json` keys bind the complete `instance.npz` hash (therefore its saved P, R and case payload), solver settings, complete per-case model specs including radii/metric parameters, and the `robust_bellman.py` SHA-256. Those keys equal metadata, and all recorded production source hashes equal the current source bytes.
- Limitation: metadata records no Git revision. The current revision was frozen above, but the historical revision cannot be proven solely from the old metadata; source-byte equality is the stronger available content check here.
- Cache issue: the truth-cache key omits Python/NumPy/SciPy versions even though the solver uses NumPy and SciPy. A formal rerun under different numerical-library versions can therefore reuse an old truth cache when source/spec/instance/solver fields are unchanged. Dependency versions are recorded in metadata but are not cache-invalidating inputs.
- Lineage limitation: metadata stores `instance.npz` and source hashes but not hashes for `truth.json`, `samples.npz`, raw/summary/slope CSVs, or PNGs. The accompanying manifest freezes their current bytes; it cannot retrospectively prove when those bytes were created.
- Consequently, README labels such as `dea267a`, `schema_version=2`, and `validated_specialized_bellman_operator` are descriptive claims, not standalone provenance evidence. The content/hash/data checks above are the evidence used by this audit.

## Safety check before any rerun

Static inspection of `run.py` (no formal experiment was launched by this audit) confirms:

- `--smoke` applies the reduced smoke overrides and writes only inside a fresh OS temporary directory, which is removed on return; its `--output` argument is not used in smoke mode (`run.py:286-296`).
- Without `--smoke`, the default target is `results/<config.name>` (`run.py:323-330`). A successful formal run stages new output and then replaces any existing complete result directory (`run.py:297-318`). Therefore a default formal command must not be used as an audit probe. An explicit new, non-existing `--output` is the safe formal-run option when a full rerun is actually authorized.

## Evidence files

- `audit/data_reconciliation_manifest.csv`
- `audit/data_reconciliation_samples.csv`
- `audit/data_reconciliation_raw_rows.csv`
- `audit/data_reconciliation_groups.csv`
- `audit/data_reconciliation_slopes.csv`
- `audit/data_reconciliation_issues.csv`
- `audit/data_reconciliation_report.md`

`data_reconciliation_samples.csv` has one record for every empirical kernel; `data_reconciliation_raw_rows.csv` has one record for every raw model row and gives its original CSV line, NPZ indices, numerical differences, and affected graph; the group and slope files likewise contain every saved aggregation cell/curve. Empty error output (header only) means no failing reconciliation check.
