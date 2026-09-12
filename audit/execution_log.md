# Audit execution log

All commands below were run from `/Users/luchenyu/Project/Numerical Experiments` with
`/opt/miniconda3/envs/dr-amdp/bin/python` (Python 3.11.15, NumPy 1.26.4,
SciPy 1.11.4). Production source files and `results/` were kept read-only.

## Freeze verification

```bash
/opt/miniconda3/envs/dr-amdp/bin/python audit/verify_freeze.py
```

Result: PASS. The verifier checked 46 files and the experiment repository HEAD;
there were zero missing files, hash mismatches, or revision mismatches.

## Isolated smoke tests

These were run only after the full historical NPZ/CSV reconciliation had passed.

```bash
/opt/miniconda3/envs/dr-amdp/bin/python run.py \
  --config configs/hard-instance.json --smoke \
  --output audit/smoke-output-must-not-exist-hard

/opt/miniconda3/envs/dr-amdp/bin/python run.py \
  --config configs/large-scale.json --smoke \
  --output audit/smoke-output-must-not-exist-large
```

Result: PASS. The hard smoke completed 192 raw rows and 96 mean points; the
large-scale smoke completed 48 raw rows and 24 mean points. Both requested
sentinel output paths remained absent, confirming that `--smoke` used temporary
directories and did not touch the formal results.

## Repository tests

```bash
/opt/miniconda3/envs/dr-amdp/bin/python -m pytest -q
```

Result: PASS, `1327 passed` in 16.13 seconds. There were 1,024 warnings, mostly
Matplotlib/pyparsing deprecations; 31 warnings came from SciPy reference
optimizations clipping trial points to bounds. A passing test suite is treated
as supplemental evidence, not as an independent correctness certificate.

## Historical and generic-reference comparisons

```bash
/opt/miniconda3/envs/dr-amdp/bin/python -m validation.compare_operators \
  --output audit/supplemental_validation

/opt/miniconda3/envs/dr-amdp/bin/python -m validation.compare_solvers \
  --output audit/supplemental_validation --repeats 1
```

Result: PASS under the scripts' `2e-8` comparison threshold. Across the 96
operator cases per model, the largest working-versus-historical-dual difference
was `1.7225084247840527e-08` (S-f2); the independent-primal checks embedded in
the script also passed. In the 20-state, 30-action timing cases, the largest
working-versus-dual difference was `6.458498402750479e-09` (empirical S-f2).
These comparisons are explicitly supplemental because the historical dual
implementation is not an independent mathematical ground truth.

## Full saved-data reconciliation

```bash
uv run --python 3.11 --with numpy==1.26.4 --with scipy==1.11.4 \
  python audit/data_reconciliation.py
```

Result: PASS, zero failures. Covered 2,400 empirical kernels, 19,200 raw rows,
720 summary cells and 32 slope records. Every recorded seed/count tensor was
replayed exactly. Raw metric and summary differences were zero; maximum OLS
slope/intercept/R-squared differences were `2.22e-16`, `1.78e-15`, and
`7.77e-16`.

## Independent two-state hard-instance audit

```bash
/opt/miniconda3/envs/dr-amdp/bin/python audit/two_state_reference_audit.py
```

Result: PASS. Covered all 24 population truths and all 14,400 empirical
discounted raw rows. Maximum absolute saved/reference differences were gain
`4.8578474576e-10`, normalized unique bias `3.8969503180e-09`, and scaled
value `1.0150501445e-09`. Exact seed/count replay mismatches and numerical
failures were zero.

## Independent local-oracle, truth, and outer-solver audit

```bash
PYTHONPATH=. /opt/miniconda3/envs/dr-amdp/bin/python \
  audit/operator_validate.py --output audit/operator_validation_results.json
```

Result: PASS, 143/143 structured checks. This included 24 direct q/transport
primals, 14 transport identity/routing checks, 16 endpoint/support/zero-radius
checks, 17 structural checks, 16 outer-solver checks, all 32 population truths,
and 24 fixed large-scale discounted candidates. The direct-primal/production
maximum difference was `9.131e-10`; large candidate independent raw/scaled
residual maxima were `9.423e-10` and `8.393e-11`.

## Error decomposition, theory conditions, and paired bootstrap

```bash
/opt/miniconda3/envs/dr-amdp/bin/python audit/theory_statistics.py \
  --bootstrap-draws 5000 --seed 20260912
```

Result: PASS. Wrote 32 theory-condition rows, 720 no-sampling controls, 19,200
raw error decompositions, 720 bootstrap mean intervals, and 32 bootstrap slope
intervals. There were zero triangle-inequality violations. The hard and large
no-sampling discount-slope ranges were `[-0.5024,-0.4795]` and
`[-0.5015,-0.4984]`.

The large no-sampling controls use the frozen production solver and are labeled
diagnostic, not independent certificates. The hard controls are independently
covered by the two-state analytic program.

## Post-freeze manuscript drift

The initial freeze verification passed 46/46 files. During audit integration,
an external concurrent edit changed
`manuscript/sections/NumericalExperiments.tex` from frozen SHA-256
`668ed061...` to `0ea4fd42...`; the candidate PDF remained at frozen SHA-256
`6c1d783a...`. All audit sub-tasks confirmed they did not write the manuscript.
The edit was preserved. A current `audit/verify_freeze.py` run correctly reports
this one source mismatch while the experiment repository revision and frozen
production/config/result files still match. See `audit/post_freeze_drift.md`.
The verifier now supports explicit scopes: `--scope experiment` passes 40/40
workspace files and HEAD; `--scope manuscript` checks six external manuscript
files and intentionally reports the one drift; the default `--scope all`
remains strict.

## PDF visual verification

The frozen 41-page candidate PDF was rendered with Poppler and inspected page
by page where it supplied audit definitions. Physical pages 2--11 cover the
reward/operator/uncertainty definitions, Assumptions, Algorithms and Theorems;
page 11 also shows the empty Numerical Experiments heading. Physical page 35
visually confirms Lemma 23's gain sandwich, and physical page 39 visually
confirms that the metric tightness example is a one-action construction rather
than the current two-action symmetric experiment. Temporary page renders were
removed after inspection.

## Final delivery QA

- `verify_freeze.py --scope experiment`: PASS, 40/40 files plus frozen HEAD.
- Hard structured result: `overall_pass=true`; 14,400-row evidence table complete.
- Operator structured result: `overall_pass=true`; every summary failure count zero;
  32-truth and 24-large-candidate tables complete.
- Theory/statistics tables: 19,200 decompositions, 720 mean intervals, 32 slope
  intervals and 32 theory rows complete; data reconciliation issues table has
  header only.
- Tracked production/config/docs/results diff: empty. `git status --short` shows
  only the new untracked `audit/` directory.
- Frozen PDF hash remains unchanged; the known post-freeze TeX hash remains
  `0ea4fd421f21e94a72bd4f9b0b01dc7b1867a6bb3b41673a7ae57075f8f2e09c`.
- Temporary PDF renders, bytecode caches and QA scratch files were removed.
