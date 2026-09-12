# Post-freeze manuscript drift

Detected: `2026-09-12T13:34:14Z`.

The experiment repository and every frozen production/config/result file still match the audit freeze. The candidate manuscript PDF also still matches its frozen SHA-256:

```text
6c1d783aab024b2dfa28e18ab98de12e1a1ae8f8f04a9ab645e97f25f6fd285d
```

However, the candidate manuscript source changed concurrently after the audit freeze:

```text
file: /Users/luchenyu/Project/6a1ebbd8dca99195f7341ff3/manuscript/sections/NumericalExperiments.tex
frozen SHA-256: 668ed0614c0d7d2e7848cb3b949a1f47217b629253a7c3a6d19899010d2ddfee
current SHA-256: 0ea4fd421f21e94a72bd4f9b0b01dc7b1867a6bb3b41673a7ae57075f8f2e09c
```

The current source adds a two-state hard-family definition at lines 11--25 and a standalone reference wrapper. `References.tex` also currently has a new citation entry and SHA-256 `a8ecb207d664f8742f11e6e4daa5474682baddbdba5efa07070c03a926acdfc1`.

All three audit sub-tasks explicitly confirmed that they did not write any file in the manuscript repository. These concurrent edits were preserved and not modified by the audit.

Consequences:

- The report's page-level statements remain about the frozen candidate PDF, whose physical page 11 has an empty Numerical Experiments section.
- The current TeX source is newer than that PDF and now contains the hard-family definition, but still no curves, captions, experimental method, statistical uncertainty, or large-scale appendix text.
- `audit/verify_freeze.py --scope experiment` passes all 40 workspace files plus HEAD. `--scope manuscript` (or strict default `--scope all`) correctly reports one mismatch for this source file. This is evidence that the freeze detected drift, not a failure of the frozen experiment results.
- Recompile and re-audit the final manuscript after the concurrent writing is complete; do not silently substitute the newer source into the already completed PDF audit.
