# Hard-instance p-sweep validation

- Configuration: 8 models, fixed radius `0.1`, `p in {0.1, 0.5, 0.9}`.
- Sampling: 20 values of `n`, 30 independent replicates per `(p,n)`.
- Sampled kernels: 1800.
- Raw result rows: 14400.
- Summary rows: 480.
- Slope rows: 24.
- All requested cells contain exactly 30 valid replicates: yes.
- Failed solver cells: 0.
- Maximum average Bellman residual: `2.325e-16`.
- Maximum discounted Bellman residual: `2.842e-14`.
- Fitted slope range: `[-0.50535, -0.46886]`.
- Slopes inside the pre-specified `[-0.6, -0.4]` interval: 24/24.
- Unit tests after the p-sweep change: 45 passed.
- Smoke CSV files are byte-identical with 1 worker and 2 workers: yes.
- Figure outputs: exactly 8 independent 600-dpi PNG files.

The experiment is consistent with the predicted `n^(-1/2)` rate. This numerical
result supports the theorem's rate prediction; it does not prove the theorem.
