## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: 2026-09-08T04:43:22.554539+00:00
- Verification Status: RUN COMPLETED; independent checks are recorded separately
- Version Label: hard_instance_8models_v1

## Experiment Result

- **ID**: hard-instance-8-models
- **Type**: simulation
- **Status**: completed
- **Command**: `python run_experiments.py --config config.json`
- **Duration**: 0.067 seconds
- **Rows**: 192 raw results; 24 independently sampled kernels
- **Failures**: 0
- **Maximum discounted residual**: 2.842e-14
- **Maximum average residual**: 2.325e-16
- **Slope target met**: 24/24 curves

### Output Files

`sampled_kernels.csv`, `raw_results.csv`, `summary_results.csv`, `slope_results.csv`, and `metadata.json` are in this directory.

### Anomalies Detected

See `slope_results.csv`: curves outside the pre-specified [-0.6, -0.4] range are retained and marked `target_met=False`.
