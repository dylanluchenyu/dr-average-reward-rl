## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: 2026-09-08T12:53:50.629707+00:00
- Verification Status: RUN COMPLETED; independent checks are recorded separately
- Version Label: hard_instance_8models_v1

## Experiment Result

- **ID**: hard-instance-8-models
- **Type**: simulation
- **Status**: completed
- **Command**: `python run.py`
- **Duration**: 3.984 seconds
- **Rows**: 14400 raw results; 1800 independently sampled kernels
- **Failures**: 0
- **Maximum discounted residual**: 2.842e-14
- **Maximum average residual**: 3.331e-16
- **Slope target met**: 24/24 curves

### Output Files

`sampled_kernels.csv`, `raw_results.csv`, `summary_results.csv`, `slope_results.csv`, and `metadata.json` are in this directory.

### Anomalies Detected

See `slope_results.csv`: curves outside the pre-specified [-0.6, -0.4] range are retained and marked `target_met=False`.
