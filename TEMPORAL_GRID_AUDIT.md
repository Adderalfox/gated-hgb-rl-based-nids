# Temporal grid smoke-run audit notes

## Changes in this overlay

- `EdgeGAT` calls `GRU.flatten_parameters()` before the temporal GRU forward pass. This addresses the cuDNN non-contiguous-weight warning/per-call compaction; it does not change the model architecture or learned parameters.
- `scripts/run_temporal_grid.ps1` captures native stdout/stderr into separate temporary files, records the native process exit code, then writes both streams to the run log. This avoids Windows PowerShell 5.1 treating merged native stderr as a terminating PowerShell error when `$ErrorActionPreference = "Stop"`.
- `scripts/audit_rl_results.py` summarizes saved result JSONs and flags large source-validation versus same-source-test ROC-AUC gaps. It is deliberately a flagging tool, not an automatic diagnosis.

## Run the result audit

```powershell
uv run python scripts/audit_rl_results.py experiments/runs
```

Optionally save a machine-readable report:

```powershell
uv run python scripts/audit_rl_results.py experiments/runs --output experiments/temporal_grid_audit.json
```

## Interpretation of the smoke run

The earlier smoke runs used one seed, one epoch and 200 gradient updates. Their epsilon remained about 0.97, so they mainly verify that the three pipelines execute; their policy metrics are not final architecture comparisons. The validation/test AUC gap should be investigated across run-level label prevalence, attack-family composition, score orientation, and evaluation consistency before running the full grid. Do not infer the cause from aggregate metrics alone.

## Validation status in the assistant workspace

- Passed: `tests/test_gat_torch.py` and `tests/test_metrics.py` (16 tests).
- The broader selected test run had 10 passing tests and 9 setup errors because this workspace does not have a Parquet engine (`pyarrow`/`fastparquet`). No dependencies were installed. Run the full suite in the project's existing local environment, where its declared dependencies are already available.
- Python byte-compilation and the new audit script's `--help` check passed.
