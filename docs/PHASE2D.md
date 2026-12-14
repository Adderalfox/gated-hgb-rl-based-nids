# Phase 2 step 4: detector v2 (label-free context)

Goal: raise the supervised detector's recall at a fixed false-alarm budget. On ToN the static
detector has test TPR about 0.83 at a 3% budget; an earlier history-aware detector reached about 0.97.

Context options (`--det-context`, also `DetectorConfig.context`):
- `temporal`: the pair's own past windows: has-previous, gap, previous log-count, change, groups in
  the last 6 windows, groups so far, and the mean features of the previous three groups.
- `host`: same-window counts only: the source's fan-out, the destination's fan-in, and the log flow
  volume of each (no host identities).
- `both`: all of the above. `none`: the current detector.
All context uses only data from the current and earlier windows; no labels, no agent actions.
Tests check causality (changing the future leaves earlier rows unchanged) and label independence.

## Run

1. Compare variants on the detector alone (no torch; a few minutes per variant):
```
uv run python scripts/compare_detectors.py --source ton --seeds 0
```
Quick pass: add `--max-iter 60`. Output: `experiments/runs/<ts>_detcmp-ton_s0/compare.md`.
It reports val/test AUC and flow-weighted test TPR (with realised FPR) at validation-chosen
thresholds for 1% and 3% budgets.

2. If a variant clearly helps, use it downstream:
```
uv run python scripts/run_det_rules.py --source ton --seeds 0 1 2 --det-context both
uv run python scripts/train_dqn.py --source ton --seeds 0 --drop-groups host_fingerprint --detector hgb --det-context both --targets ton --gamma 0 --epochs 3 --tag det-ctx
```
The agent's observation still has exactly one extra column (the detector score), so nothing else
changes.

## Caveats to state in the paper

- Context for a pair uses its earlier windows in the recorded data, including windows in which the
  agent held (blocked/inspected) that pair. This assumes monitoring continues while a pair is held
  (for example, dropped flows are still logged by the firewall or tap). Say so explicitly.
- Fan-out / fan-in counts are structural, not identifying, but they are the kind of signal a graph
  encoder would learn; they motivate the graph component and can be ablated (`host` vs `temporal`).
