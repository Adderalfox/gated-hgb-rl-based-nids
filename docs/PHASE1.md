# Phase 1: detector-scored response agent (Option 1)

Detection is supervised; the D3QN only decides the response (monitor / inspect / block).
The detector sees the same per-group features as the agent and returns P(attack-majority).
Train runs are scored OUT-OF-FOLD (4 contiguous run blocks, each scored by a model that never
saw it); val, test and transfer runs use the final model fitted on all train runs. Nothing from
a target dataset is used for fitting, thresholds or model selection.

## Run (torch is needed only for step 2)

1. Rule baselines on the SAME scores (no torch):
   `uv run python scripts/run_det_rules.py --source ton --seeds 0 --eval-stride 10 --fprs 0.003 0.03 --block-windows 6 --two-level 0.003:0.03`
   then the reported run: `--seeds 0 1 2`
2. D3QN with the detector column (smoke first):
   `uv run python scripts/train_dqn.py --source ton --seeds 0 --drop-groups host_fingerprint --detector hgb --epochs 1 --max-updates 2000 --val-stride 2 --eval-stride 10 --tag det`
   reported: `--seeds 0 1 2` without the smoke flags.

Result files: `experiments/runs/*detrules-ton*/frontier.md` and the usual `rl-d3qn-mlp-det*-ton` runs.
Model names end in `-det` / `-det-cal` so they never mix with earlier runs.

## What to check

- Rules `frontier.md`: the two-level rule shows whether a graded response (block when sure,
  inspect when unsure) already captures the oracle gap.
- D3QN-det vs those rules: use `scripts/run_det_rules.py` again after the D3QN runs finish; its
  overlay table marks each RL model `yes` if a rule matches or beats it on prevented and collateral.
- In the D3QN `results.json`, `response.n_block` must be > 0; if it is 0 the block action is
  still dormant and Phase 2 starts with the reward.
- No `--detector` flag = old behaviour (observation width unchanged).
