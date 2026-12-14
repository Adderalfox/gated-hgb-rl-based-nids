# Phase 2 step 2: per-window reward + detector-gated policy

Two changes, both opt-in (defaults reproduce the old behaviour exactly).

1. `--reward-form per_window` (needs `--gamma > 0`). The decision window earns slog(flow) and each
   held window earns gamma**gap * slog(its response term), so a 6-window block is credited window
   by window and the TD target's gamma**dt is consistent with the reward. This keeps a real
   gamma > 0 MDP (gamma 0 is a contextual bandit).
2. With `--detector hgb`, run_dqn also evaluates detector-gated policies
   `d3qn-mlp-det-gate1` / `-gate3`: alert only if the detector score passes a source-validation
   FPR budget (1% / 3%), and the Q-agent only chooses inspect vs block. Detection is then exactly
   the supervised detector's; RL decides the response. Change budgets with `--gate-fprs 0.01 0.03`.

## Run

Step 0, no training (a few minutes): does the new reward flip block for persistent attackers?
```
uv run python scripts/audit_action_rewards.py --source ton --reward slog per_window
```
Look at "attack, persistent": the stationary-value block share must be high under `per_window`
(it was 0% under `slog`). If it is not, stop and send me audit.md before training.

Step 1: train with the new reward (seed 0, same budget as the gamma-0 run, ~25-45 min):
```
uv run python scripts/train_dqn.py --source ton --seeds 0 --drop-groups host_fingerprint --detector hgb --targets ton --epochs 3 --reward-form per_window --tag det-pw
```
It prints argmax / cal / gate1 / gate3 results. Compare with the gamma-0 run
(`--gamma 0 --tag det-g0`) and with the rules (`run_det_rules.py`).

Optional: the gated policies also work with gamma 0:
```
uv run python scripts/train_dqn.py --source ton --seeds 0 --drop-groups host_fingerprint --detector hgb --targets ton --gamma 0 --epochs 3 --tag det-g0b
```
(the earlier det-g0 run was made before gating existed, so it has no gate1/gate3 rows).

## Reading the results

- gate1 / gate3 should match the rules' detection at the same budget (TPR about 0.75 at 1%,
  about 0.83 at 3%); the question is whether the learned inspect/block choice prevents more
  than a fixed block-6 at the same collateral.
- Rules to beat (ToN test, 3 seeds): block-6@1% prev 0.568 / coll 0.006; block-12@1% prev 0.636 /
  coll 0.007; block-6@3% prev 0.641 / coll 0.028.
