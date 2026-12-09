# Phase 0: ceiling and tuned-rule frontier

Goal: find out what a supervised detector + hand-tuned response rule achieves in the host-pair
MDP, so every later RL claim is measured against the best rule, not one rule at one threshold.
No torch needed (numpy + scikit-learn only).

## Run

```
uv run python scripts/run_policy_frontier.py --source ton --seeds 0 --eval-stride 10 \
    --fprs 0.003 0.03 --block-windows 3 6          # quick pass first
uv run python scripts/run_policy_frontier.py --source ton --seeds 0 1 2    # reported run
uv run python scripts/run_policy_frontier.py --source unsw --seeds 0 1 2
```

Output per seed: `experiments/runs/<ts>_frontier-<source>_s<seed>/results.json` and `frontier.md`.

## What it does

1. Fits the pair-window HGB once (same data and weights as `run_pair_baseline.py`).
2. Sweeps alert threshold (validation FPR budgets) x response (inspect-1, block-k).
3. Computes the Pareto front (prevented up, collateral down) on SOURCE VALIDATION.
4. Scores only the front + the default rule (block-6 @ 1%) + the best-validation-F1 rule on
   the in-dataset TEST pair. Nothing is selected on test.
5. Adds never / oracle references and overlays your existing `rl_env` runs
   (smoke `quick` and `temporal_grid` runs are hidden; `--overlay-all` shows them).

## How to read `frontier.md`

- Last column of the overlay table: `yes` means some frontier rule prevents at least as much
  attack traffic with no more collateral than that RL model. Then RL is not justified on that
  metric pair yet.
- The oracle rows bound what any policy can do with this action set and window.
- Overlay rows from runs made with a different `--eval-stride` are only roughly comparable;
  rerun the reported numbers with stride 1.

## Decision after Phase 0

- RL rows all `yes`: Phase 1 must improve the detector (supervised-pretrained encoder, richer
  pair features) AND give RL something a threshold rule cannot do (see the Phase 1 plan).
- Some RL rows `no`: keep those configurations as the reference RL policy and move on.
