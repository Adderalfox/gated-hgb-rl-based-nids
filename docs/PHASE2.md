# Phase 2 step 1: action-reward audit (no training, no torch)

Question: does the environment's reward make block worth choosing at all? If it doesn't, no
epsilon / learning-rate tuning will make the agent block.

## Run

```
uv run python scripts/audit_action_rewards.py --source ton
uv run python scripts/audit_action_rewards.py --source ton --block-windows 6 12
```
Output: `experiments/runs/<ts>_audit-ton_s*/audit.md` (and `audit.json`). It prints four tables
when two reward forms and two hold lengths are requested. Takes a few minutes (loads train runs).

## How to read each table (rows = group types, shares are flow-weighted)

- "best, one-step" = which action has the highest immediate reward (what gamma = 0 sees).
- "best, stationary value" = r / (1 - gamma^dt) with dt = 1 + hold: what repeating that action
  on a persistent pair is worth at gamma = 0.9 (a proxy: it assumes the same reward repeats).
- `slog` is the current reward; `linear` replaces the log compression by the raw sum (what-if).

Decision rules:
1. Persistent attackers: block wins one-step but inspect wins stationary value
   -> compression and/or discounting favour short holds. Next: gamma = 0 run, then reward redesign.
2. Block loses even one-step -> the reward weights (action cost, collateral, lookahead) are the problem.
3. Block wins both -> reward is fine; tune epsilon decay, learning rate and update ratio next.
4. `linear` flips the result but `slog` does not -> log compression is the cause.

## Also in this patch

`rl_overlay` now keeps only the latest run per (model, seed). Before, a smoke run and the full
run of the same seed were averaged together (it affected the D3QN-det rows in the earlier tables).
