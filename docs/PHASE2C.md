# Phase 2 step 3: expose det_gain / prevent_gain

Why: with the per-window reward, ToN persistent attackers still prefer inspect on the stationary
value (block 24%). With `det_gain == prevent_gain` (both 1.0), noticing an attack in the
decision window pays as much as holding it. Inspect alternates "notice" and "hold" windows,
block holds 6 of 7 windows, so per window they earn about the same and the long hold's real
benefit (stopping flows) is not rewarded. The evaluation metric `prevented` counts held flows
only. `--prevent-gain` above `--det-gain` makes the reward value stopping an attack more than
noticing it.

## Run

1. Audit sweep (no GPU, a few minutes):
```
uv run python scripts/audit_action_rewards.py --source ton --reward per_window --prevent-gain 1 2 3 5
```
2. Pick the SMALLEST prevent_gain where, for "attack, persistent", the stationary-value block
   share is high (say 60% or more), while "attack, one-shot" stays inspect and
   "benign-majority with attack flows" does not move heavily to block. Use only the train/val
   audit for this choice, never test numbers.
3. Train with it (seed 0, about 25-45 min), for example prevent-gain 3:
```
uv run python scripts/train_dqn.py --source ton --seeds 0 --drop-groups host_fingerprint --detector hgb --targets ton --epochs 3 --reward-form per_window --prevent-gain 3 --tag det-pw3
```
It prints argmax / cal / gate1 / gate3 results.

`prevent_gain` is a reward hyperparameter. Report it as one and say how it was chosen
(validation-side audit), because a reviewer may ask whether the reward was fitted to the metric.
