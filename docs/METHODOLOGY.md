# Methodology audit (Option 1: supervised detector + D3QN response policy)

Every row says what a component was fitted on and what it was selected on. Use it to check the
work and as the starting point for the paper's methods section.

## Data and splits
- NF-ToN-IoT-v3 (and UNSW, CIC) NetFlow; flows grouped by (10 s window, host pair). A group is
  labelled attack when its attack flows are at least its benign flows (and above zero).
- Splits (ADR 0005): the timeline is cut into 30-minute runs, runs are assigned to train / val /
  test by a stratified greedy rule (every split gets every attack family), and 5 minutes are
  purged wherever the split changes. **This is not a chronological holdout.** The same attack
  campaign can appear in train and test in different, purged-apart runs, so in-dataset scores are
  an optimistic reference (ADR 0005 says the same). The paper must say this.
- The feature scaler is fitted on source train only (clip at +-10). `host_fingerprint` features are
  dropped (identity-like). Cross-dataset transfer is not used for the paper.

## Detector (supervised)
- Gradient boosting on [group mean | group max | log flow count], optional label-free context
  (`--det-context`: temporal, host fan-out/in, ports, both, all; causal, counts and entropies only,
  no host or port values). Fitted on SOURCE TRAIN only. Port / target diversity is built from the
  port metadata kept in the processed flows (ADR 0003 excludes ports as raw features).
- Train runs are scored out-of-fold (4 contiguous run blocks); val and test runs are scored by the
  model fitted on all train runs. The agent therefore never trains on scores from a model that saw
  the same runs.
- Alert thresholds ("gates") come from a flow-weighted benign-FPR budget on SOURCE VALIDATION.
  Observed: a 3% validation budget gave test FPR 0.034 to 0.080 for the block-12 rule, so budgets
  do not transfer exactly; report realised test rates, never the budget.

## Environment and agent
- Actions: monitor, inspect (holds the pair 1 window), block (holds 6 or 12 windows).
- Reward forms: `decision` (one compressed number per decision), `per_window` (opt-in). Primary
  variant: `decision` reward with gamma 0 (a contextual bandit whose reward already contains the
  multi-window lookahead). Gamma 0.9 left block almost unused (audit, then confirmed by training).
- Trained 3 epochs; best epoch chosen on source-validation macro-F1; seeds 0, 1, 2.
- The detector-gated policy alerts only above the detector threshold; the agent chooses inspect vs
  block. Detection is therefore the detector's; RL decides the response.

## Metrics (read this before quoting numbers)
- Response-level (`binary`, `prevented`, `collateral`): every HELD flow inherits its pair's alert, so
  a held attack flow counts as detected / prevented and a held benign flow as a false alarm /
  collateral. They measure the response, not detection.
- Monitor-mode detection (`monitor_detection`, stored in every result): the same policy is rolled
  out a second time with every hold switched off, so it decides on EVERY group, and those alerts
  are scored (rates plus per-category recall). Do not score only the groups that were not held:
  that drops exactly the pairs that were detected and held, and biases the rates down (an earlier
  version of this metric did that; its numbers are wrong and must not be quoted). The observation
  history differs from the real closed loop, so this measures the policy as a monitor.
- Detector-only comparisons (`scripts/compare_detectors.py`) score all groups with no environment.
- The ranking AUC in the RL results mixes decided and held groups (held groups inherit a score).
- Use stride 1 for everything reported. Stride-10 subsets overstated TPR by about 0.14.

## What was chosen on what (and the weak spots)
| choice | chosen on |
|---|---|
| detector hyperparameters | defaults, not tuned |
| gate thresholds, calibrated thresholds | source validation |
| best epoch | source validation |
| `prevent_gain` candidates | audit of train data (reward audit), no test data |
| gamma 0 vs per-window reward vs block-6 vs block-12 | explored by looking at seed-0 TEST results; since this patch every policy also stores validation metrics (`meta.val`), so final selection should use those |
| detector context (`none` vs `both`) | validation says `none`, test says `both`; not adopted |

## Known limitations to state in the paper
1. In-dataset only; stratified purged split, not chronological (above).
2. One dataset family (ToN) fully analysed; UNSW is small.
3. Context and agent use pair history from recorded data, including held windows; this assumes
   monitoring continues while a pair is held (for example, dropped flows are still logged).
4. The response-level metrics reward long holds; report detection-only metrics next to them.
5. Validation and test disagree on some rankings (detector context, loose FPR budgets): the
   validation set (24 runs) is small. Prefer multi-seed means and say so.
6. Exploratory comparisons used test numbers (table above); the final claim should use the
   validation-selected variant, with the others reported as ablations.
