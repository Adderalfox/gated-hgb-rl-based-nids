# Phase 3: final runs (after applying this patch)

All of these store source-validation and detection-only metrics in `results.json`.

1. Fair rule frontier around the interesting region (no torch, a few minutes per seed):
```
uv run python scripts/run_det_rules.py --source ton --seeds 0 1 2 --fprs 0.015 0.02 0.025 0.03 0.04 --block-windows 12 --overlay-include gate
```
2. Primary RL variant, 3 seeds, several gate budgets (GPU, about 13 to 25 minutes per seed):
```
uv run python scripts/train_dqn.py --source ton --seeds 0 1 2 --drop-groups host_fingerprint --detector hgb --targets ton --gamma 0 --epochs 3 --block-windows 12 --gate-fprs 0.01 0.02 0.025 0.03 0.04 --tag final-b12
```
3. Per-category detector recall, now including the port-diversity context (no torch):
```
uv run python scripts/compare_detectors.py --source ton --seeds 0 --variants none ports all
```
   Scanning (recon) recall was about 0 with the plain detector; this tests whether port / target
   diversity fixes it. Choose by validation first (val AUC and the printed val TPR), then look at test.
4. After step 2, rerun step 1 (without changes) to refresh the overlay, or just read the printed
   `source-val:` and `detection-only` lines.

Choose the reported variant by the `source-val` numbers, not test. Report realised test FPR,
prevented and collateral next to the detection-only TPR and FPR.
