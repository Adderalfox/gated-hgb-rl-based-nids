"""Phase 1 (rules side): best tuned rules on the SAME detector scores the D3QN agent sees.

Fits the supervised pair-window detector (out-of-fold scores on train runs), sweeps single and
two-level response rules on SOURCE VALIDATION, scores the validation Pareto front on the
in-dataset test pair, and overlays your existing RL runs. No torch needed.

Quick pass:
    uv run python scripts/run_det_rules.py --source ton --seeds 0 --eval-stride 10 \
        --fprs 0.003 0.03 --block-windows 6 --two-level 0.003:0.03
Reported run:
    uv run python scripts/run_det_rules.py --source ton --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json

from nidsrl.config import load_config
from nidsrl.experiments.det_rules import (
    DEFAULT_BLOCK_WINDOWS,
    DEFAULT_TWO_LEVEL,
    run_det_rules,
)
from nidsrl.experiments.policy_frontier import DEFAULT_FPRS, frontier_markdown, rl_overlay
from nidsrl.models.features import FEATURE_GROUPS
from nidsrl.rl.detector import DetectorConfig
from nidsrl.utils.runs import create_run_dir

GROUP_CHOICES = [*sorted(FEATURE_GROUPS), "flowcount"]


def _pair(text: str) -> tuple[float, float]:
    block, inspect = text.split(":")
    return float(block), float(inspect)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", required=True, choices=["unsw", "cic", "ton"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument(
        "--drop-groups", nargs="*", default=["host_fingerprint"], choices=GROUP_CHOICES,
        help="default drops host_fingerprint; pass --drop-groups with no values to keep all",
    )  # fmt: skip
    ap.add_argument("--keep-groups", nargs="*", default=[], choices=GROUP_CHOICES)
    ap.add_argument("--fprs", nargs="+", type=float, default=list(DEFAULT_FPRS))
    ap.add_argument("--block-windows", nargs="+", type=int, default=list(DEFAULT_BLOCK_WINDOWS))
    ap.add_argument(
        "--two-level", nargs="*", type=_pair, default=list(DEFAULT_TWO_LEVEL),
        help="block_fpr:inspect_fpr pairs, e.g. 0.003:0.03 (pass none to skip)",
    )  # fmt: skip
    dd = DetectorConfig()
    ap.add_argument(
        "--det-context", choices=["none", "temporal", "host", "both"], default="none",
        help="extra label-free context for the detector (see scripts/compare_detectors.py)",
    )  # fmt: skip
    ap.add_argument("--det-folds", type=int, default=dd.folds)
    ap.add_argument("--det-max-iter", type=int, default=dd.max_iter)
    ap.add_argument("--det-benign-rate", type=float, default=dd.benign_rate)
    ap.add_argument("--eval-stride", type=int, default=1, help="1 for reported results")
    ap.add_argument("--test-all", action="store_true")
    ap.add_argument("--with-transfer", action="store_true")
    ap.add_argument("--runs-dir", default="experiments/runs")
    ap.add_argument("--overlay-all", action="store_true")
    ap.add_argument(
        "--overlay-include", nargs="*", default=[],
        help="only list RL models whose label contains one of these, e.g. --overlay-include gate",
    )  # fmt: skip
    args = ap.parse_args()
    det = DetectorConfig(
        args.det_folds, args.det_max_iter, dd.learning_rate, args.det_benign_rate, args.det_context
    )

    for seed in args.seeds:
        cfg = load_config("configs/default.yaml", [f"project.seed={seed}"])
        result = run_det_rules(
            cfg.paths.data_processed, args.source, seed,
            drop_groups=tuple(args.drop_groups), keep_groups=tuple(args.keep_groups),
            det_cfg=det, fprs=tuple(args.fprs), block_windows=tuple(args.block_windows),
            two_level=tuple(args.two_level), eval_stride=args.eval_stride,
            test_all=args.test_all, in_dataset_only=not args.with_transfer,
        )  # fmt: skip
        excl = () if args.overlay_all else ("quick", "temporal_grid")
        md = frontier_markdown(
            result, rl_overlay(args.runs_dir, args.source, excl, tuple(args.overlay_include))
        )
        run_dir = create_run_dir(cfg, tag=f"detrules-{args.source}")
        (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (run_dir / "frontier.md").write_text(md, encoding="utf-8")
        print(md)
        print(f"\nsaved: {run_dir}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
