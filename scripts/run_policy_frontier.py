"""Phase 0: how good is the best tuned rule on a supervised detector in the host-pair MDP?

Fits the pair-window HGB once, sweeps alert threshold x response (inspect / block-k), selects on
SOURCE VALIDATION, scores the validation Pareto front on the in-dataset test pair, and overlays
the existing RL runs so you can see whether the D3QN agent is matched by a tuned rule.
No torch needed.

Example (full, in-dataset only):
    uv run python scripts/run_policy_frontier.py --source ton --seeds 0 1 2

Quick development pass:
    uv run python scripts/run_policy_frontier.py --source ton --seeds 0 --eval-stride 10 \
        --fprs 0.003 0.03 --block-windows 3 6
"""

from __future__ import annotations

import argparse
import json

from nidsrl.config import load_config
from nidsrl.experiments.policy_frontier import (
    DEFAULT_BLOCK_WINDOWS,
    DEFAULT_FPRS,
    frontier_markdown,
    rl_overlay,
    run_policy_frontier,
)
from nidsrl.models.features import FEATURE_GROUPS
from nidsrl.utils.runs import create_run_dir

GROUP_CHOICES = [*sorted(FEATURE_GROUPS), "flowcount"]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--source", required=True, choices=["unsw", "cic", "ton"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument(
        "--drop-groups", nargs="*", default=["host_fingerprint"], choices=GROUP_CHOICES,
        help="default drops host_fingerprint (ADR-0003); pass --drop-groups with no values to keep all",
    )  # fmt: skip
    ap.add_argument("--keep-groups", nargs="*", default=[], choices=GROUP_CHOICES)
    ap.add_argument("--fprs", nargs="+", type=float, default=list(DEFAULT_FPRS))
    ap.add_argument(
        "--block-windows", nargs="+", type=int, default=list(DEFAULT_BLOCK_WINDOWS)
    )
    ap.add_argument("--benign-rate", type=float, default=0.2)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--eval-stride", type=int, default=1, help="1 for reported results")
    ap.add_argument(
        "--test-all",
        action="store_true",
        help="score every point on test, not just the front",
    )
    ap.add_argument(
        "--with-transfer", action="store_true", help="also score cross-dataset pairs"
    )
    ap.add_argument(
        "--runs-dir", default="experiments/runs", help="existing runs to overlay"
    )
    ap.add_argument(
        "--overlay-all",
        action="store_true",
        help="also overlay quick/temporal-grid runs",
    )
    args = ap.parse_args()

    for seed in args.seeds:
        cfg = load_config("configs/default.yaml", [f"project.seed={seed}"])
        result = run_policy_frontier(
            cfg.paths.data_processed, args.source, seed,
            drop_groups=tuple(args.drop_groups), keep_groups=tuple(args.keep_groups),
            fprs=tuple(args.fprs), block_windows=tuple(args.block_windows),
            benign_rate=args.benign_rate, max_iter=args.max_iter,
            eval_stride=args.eval_stride, test_all=args.test_all,
            in_dataset_only=not args.with_transfer,
        )  # fmt: skip
        md = frontier_markdown(
            result,
            rl_overlay(
                args.runs_dir,
                args.source,
                () if args.overlay_all else ("quick", "temporal_grid"),
            ),
        )
        run_dir = create_run_dir(cfg, tag=f"frontier-{args.source}")
        (run_dir / "results.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        (run_dir / "frontier.md").write_text(md, encoding="utf-8")
        print(md)
        print(f"\nsaved: {run_dir}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
