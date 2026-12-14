"""Phase 2: does temporal / host context improve the supervised detector? (no torch)

    uv run python scripts/compare_detectors.py --source ton --seeds 0 1 2
    uv run python scripts/compare_detectors.py --source ton --seeds 0 --max-iter 60   # quick pass

Variants: none (current detector), temporal (the pair's past windows), host (same-window
fan-out / fan-in counts), both. Context is built from the data only: no labels, no actions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nidsrl.config import load_config
from nidsrl.experiments.detector_compare import compare_detectors, compare_markdown
from nidsrl.models.features import FEATURE_GROUPS
from nidsrl.rl.detector import CONTEXT_KINDS
from nidsrl.utils.runs import create_run_dir

GROUP_CHOICES = [*sorted(FEATURE_GROUPS), "flowcount"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", required=True, choices=["unsw", "cic", "ton"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--variants", nargs="+", default=list(CONTEXT_KINDS), choices=CONTEXT_KINDS)
    ap.add_argument("--drop-groups", nargs="*", default=["host_fingerprint"], choices=GROUP_CHOICES)
    ap.add_argument("--keep-groups", nargs="*", default=[], choices=GROUP_CHOICES)
    ap.add_argument("--fprs", nargs="+", type=float, default=[0.01, 0.03])
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--benign-rate", type=float, default=0.2)
    args = ap.parse_args()

    for seed in args.seeds:
        cfg = load_config("configs/default.yaml", [f"project.seed={seed}"])
        res = compare_detectors(
            Path(cfg.paths.data_processed), args.source, seed,
            variants=tuple(args.variants), drop_groups=tuple(args.drop_groups),
            keep_groups=tuple(args.keep_groups), fprs=tuple(args.fprs),
            max_iter=args.max_iter, benign_rate=args.benign_rate,
        )  # fmt: skip
        md = compare_markdown(res)
        run_dir = create_run_dir(cfg, tag=f"detcmp-{args.source}")
        (run_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        (run_dir / "compare.md").write_text(md, encoding="utf-8")
        print(md)
        print(f"\nsaved: {run_dir}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
