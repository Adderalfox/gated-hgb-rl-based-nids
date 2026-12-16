"""Experiment A: train an MLP DQN-family agent on one source dataset, evaluate on all targets.

Examples:
    # quick smoke run (few updates, thinned evaluation)
    uv run python scripts/train_dqn.py --source unsw --seeds 0 --epochs 1 --max-updates 2000 \
        --val-stride 2 --eval-stride 10
    # reported run (main feature policy: drop the host_fingerprint shortcut group)
    uv run python scripts/train_dqn.py --source ton --seeds 0 1 2 3 4 --drop-groups host_fingerprint
    # controls: all features / contextual bandit (gamma 0) / plain DQN
    uv run python scripts/train_dqn.py --source ton --seeds 0 --tag allfeat
    uv run python scripts/train_dqn.py --source ton --seeds 0 --drop-groups host_fingerprint \
        --gamma 0 --tag gamma0
"""

from __future__ import annotations

import argparse
import json

import yaml

from nidsrl.config import load_config
from nidsrl.experiments.dqn import VARIANTS, run_dqn
from nidsrl.experiments.rl_common import format_pair
from nidsrl.models.features import FEATURE_GROUPS
from nidsrl.rl.detector import DetectorConfig
from nidsrl.rl.trainer import TrainConfig
from nidsrl.utils.runs import create_run_dir

GROUP_CHOICES = [*sorted(FEATURE_GROUPS), "flowcount"]

SOURCE_CHOICES = ["unsw", "cic", "ton", "lodo_unsw", "lodo_cic", "lodo_ton", "lodo_none"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, choices=SOURCE_CHOICES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="d3qn")
    ap.add_argument("--drop-groups", nargs="*", default=[], choices=GROUP_CHOICES)
    ap.add_argument("--keep-groups", nargs="*", default=[], choices=GROUP_CHOICES)
    ap.add_argument("--tag", default="")
    d = TrainConfig()
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--max-updates", type=int, default=d.max_updates)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--updates-per-window", type=int, default=d.updates_per_window)
    ap.add_argument("--learn-start", type=int, default=d.learn_start)
    ap.add_argument("--buffer", type=int, default=d.buffer_capacity)
    ap.add_argument("--gamma", type=float, default=d.gamma)
    ap.add_argument("--eps-decay-windows", type=int, default=d.eps_decay_windows)
    ap.add_argument("--patience", type=int, default=d.patience)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--inspect-windows", type=int, default=1)
    ap.add_argument("--block-windows", type=int, default=6)
    ap.add_argument("--fp-cost", type=float, default=1.0, help="benign-alert penalty multiplier")
    ap.add_argument("--fpr-target", type=float, default=0.01, help="calibrated operating point")
    ap.add_argument("--val-stride", type=int, default=1, help="use every k-th val run")
    ap.add_argument("--eval-stride", type=int, default=1, help="1 for reported numbers")
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument(
        "--detector", choices=["none", "hgb"], default="none",
        help="hgb = add an out-of-fold supervised detector score to the observation (Option 1)",
    )  # fmt: skip
    ap.add_argument(
        "--reward-form", choices=["decision", "per_window"], default="decision",
        help="per_window credits a hold window by window with discount gamma (needs --gamma > 0)",
    )  # fmt: skip
    ap.add_argument("--det-gain", type=float, default=1.0, help="credit for alerting an attack flow")
    ap.add_argument(
        "--prevent-gain", type=float, default=1.0,
        help="credit for holding (preventing) an attack flow; > --det-gain favours longer holds",
    )  # fmt: skip
    ap.add_argument(
        "--gate-fprs", nargs="*", type=float, default=[0.01, 0.03],
        help="with --detector: also evaluate detector-gated policies at these val FPR budgets",
    )  # fmt: skip
    dd = DetectorConfig()
    ap.add_argument(
        "--det-context", choices=["none", "temporal", "host", "both"], default="none",
        help="extra label-free context for the detector (see scripts/compare_detectors.py)",
    )  # fmt: skip
    ap.add_argument("--det-folds", type=int, default=dd.folds)
    ap.add_argument("--det-max-iter", type=int, default=dd.max_iter)
    ap.add_argument("--det-benign-rate", type=float, default=dd.benign_rate)
    args = ap.parse_args()
    det = (
        None if args.detector == "none"
        else DetectorConfig(
            args.det_folds, args.det_max_iter, dd.learning_rate, args.det_benign_rate,
            args.det_context,
        )
    )  # fmt: skip

    tc = TrainConfig(
        epochs=args.epochs, max_updates=args.max_updates, batch_size=args.batch_size,
        updates_per_window=args.updates_per_window, learn_start=args.learn_start,
        buffer_capacity=args.buffer, gamma=args.gamma,
        eps_decay_windows=args.eps_decay_windows, patience=args.patience,
    )  # fmt: skip
    for seed in args.seeds:
        cfg = load_config("configs/default.yaml", [f"project.seed={seed}"])
        out = run_dqn(
            cfg.paths.data_processed, args.source, seed, variant=args.variant,
            drop_groups=tuple(args.drop_groups), keep_groups=tuple(args.keep_groups),
            train_cfg=tc, lr=args.lr, tau=args.tau, inspect_windows=args.inspect_windows,
            block_windows=args.block_windows, fp_cost=args.fp_cost, fpr_target=args.fpr_target,
            val_stride=args.val_stride, eval_stride=args.eval_stride, targets=args.targets,
            detector=det, reward_form=args.reward_form,
            det_gain=args.det_gain, prevent_gain=args.prevent_gain, gate_fprs=tuple(args.gate_fprs),
            tag=args.tag, device=cfg.project.device,
        )  # fmt: skip
        for key, result in out.items():
            m = result["meta"]
            label = "-".join(x for x in (m["model"], m["variant"], args.source) if x)
            run_dir = create_run_dir(cfg, tag=f"rl-{label}")
            (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            (run_dir / "experiment.yaml").write_text(
                yaml.safe_dump(json.loads(json.dumps(m)), sort_keys=False), encoding="utf-8"
            )
            print(f"[{key}]")
            for p in result["pairs"]:
                print(format_pair(p))
            v = m.get("val") or {}
            needed = ("macro_f1", "prevented", "collateral", "det_tpr", "det_fpr")
            if all(v.get(k) is not None for k in needed):
                print(
                    f"  source-val: macroF1={v['macro_f1']:.3f} prevented={v['prevented']:.3f} "
                    f"collateral={v['collateral']:.3f} detection-only TPR={v['det_tpr']:.3f} "
                    f"FPR={v['det_fpr']:.4f}"
                )
            print(f"  saved: {run_dir}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
