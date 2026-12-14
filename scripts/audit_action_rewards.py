"""Phase 2: which action does the reward favour? (no training, no torch)

Computes the one-step reward of monitor / inspect / block for every host-pair group exactly as
the environment does, and shows which action wins by group type, one-step and as a stationary
value r / (1 - gamma**dt). If block is rarely the best action even for persistent attackers,
no epsilon / learning-rate tuning will make the agent block: the reward must change.

    uv run python scripts/audit_action_rewards.py --source ton
    uv run python scripts/audit_action_rewards.py --source ton --block-windows 6 12 --reward slog linear
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nidsrl.config import load_config
from nidsrl.experiments.action_audit import audit_markdown, audit_runs
from nidsrl.experiments.rl_common import make_data, source_env_cfg
from nidsrl.utils.runs import create_run_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", required=True, choices=["unsw", "cic", "ton"])
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--inspect-windows", type=int, default=1)
    ap.add_argument("--block-windows", nargs="+", type=int, default=[6])
    ap.add_argument(
        "--reward", nargs="+", default=["slog", "linear", "per_window"],
        choices=["slog", "linear", "per_window"],
    )  # fmt: skip
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--det-gain", type=float, default=1.0)
    ap.add_argument(
        "--prevent-gain", nargs="+", type=float, default=[1.0],
        help="one or more values; each gets its own table",
    )  # fmt: skip
    args = ap.parse_args()

    cfg = load_config("configs/default.yaml", [])
    data = make_data(Path(cfg.paths.data_processed), args.source)
    runs = [r for r in data.runs(args.split) if r.n_groups]
    print(f"[audit/{args.source}] {len(runs)} {args.split} runs")
    results, md = [], []
    for bw in args.block_windows:
        for pg in args.prevent_gain:
            env_cfg = source_env_cfg(
                data.plan, args.inspect_windows, bw, det_gain=args.det_gain, prevent_gain=pg
            )
            for form in args.reward:
                res = audit_runs(runs, env_cfg, args.gamma, form)
                results.append(res)
                md.append(audit_markdown(res, f"({args.source}, {args.split})"))
    run_dir = create_run_dir(cfg, tag=f"audit-{args.source}")
    (run_dir / "audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (run_dir / "audit.md").write_text("\n\n".join(md), encoding="utf-8")
    print("\n\n".join(md))
    print(f"\nsaved: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
