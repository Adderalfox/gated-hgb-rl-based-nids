"""Hand-tuned response rules on the SAME out-of-fold detector scores the D3QN agent sees.

The fair question for "why RL?" is whether the agent beats the best rule built on identical
information. This module sweeps, on SOURCE VALIDATION only:

    single rule     alert above a validation-FPR budget, then inspect-1 or block-k
    two-level rule  block above a strict budget, inspect above a looser one (graded response)

then scores the validation Pareto front (plus the default and best-F1 rules) on the in-dataset
test pair. Output has the same layout as `policy_frontier` so `frontier_markdown` renders it.
No torch.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nidsrl.experiments.pair_baseline import weighted_threshold_at_fpr
from nidsrl.experiments.policy_frontier import DEFAULT_FPRS, _slim, pareto_mask
from nidsrl.experiments.rl_common import source_env_cfg, source_pairs
from nidsrl.experiments.scored_data import ScoredSourceData
from nidsrl.rl.detector import DetectorConfig
from nidsrl.rl.env import BLOCK, INSPECT, OBS_DIM, det_feature
from nidsrl.rl.obs import obs_keep_indices
from nidsrl.rl.policy import ThresholdPolicy
from nidsrl.rl.rollout import (
    NeverPolicy,
    OraclePolicy,
    evaluate_loaded_runs,
    evaluate_pair_rl,
)
from nidsrl.utils.seed import seed_everything

DEFAULT_BLOCK_WINDOWS = (3, 6, 12)
DEFAULT_TWO_LEVEL = ((0.003, 0.03), (0.003, 0.1), (0.01, 0.03), (0.01, 0.1))  # (block, inspect)


class TwoLevelPolicy:
    """Block above `t_block`, inspect above `t_inspect` (score = the detector column)."""

    def __init__(self, t_inspect: float, t_block: float, col: int = OBS_DIM) -> None:
        if t_block < t_inspect:
            raise ValueError("t_block must be >= t_inspect")
        self.t_inspect, self.t_block, self.col = t_inspect, t_block, col

    def act(self, obs: dict[str, Any], env) -> tuple[np.ndarray, np.ndarray]:
        x = obs["obs"]
        if len(x) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        s = x[:, self.col].astype(np.float32)
        a = np.where(s > self.t_block, BLOCK, np.where(s > self.t_inspect, INSPECT, 0))
        return a.astype(np.int64), s


def _score_policy(thr: float, action: int) -> ThresholdPolicy:
    """Alert when the detector column exceeds `thr`; the column is the only one it reads."""
    return ThresholdPolicy(lambda x: x[:, 0], thr, action, np.array([OBS_DIM]))


def run_det_rules(
    root: str | Path,
    source: str,
    seed: int,
    *,
    drop_groups: tuple[str, ...] = ("host_fingerprint",),
    keep_groups: tuple[str, ...] = (),
    det_cfg: DetectorConfig | None = None,
    fprs: tuple[float, ...] = DEFAULT_FPRS,
    block_windows: tuple[int, ...] = DEFAULT_BLOCK_WINDOWS,
    two_level: tuple[tuple[float, float], ...] = DEFAULT_TWO_LEVEL,
    eval_stride: int = 1,
    min_group_flows: int = 500,
    test_all: bool = False,
    in_dataset_only: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    root = Path(root)
    seed_everything(seed)
    t0 = time.perf_counter()
    cfg_det = det_cfg or DetectorConfig()
    keep = obs_keep_indices(drop_groups, keep_groups)
    data = ScoredSourceData(root, source, keep, cfg_det, seed, log=log)
    val_runs = [r for r in data.runs("val") if r.n_groups]
    pairs = source_pairs(root, source, None)
    if in_dataset_only:
        pairs = [p for p in pairs if p["kind"] == "in_dataset"]
        if not pairs:
            raise ValueError(f"No in-dataset pair for {source!r}")

    # thresholds in detector-feature space from the validation FPR budget (flow-weighted)
    s_val = np.concatenate([det_feature(r.g_det) for r in val_runs])
    b_val = np.concatenate([r.g_B.astype(np.float64) for r in val_runs])
    top = float(s_val.max())

    def thr_for(f: float) -> float | None:
        t = weighted_threshold_at_fpr(s_val, b_val, f)
        return t if t < top else None  # a threshold at the maximum can never alert

    thr = {f: thr_for(f) for f in fprs}
    thr.update({f: thr_for(f) for pair in two_level for f in pair if f not in thr})

    specs: list[dict[str, Any]] = []
    for f in fprs:
        if thr[f] is None:
            continue
        specs.append({"rule": "inspect-1", "iw": 1, "bw": 6, "f": f, "thr": thr[f], "kind": "single",
                      "action": INSPECT})  # fmt: skip
        for k in block_windows:
            specs.append({"rule": f"block-{k}", "iw": 1, "bw": int(k), "f": f, "thr": thr[f],
                          "kind": "single", "action": BLOCK})  # fmt: skip
    for fb, fi in two_level:
        if thr[fb] is None or thr[fi] is None or thr[fb] < thr[fi]:
            continue
        specs.append({"rule": f"two-level b{fb}/i{fi}", "iw": 1, "bw": 6, "f": fb, "thr": thr[fb],
                      "thr_inspect": thr[fi], "kind": "two", "action": BLOCK})  # fmt: skip
    log(f"[det-rules/{source}/s{seed}] {len(specs)} rules ({len(val_runs)} val runs)")

    def make_policy(sp: dict[str, Any]):
        if sp["kind"] == "two":
            return TwoLevelPolicy(sp["thr_inspect"], sp["thr"])
        return _score_policy(sp["thr"], sp["action"])

    points: list[dict[str, Any]] = []
    for sp in specs:
        env_cfg = source_env_cfg(data.plan, sp["iw"], sp["bw"])
        val = evaluate_loaded_runs(make_policy(sp), val_runs, env_cfg=env_cfg,
                                   min_group_flows=min_group_flows)  # fmt: skip
        points.append({
            "rule": sp["rule"], "action": "two-level" if sp["kind"] == "two"
            else ("block" if sp["action"] == BLOCK else "inspect"),
            "inspect_windows": sp["iw"], "block_windows": sp["bw"], "fpr_target": sp["f"],
            "threshold": sp["thr"], "val": _slim(val), "test": None, "tags": [], "_spec": sp,
        })  # fmt: skip

    front = pareto_mask([p["val"]["prevented"] for p in points],
                        [p["val"]["collateral"] for p in points])  # fmt: skip
    best_f1 = int(np.argmax([p["val"]["macro_f1"] or -1.0 for p in points]))
    for i, p in enumerate(points):
        p["on_val_front"] = bool(front[i])
        if i == best_f1:
            p["tags"].append("best_val_macro_f1")
        if p["rule"] == "block-6" and p["fpr_target"] == 0.01:
            p["tags"].append("default_rule")

    def eval_test(policy, env_cfg) -> dict[str, Any]:
        outs = [
            _slim(evaluate_pair_rl(policy, root, pair, env_cfg=env_cfg,
                                   min_group_flows=min_group_flows, run_stride=eval_stride,
                                   run_hook=data.attach_eval))
            | {"target": pair["target"], "eval_set": pair["eval_set"]}
            for pair in pairs
        ]  # fmt: skip
        return outs[0] if len(outs) == 1 else {"pairs": outs}

    for p in points:
        if test_all or p["on_val_front"] or p["tags"]:
            sp = p["_spec"]
            p["test"] = eval_test(make_policy(sp), source_env_cfg(data.plan, sp["iw"], sp["bw"]))
    for p in points:
        p.pop("_spec")
    log(f"  test-evaluated {sum(p['test'] is not None for p in points)}/{len(points)} rules")

    refs: dict[str, Any] = {}
    for label, pol in (
        ("never", NeverPolicy()),
        ("oracle-majority-block-6", OraclePolicy("majority", BLOCK)),
        ("oracle-majority-inspect-1", OraclePolicy("majority", INSPECT)),
    ):
        cfg = source_env_cfg(data.plan, 1, 6)
        refs[label] = {
            "val": _slim(evaluate_loaded_runs(pol, val_runs, env_cfg=cfg,
                                              min_group_flows=min_group_flows)),
            "test": eval_test(pol, cfg),
        }  # fmt: skip

    return {
        "meta": {
            "kind": "det_rules", "model": "det-rules", "source": source, "seed": seed,
            "eval_stride": eval_stride, "detector": cfg_det.to_dict(),
            "drop_groups": list(drop_groups), "keep_groups": list(keep_groups),
            "fprs": list(fprs), "block_windows": list(block_windows),
            "two_level": [list(t) for t in two_level],
            "minutes": (time.perf_counter() - t0) / 60.0,
        },
        "points": points,
        "references": refs,
    }  # fmt: skip
