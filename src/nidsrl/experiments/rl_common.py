"""Pieces shared by the RL-environment experiments (agent and supervised pair baseline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nidsrl.data.scaling import load_scaler
from nidsrl.data.splits import load_plan
from nidsrl.rl.env import EnvConfig, RewardConfig, class_weights
from nidsrl.rl.rundata import RunData, load_run, run_ids
from nidsrl.rl.trainer import RunCache


def source_pairs(root: Path, source: str, targets: list[str] | None) -> list[dict[str, Any]]:
    """Protocol pairs of a single source, or of a multi-source configuration (name 'lodo_*')."""
    if source.startswith("lodo_"):
        lodo = json.loads((root / "protocol_lodo.json").read_text(encoding="utf-8"))
        if source not in lodo["configs"]:
            raise ValueError(f"Unknown multi-source configuration {source!r}")
        cand = lodo["configs"][source]["pairs"]
    else:
        cand = json.loads((root / "protocol.json").read_text(encoding="utf-8"))["pairs"]
    pairs = [
        p for p in cand if p["source"] == source and (targets is None or p["target"] in targets)
    ]
    if not pairs:
        raise ValueError(f"No protocol pairs for source {source!r}")
    return pairs


def source_env_cfg(
    plan: dict[str, Any],
    inspect_windows: int,
    block_windows: int,
    fp_cost: float = 1.0,
    reward_form: str = "decision",
    gamma: float = 0.9,
    det_gain: float = 1.0,
    prevent_gain: float = 1.0,
) -> EnvConfig:
    """Environment whose class weights come from SOURCE TRAIN only.

    `fp_cost` multiplies the benign-alert penalty AND the collateral penalty. 1.0 is the
    class-balanced reward (a balanced-error operating point, FPR of tens of percent); larger
    values trade recall for fewer false alarms. Choose it on SOURCE validation only.
    `reward_form="per_window"` credits a hold window by window with discount `gamma`, which
    must be the trainer's gamma. `det_gain` / `prevent_gain` weight attack flows that are only
    alerted (the decision window) versus held (prevented); with equal gains, noticing an attack
    pays as much as stopping it, so a short inspect is as good as a long block per window.
    """
    ua, ub = class_weights(plan, "train")
    return EnvConfig(
        inspect_windows, block_windows,
        RewardConfig(
            u_a=ua, u_b=ub, fp_cost=fp_cost, collateral_cost=fp_cost, form=reward_form, gamma=gamma,
            det_gain=det_gain, prevent_gain=prevent_gain,
        ),
    )  # fmt: skip


class SourceData:
    """Cached access to the runs of one source dataset (scaled with its own scaler)."""

    def __init__(self, root: Path, source: str, train_bytes: int = 4 * 2**30) -> None:
        self.root, self.source = root, source
        self.plan = load_plan(root / "splits" / f"{source}.json")
        self.scaler = load_scaler(root / "scalers" / f"{source}.json")
        self._caches = {
            s: RunCache(lambda rid, s=s: self.load_uncached(s, rid), b)
            for s, b in (("train", train_bytes), ("val", 2 * 2**30))
        }

    def load_uncached(self, split: str, rid: int) -> RunData:
        return load_run(self.root / self.source, self.plan, split, rid, self.scaler)

    def ids(self, split: str) -> list[int]:
        return run_ids(self.root / self.source, self.plan, split)

    def runs(self, split: str, stride: int = 1) -> list[RunData]:
        return [self._caches[split].get(i) for i in self.ids(split)[::stride]]

    def get(self, split: str):
        return self._caches[split].get


def ablation_tag(drop_groups, keep_groups, tag: str = "") -> str:
    parts = []
    if keep_groups:
        parts.append("only_" + "+".join(keep_groups))
    if drop_groups:
        parts.append("no_" + "+".join(drop_groups))
    if tag:
        parts.append(tag)
    return "_".join(parts)


def format_pair(p: dict[str, Any]) -> str:
    b, r, rs = p["binary"], p["ranking"], p["response"]
    head = f"  {p['source']}->{p['target']:<4}"
    vals = (b["macro_f1"], b["tpr"], b["fpr"], r["roc_auc"])
    if None in vals:
        return head + " (see results.json)"
    line = f"{head} macroF1={vals[0]:.3f} TPR={vals[1]:.3f} FPR={vals[2]:.4f} AUC={vals[3]:.3f}"
    pv, cl = rs["prevented_attack_share"], rs["collateral_benign_share"]
    line += f" prevented={pv:.3f} collateral={cl:.3f}" if None not in (pv, cl) else ""
    db = (p.get("monitor_detection") or {}).get("binary") or {}
    if db.get("tpr") is not None and db.get("fpr") is not None:
        line += f" | monitor-mode detection TPR={db['tpr']:.3f} FPR={db['fpr']:.4f}"
    return line


class MultiSourceData:
    """Several source datasets as one training pool (same interface as SourceData).

    Runs of all sources are indexed 0..K-1 and shuffled together by the trainers. One pooled scaler
    (`scalers/<name>.json`, from `scripts/make_lodo.py`) normalises every dataset, including the
    held-out one at test time. `plan` is a pseudo-plan whose attack rate is the mean over the
    sources, so the reward's class weights treat each dataset equally.
    """

    def __init__(self, root: Path, name: str, train_bytes: int = 4 * 2**30) -> None:
        lodo = json.loads((root / "protocol_lodo.json").read_text(encoding="utf-8"))
        self.root, self.name = root, name
        self.sources: list[str] = lodo["configs"][name]["sources"]
        self.plans = {s: load_plan(root / "splits" / f"{s}.json") for s in self.sources}
        self.scaler = load_scaler(root / "scalers" / f"{name}.json")
        self._items = {
            split: [
                (s, rid)
                for s in self.sources
                for rid in run_ids(root / s, self.plans[s], split)
            ]
            for split in ("train", "val")
        }
        rates = [
            p["stats"]["train"]["attacks"] / max(p["stats"]["train"]["flows"], 1)
            for p in self.plans.values()
        ]
        mean_rate = float(sum(rates) / len(rates))
        self.plan = {
            "stats": {"train": {"flows": 10**6, "attacks": int(round(10**6 * mean_rate))}}
        }
        self._caches = {
            s: RunCache(lambda i, s=s: self.load_uncached(s, i), b)
            for s, b in (("train", train_bytes), ("val", 2 * 2**30))
        }

    def load_uncached(self, split: str, idx: int) -> RunData:
        src, rid = self._items[split][idx]
        return load_run(self.root / src, self.plans[src], split, rid, self.scaler)

    def ids(self, split: str) -> list[int]:
        return list(range(len(self._items[split])))

    def runs(self, split: str, stride: int = 1) -> list[RunData]:
        return [self._caches[split].get(i) for i in self.ids(split)[::stride]]

    def get(self, split: str):
        return self._caches[split].get


def make_data(root: Path, source: str):
    """SourceData for a dataset name, MultiSourceData for a 'lodo_*' configuration."""
    return MultiSourceData(root, source) if source.startswith("lodo_") else SourceData(root, source)
