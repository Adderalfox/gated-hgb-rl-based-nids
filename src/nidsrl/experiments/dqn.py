"""Experiment A: MLP + DQN family agent in the host-pair environment.

Train on SOURCE train runs, select the epoch on SOURCE val runs (macro-F1 of the greedy
policy), then evaluate zero-shot on every protocol pair of this source. Nothing from a
target dataset is used for training, thresholds or model selection.

Variants (same network/RL machinery apart from the named switch, so later experiments
isolate the graph encoder and the replay strategy):
    dqn   plain MLP DQN            ddqn  + Double DQN            d3qn  + dueling head
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nidsrl.experiments.calibration import q_threshold_flat
from nidsrl.experiments.rl_common import ablation_tag, make_data, source_env_cfg, source_pairs
from nidsrl.rl.detector import DetectorConfig
from nidsrl.rl.env import HostPairEnv
from nidsrl.rl.obs import add_detector_column, obs_keep_indices
from nidsrl.rl.policy import DetGatedQPolicy, QPolicy, QThresholdPolicy
from nidsrl.rl.rollout import evaluate_loaded_runs, evaluate_pair_rl, val_summary
from nidsrl.rl.trainer import TrainConfig, train_dqn
from nidsrl.utils.device import resolve_device
from nidsrl.utils.seed import seed_everything

VARIANTS = {
    "dqn": {"dueling": False, "double": False},
    "ddqn": {"dueling": False, "double": True},
    "d3qn": {"dueling": True, "double": True},
}


def run_dqn(
    root: str | Path,
    source: str,
    seed: int,
    *,
    variant: str = "d3qn",
    drop_groups: tuple[str, ...] = (),
    keep_groups: tuple[str, ...] = (),
    train_cfg: TrainConfig | None = None,
    hidden: tuple[int, ...] = (256, 256),
    lr: float = 3e-4,
    tau: float = 0.005,
    inspect_windows: int = 1,
    block_windows: int = 6,
    fp_cost: float = 1.0,
    fpr_target: float = 0.01,
    detector: DetectorConfig | None = None,
    reward_form: str = "decision",
    det_gain: float = 1.0,
    prevent_gain: float = 1.0,
    gate_fprs: tuple[float, ...] = (0.01, 0.03),
    val_stride: int = 1,
    eval_stride: int = 1,
    targets: list[str] | None = None,
    min_group_flows: int = 500,
    tag: str = "",
    device: str = "auto",
    ckpt_path: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, dict[str, Any]]:
    from nidsrl.rl.dqn import TorchLearner  # needs torch; imported lazily

    root = Path(root)
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {sorted(VARIANTS)}")
    seed_everything(seed)
    t_start = time.perf_counter()
    tc = train_cfg or TrainConfig()
    tc = TrainConfig(**{**tc.to_dict(), "double": VARIANTS[variant]["double"]})
    dev = resolve_device(device)
    keep = obs_keep_indices(drop_groups, keep_groups)
    run_hook = None
    if detector is None:
        data = make_data(root, source)
    else:
        if source.startswith("lodo_"):
            raise ValueError("--detector supports single-source training only")
        from nidsrl.experiments.scored_data import ScoredSourceData

        # fits the supervised detector on SOURCE TRAIN; train runs get out-of-fold scores
        data = ScoredSourceData(root, source, keep, detector, seed, log=log)
        keep = add_detector_column(keep)
        run_hook = data.attach_eval
    if reward_form == "per_window" and tc.gamma <= 0:
        raise ValueError("--reward-form per_window needs --gamma > 0 (gamma 0 ignores holds)")
    env_cfg = source_env_cfg(
        data.plan, inspect_windows, block_windows, fp_cost, reward_form=reward_form,
        gamma=tc.gamma, det_gain=det_gain, prevent_gain=prevent_gain,
    )  # fmt: skip
    pairs = source_pairs(root, source, targets)
    learner = TorchLearner(
        len(keep), hidden, VARIANTS[variant]["dueling"], lr=lr, tau=tau, device=dev
    )
    val_runs = data.runs("val", val_stride)
    best: dict[str, Any] = {}

    def validate(policy):
        return evaluate_loaded_runs(
            policy, val_runs, env_cfg=env_cfg, min_group_flows=min_group_flows
        )

    def on_best(rec):
        best["state"], best["epoch"] = learner.state(), rec["epoch"]
        if ckpt_path is not None:
            import torch

            Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({**best["state"], "keep": keep.tolist(), "source": source}, ckpt_path)

    log(f"[{variant}/{source}/s{seed}] device={dev} obs_dim={len(keep)} train_runs="
        f"{len(data.ids('train'))} val_runs={len(val_runs)}")  # fmt: skip
    history = train_dqn(
        learner, HostPairEnv(env_cfg), data.ids("train"), data.get("train"), tc,
        obs_dim=len(keep), keep=keep, seed=seed, validate=validate, on_best=on_best, log=log,
    )  # fmt: skip
    if "state" in best:
        learner.load(best["state"])
    else:
        log("  WARNING: no validation improvement recorded; using the last weights")

    thr = q_threshold_flat(learner.q_values, data.runs("val"), keep, env_cfg, fpr_target, seed)
    log(f"  calibrated threshold on attack_score(Q) = {thr:.4f} (source-val FPR {fpr_target})")
    train_min = (time.perf_counter() - t_start) / 60.0  # training + validation + calibration
    det_suffix = "-det" if detector is not None else ""
    policies = {
        "argmax": (QPolicy(learner.q_values, keep, eps=0.0), f"{variant}-mlp{det_suffix}"),
        "cal": (QThresholdPolicy(learner.q_values, thr, keep), f"{variant}-mlp{det_suffix}-cal"),
    }
    gate_thr: dict[str, tuple[float, float]] = {}
    if detector is not None:  # detector gates the alert, Q picks inspect vs block
        from nidsrl.experiments.scored_data import det_threshold

        for f in gate_fprs:
            dthr = det_threshold(data.runs("val"), f)
            key = f"gate{f * 100:g}"
            gate_thr[key] = (dthr, f)
            policies[key] = (
                DetGatedQPolicy(learner.q_values, dthr, keep),
                f"{variant}-mlp-det-gate{f * 100:g}",
            )
            log(f"  detector gate at source-val FPR {f}: threshold {dthr:.4f}")
    out = {}
    val_runs_all = data.runs("val")
    for key, (policy, model) in policies.items():
        # source-validation metrics for every policy, so variants can be compared without test
        val_rep = evaluate_loaded_runs(
            policy, val_runs_all, env_cfg=env_cfg, min_group_flows=min_group_flows, detection=True
        )
        t_eval = time.perf_counter()
        results = []
        for pair in pairs:
            log(f"  [{key}] evaluating {source} -> {pair['target']} ({pair['eval_set']})")
            results.append(
                evaluate_pair_rl(
                    policy, root, pair, env_cfg=env_cfg, min_group_flows=min_group_flows,
                    run_stride=eval_stride, run_hook=run_hook,
                )  # fmt: skip
            )
        eval_min = (time.perf_counter() - t_eval) / 60.0
        log(f"  [{key}] timing: train {train_min:.1f} min, evaluation {eval_min:.1f} min")
        out[key] = {
            "meta": {
                "kind": "rl_env",
                "model": model,
                "variant": ablation_tag(drop_groups, keep_groups, tag),
                "source": source,
                "seed": seed,
                "best_epoch": best.get("epoch"),
                "threshold": gate_thr[key][0] if key in gate_thr else (thr if key == "cal" else None),
                "fpr_target": gate_thr[key][1] if key in gate_thr else fpr_target,
                "reward_form": reward_form,
                "val": val_summary(val_rep),
                "detector": None if detector is None else detector.to_dict(),
                "n_obs_features": len(keep),
                "hidden": list(hidden),
                "lr": lr,
                "tau": tau,
                "train": tc.to_dict(),
                "env": {"inspect_windows": inspect_windows, "block_windows": block_windows,
                        "fp_cost": fp_cost},
                "reward": vars(env_cfg.reward) | {"action_cost": list(env_cfg.reward.action_cost)},
                "eval_stride": eval_stride,
                "timing": {"train_minutes": train_min, "eval_minutes": eval_min},
            },
            "history": history,
            "pairs": results,
        }
    return out
