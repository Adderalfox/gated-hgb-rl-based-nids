"""Rollouts and flow-level evaluation of policies in the host-pair environment.

A policy implements `act(obs, env) -> (actions, scores)`: one action (0 monitor,
1 inspect, 2 block) and one continuous attack score per active pair. Learned policies
use only `obs`; the oracle policies below also read ground truth through `env` and exist
for diagnostics only.

Flow-level accounting (comparable with the supervised baselines): every flow inherits the
alert state of its entity-window. A flow is alerted if its pair's action in that window was
not monitor, or if the pair was held (inspected/blocked) when the flow occurred. Held
attack flows therefore count as detected and held benign flows as false alarms.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from nidsrl.data.scaling import load_scaler
from nidsrl.data.splits import load_plan
from nidsrl.data.taxonomy import BENIGN, GROUPS
from nidsrl.eval.metrics import (
    binary_report_from_counts,
    group_report_weighted,
    ranking_report_weighted,
)
from nidsrl.rl.env import BLOCK, EnvConfig, HostPairEnv, RunResult
from nidsrl.rl.rundata import RunData, load_run, run_ids


class Policy(Protocol):
    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]: ...


class NeverPolicy:
    """Always monitor (no response): the do-nothing reference."""

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        n = len(obs["gids"])
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.float32)


class OraclePolicy:
    """Diagnostic oracle: acts on ground truth. rule 'any' = any attack flow in the window;
    'majority' = attack flows at least as many as benign. Never use for reported results."""

    def __init__(self, rule: str = "any", action: int = BLOCK) -> None:
        if rule not in ("any", "majority"):
            raise ValueError("rule must be 'any' or 'majority'")
        self.rule, self.action = rule, action

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        a, b = env.current_labels()
        flag = (a > 0) if self.rule == "any" else ((a >= b) & (a > 0))
        score = (a / np.maximum(a + b, 1)).astype(np.float32)
        return np.where(flag, self.action, 0).astype(np.int64), score


def rollout_run(
    env: HostPairEnv,
    run: RunData,
    policy: Policy,
    on_transitions: Callable[[dict[str, np.ndarray]], None] | None = None,
) -> RunResult:
    """Play one run to the end and return its per-group results."""
    env.reset(run)
    while not env.done:
        obs = env.observe()
        if on_transitions is not None and obs["transitions"] is not None:
            on_transitions(obs["transitions"])
        actions, scores = policy.act(obs, env)
        env.step(actions, scores)
    result = env.finish()
    if on_transitions is not None and len(result.final_transitions["a"]):
        on_transitions(result.final_transitions)
    return result


def summarize_results(
    results: list[RunResult],
    shared: list[str] | None = None,
    unseen: list[str] | None = None,
    min_group_flows: int = 500,
    monitor_results: list[RunResult] | None = None,
) -> dict[str, Any]:
    """Flow-level metrics and response metrics from per-group results of several runs.

    `monitor_results` are the same runs rolled out with every hold switched off (see
    `monitor_rollouts`); they give `monitor_detection`, detection quality over ALL groups.
    """
    alert = np.concatenate([r.alert for r in results])
    score = np.concatenate([r.score for r in results])
    held = np.concatenate([r.held for r in results])
    A = np.concatenate([r.A for r in results]).astype(np.float64)
    B = np.concatenate([r.B for r in results]).astype(np.float64)
    cats = np.concatenate([r.cats for r in results])
    total = A + B

    binary = binary_report_from_counts(
        float((A * alert).sum()),
        float((B * alert).sum()),
        float((A * ~alert).sum()),
        float((B * ~alert).sum()),
    )
    response = {
        "prevented_attack_share": float((A * held).sum() / A.sum()) if A.sum() else None,
        "collateral_benign_share": float((B * held).sum() / B.sum()) if B.sum() else None,
        "alerted_flow_share": float((total * alert).sum() / total.sum()) if total.sum() else None,
        "n_decisions": int(sum(r.n_decisions for r in results)),
        "n_inspect": int(sum(r.n_inspect for r in results)),
        "n_block": int(sum(r.n_block for r in results)),
    }
    return {
        "n_flows": int(total.sum()),
        "binary": binary,
        "monitor_detection": (
            None
            if monitor_results is None
            else _monitor_detection(monitor_results, min_group_flows)
        ),
        "ranking": ranking_report_weighted(score, A, B),
        "groups": group_report_weighted(alert, cats, shared or [], unseen or [], min_group_flows),
        "response": response,
    }


def val_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Compact source-validation metrics stored in `meta["val"]` (response and detection-only)."""
    b, rs = report["binary"], report["response"]
    d = (report.get("monitor_detection") or {}).get("binary", {})
    return {
        "macro_f1": b["macro_f1"],
        "tpr": b["tpr"],
        "fpr": b["fpr"],
        "prevented": rs["prevented_attack_share"],
        "collateral": rs["collateral_benign_share"],
        "det_tpr": d.get("tpr"),
        "det_fpr": d.get("fpr"),
        "det_macro_f1": d.get("macro_f1"),
        "roc_auc": report["ranking"].get("roc_auc"),
    }


def monitor_rollouts(
    policy: Policy, runs: list[RunData], env_cfg: EnvConfig | None
) -> list[RunResult]:
    """Roll the policy out with every hold switched off: it decides on EVERY group.

    `binary` in the summary credits held flows with their pair's alert (response accounting).
    Detection alone needs the policy's decision on each group regardless of earlier holds; scoring
    only the groups left undecided would drop exactly the pairs that were detected and held, which
    biases the rates downward. The observation history differs from the real closed loop (no
    holds), so this measures the policy as a monitor.
    """
    cfg = replace(env_cfg or EnvConfig(), inspect_windows=0, block_windows=0)
    env = HostPairEnv(cfg)
    return [rollout_run(env, r, policy) for r in runs if r.n_groups > 0]


def _monitor_detection(results: list[RunResult], min_group_flows: int) -> dict[str, Any]:
    cat = lambda f: np.concatenate([getattr(r, f) for r in results])
    return detection_report(
        cat("alert"), cat("held"), cat("A").astype(np.float64),
        cat("B").astype(np.float64), cat("cats"), min_group_flows,
    )  # fmt: skip


def detection_report(
    alert: np.ndarray,
    held: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    cats: np.ndarray,
    min_group_flows: int = 500,
) -> dict[str, Any]:
    """Binary and per-category recall over the groups that were decided (not held).

    Called on monitoring-mode results, where nothing is held, so every group is scored by its own
    alert. Calling it on a normal rollout would score only the groups left undecided.
    """
    decided = ~np.asarray(held, dtype=bool)
    al = np.asarray(alert, dtype=bool)[decided]
    a, b = A[decided], B[decided]
    total = float((A + B).sum())
    out: dict[str, Any] = {
        "n_decided_groups": int(decided.sum()),
        "decided_flow_share": float((a + b).sum() / total) if total else None,
    }
    out["binary"] = binary_report_from_counts(
        float(a[al].sum()), float(b[al].sum()), float(a[~al].sum()), float(b[~al].sum())
    )
    others = [g for g in GROUPS if g != BENIGN]
    per_cat = group_report_weighted(al, cats[decided], others, [], min_group_flows)
    out["per_category_recall"] = per_cat["shared"]
    return out


def evaluate_loaded_runs(
    policy: Policy,
    runs: list[RunData],
    *,
    env_cfg: EnvConfig | None = None,
    shared: list[str] | None = None,
    unseen: list[str] | None = None,
    min_group_flows: int = 500,
    detection: bool = False,
) -> dict[str, Any]:
    """Evaluate a policy on already loaded runs (used for validation during training).

    `detection=True` adds `monitor_detection` (a second, hold-free rollout; off by default
    because training validation calls this every epoch).
    """
    env = HostPairEnv(env_cfg)
    results = [rollout_run(env, r, policy) for r in runs if r.n_groups > 0]
    if not results:
        raise ValueError("No runs with data to evaluate")
    mon = monitor_rollouts(policy, runs, env_cfg) if detection else None
    return {
        "runs": len(results),
        **summarize_results(results, shared, unseen, min_group_flows, monitor_results=mon),
    }


def evaluate_pair_rl(
    policy: Policy,
    root: str | Path,
    pair: dict[str, Any],
    *,
    env_cfg: EnvConfig | None = None,
    min_group_flows: int = 500,
    run_stride: int = 1,
    window_s: int = 10,
    run_hook: Callable[[str, RunData], RunData] | None = None,
    detection: bool = True,
) -> dict[str, Any]:
    """Evaluate a policy on one protocol pair with the SOURCE scaler (zero-shot for transfer).

    run_stride > 1 evaluates every k-th run (quick development passes; use 1 for results).
    `run_hook(eval_set, run)` may return the run with extra per-group data attached (e.g. the
    supervised detector scores); it never sees labels beyond what the run already holds.
    """
    root = Path(root)
    scaler = load_scaler(root / "scalers" / f"{pair['source']}.json")
    plan = load_plan(root / "splits" / f"{pair['target']}.json")
    target_dir = root / pair["target"]
    ids = run_ids(target_dir, plan, pair["eval_set"])[::run_stride]

    env = HostPairEnv(env_cfg)
    results = []
    monitor: list[RunResult] = []
    t0 = time.perf_counter()
    for rid in ids:
        run = load_run(target_dir, plan, pair["eval_set"], rid, scaler, window_s)
        if run.n_groups == 0:
            continue
        if run_hook is not None:
            run = run_hook(pair["eval_set"], run)
        results.append(rollout_run(env, run, policy))
        if detection:
            monitor.extend(monitor_rollouts(policy, [run], env_cfg))
    seconds = time.perf_counter() - t0
    if not results:
        raise ValueError(f"No data to evaluate for {pair['source']} -> {pair['target']}")
    summary = summarize_results(
        results, pair["shared_groups"], pair["unseen_groups"], min_group_flows,
        monitor_results=monitor if detection else None,
    )  # fmt: skip
    return {
        "source": pair["source"],
        "target": pair["target"],
        "kind": pair["kind"],
        "eval_set": pair["eval_set"],
        "runs": len(results),
        "seconds": seconds,
        **summary,
    }
