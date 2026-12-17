"""Operating-point frontier of a supervised detector + hand-tuned response rule (no torch).

Why: to justify RL in the host-pair MDP, the learned policy has to beat the best *tuned rule*
built on a supervised detector, not just one rule at one operating point. This module fits the
same pair-window gradient-boosting detector as `pair_baseline.py` once, then sweeps the rule's
two knobs:

    alert threshold (chosen by a source-validation false-positive budget)  x
    response (inspect 1 window, or block for k windows)

Every point is evaluated through the SAME environment and flow-level accounting as the RL agent
(`prevented_attack_share`, `collateral_benign_share`, macro-F1). The Pareto front is computed on
SOURCE VALIDATION; only the front (plus the default 1% / block-6 rule and the best validation
macro-F1 rule) is then scored on the test pairs, so nothing is selected on test data. Do-nothing
and oracle reference policies bound the achievable region.

Existing RL runs can be overlaid (`rl_overlay`): an RL point that some frontier point matches or
beats on both prevented and collateral does not justify RL on that metric pair.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nidsrl.experiments.pair_baseline import collect_groups, weighted_threshold_at_fpr
from nidsrl.experiments.rl_common import make_data, source_env_cfg, source_pairs
from nidsrl.rl.env import BLOCK, INSPECT, OBS_DIM
from nidsrl.rl.obs import obs_keep_indices
from nidsrl.rl.policy import ThresholdPolicy
from nidsrl.rl.rollout import (
    NeverPolicy,
    OraclePolicy,
    evaluate_loaded_runs,
    evaluate_pair_rl,
)
from nidsrl.utils.seed import seed_everything

DEFAULT_FPRS = (0.001, 0.003, 0.01, 0.03, 0.1)
DEFAULT_BLOCK_WINDOWS = (1, 3, 6, 12)
DEFAULT_RULE = ("block-6", 0.01)  # the rule used by scripts/run_pair_baseline.py


def rule_configs(block_windows: tuple[int, ...] = DEFAULT_BLOCK_WINDOWS):
    """(name, action, inspect_windows, block_windows) response rules to sweep."""
    cfgs = [
        ("inspect-1", INSPECT, 1, 6)
    ]  # block_windows is unused by an inspect-only rule
    cfgs += [(f"block-{k}", BLOCK, 1, int(k)) for k in block_windows]
    return cfgs


def pareto_mask(
    prevented: list[float | None], collateral: list[float | None]
) -> np.ndarray:
    """True where no other point prevents at least as much AND costs at most as much collateral
    (with one strict improvement). Points with a missing metric are never on the front."""
    p = np.array([np.nan if v is None else v for v in prevented], dtype=float)
    c = np.array([np.nan if v is None else v for v in collateral], dtype=float)
    ok = ~(np.isnan(p) | np.isnan(c))
    front = np.zeros(len(p), dtype=bool)
    for i in np.flatnonzero(ok):
        better = ok & (p >= p[i]) & (c <= c[i]) & ((p > p[i]) | (c < c[i]))
        front[i] = not better.any()
    return front


def dominated_by(
    prevented: float, collateral: float, points: list[tuple[float, float]]
) -> bool:
    """True if some (prevented, collateral) point matches or beats this one on both axes."""
    return any(p >= prevented and c <= collateral for p, c in points)


def _slim(report: dict[str, Any]) -> dict[str, Any]:
    b, r, rs = report["binary"], report["ranking"], report["response"]
    return {
        "macro_f1": b["macro_f1"],
        "tpr": b["tpr"],
        "fpr": b["fpr"],
        "roc_auc": r.get("roc_auc"),
        "prevented": rs["prevented_attack_share"],
        "collateral": rs["collateral_benign_share"],
        "alerted": rs["alerted_flow_share"],
        "det_tpr": (report.get("monitor_detection") or {}).get("binary", {}).get("tpr"),
        "det_fpr": (report.get("monitor_detection") or {}).get("binary", {}).get("fpr"),
    }


def _fit_detector(
    root: Path,
    source: str,
    seed: int,
    keep: np.ndarray,
    benign_rate: float,
    max_iter: int,
    log: Callable[[str], None],
):
    """Fit the pair-window HGB exactly like `run_pair_baseline`; return (est, data, val scores)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    data = make_data(root, source)
    env_cfg = source_env_cfg(data.plan, 1, 6)
    ua, ub = env_cfg.reward.u_a, env_cfg.reward.u_b
    full = np.arange(OBS_DIM)
    log(f"[frontier/{source}/s{seed}] collecting train/val pair-windows")
    x_all, a, b, ws = collect_groups(
        data.runs("train"), full, benign_rate, seed, env_cfg
    )
    xv_all, _av, bv, wv = collect_groups(data.runs("val"), full, 1.0, seed + 1, env_cfg)
    y = ((a >= b) & (a > 0)).astype(np.int64)
    weight = np.log1p(ua * a + ub * b) * ws
    log(f"  train groups={len(y):,} attack-majority={int(y.sum()):,}")
    est = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=0.1, early_stopping=False, random_state=seed
    )
    est.fit(x_all[:, keep], y, sample_weight=weight)
    sv = est.predict_proba(xv_all[:, keep])[:, 1]
    return est, data, sv, bv * wv


def run_policy_frontier(
    root: str | Path,
    source: str,
    seed: int,
    *,
    drop_groups: tuple[str, ...] = ("host_fingerprint",),
    keep_groups: tuple[str, ...] = (),
    fprs: tuple[float, ...] = DEFAULT_FPRS,
    block_windows: tuple[int, ...] = DEFAULT_BLOCK_WINDOWS,
    benign_rate: float = 0.2,
    max_iter: int = 200,
    saturated_below: float = 1e-3,
    fallback_threshold: float = 0.5,
    eval_stride: int = 1,
    min_group_flows: int = 500,
    test_all: bool = False,
    in_dataset_only: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    root = Path(root)
    seed_everything(seed)
    t0 = time.perf_counter()
    keep = obs_keep_indices(drop_groups, keep_groups)
    est, data, sv, bvw = _fit_detector(
        root, source, seed, keep, benign_rate, max_iter, log
    )

    def score_fn(obs: np.ndarray) -> np.ndarray:
        return est.predict_proba(obs)[:, 1]

    pairs = source_pairs(root, source, None)
    if in_dataset_only:
        pairs = [p for p in pairs if p["kind"] == "in_dataset"]
        if not pairs:
            raise ValueError(f"No in-dataset pair for {source!r}")
    val_runs = data.runs("val")

    # thresholds from the validation FPR budget (never from target data)
    thresholds: list[tuple[float, float, float]] = []  # (fpr_target, thr_fpr, thr)
    seen: set[float] = set()
    for f in fprs:
        thr_fpr = weighted_threshold_at_fpr(sv, bvw, f)
        thr = thr_fpr if thr_fpr >= saturated_below else fallback_threshold
        if thr in seen:  # saturated budgets collapse to the same rule
            continue
        seen.add(thr)
        thresholds.append((f, thr_fpr, thr))
    log(
        f"  {len(thresholds)} distinct thresholds x {len(rule_configs(block_windows))} responses"
    )

    points: list[dict[str, Any]] = []
    for name, action, iw, bw in rule_configs(block_windows):
        env_cfg = source_env_cfg(data.plan, iw, bw)
        for f, thr_fpr, thr in thresholds:
            policy = ThresholdPolicy(score_fn, thr, action, keep)
            val = evaluate_loaded_runs(policy, val_runs, env_cfg=env_cfg,
                                       min_group_flows=min_group_flows)  # fmt: skip
            points.append({
                "rule": name, "action": "block" if action == BLOCK else "inspect",
                "inspect_windows": iw, "block_windows": bw, "fpr_target": f,
                "threshold": thr, "threshold_fpr_quantile": thr_fpr,
                "val": _slim(val), "test": None, "tags": [],
            })  # fmt: skip
        log(f"  [{name}] validation sweep done")

    front = pareto_mask([p["val"]["prevented"] for p in points],
                        [p["val"]["collateral"] for p in points])  # fmt: skip
    best_f1 = int(np.argmax([p["val"]["macro_f1"] or -1.0 for p in points]))
    for i, p in enumerate(points):
        p["on_val_front"] = bool(front[i])
        if i == best_f1:
            p["tags"].append("best_val_macro_f1")
        if p["rule"] == DEFAULT_RULE[0] and p["fpr_target"] == DEFAULT_RULE[1]:
            p["tags"].append("default_rule")

    def eval_test(policy, env_cfg) -> dict[str, Any]:
        outs = [
            _slim(evaluate_pair_rl(policy, root, pair, env_cfg=env_cfg,
                                   min_group_flows=min_group_flows, run_stride=eval_stride))
            | {"target": pair["target"], "eval_set": pair["eval_set"]}
            for pair in pairs
        ]  # fmt: skip
        return outs[0] if len(outs) == 1 else {"pairs": outs}

    n_test = 0
    for p in points:
        if test_all or p["on_val_front"] or p["tags"]:
            env_cfg = source_env_cfg(
                data.plan, p["inspect_windows"], p["block_windows"]
            )
            action = BLOCK if p["action"] == "block" else INSPECT
            p["test"] = eval_test(
                ThresholdPolicy(score_fn, p["threshold"], action, keep), env_cfg
            )
            n_test += 1
    log(f"  test-evaluated {n_test}/{len(points)} points (val front + tagged)")

    refs: dict[str, Any] = {}
    for label, pol, (iw, bw) in (
        ("never", NeverPolicy(), (1, 6)),
        ("oracle-majority-block-6", OraclePolicy("majority", BLOCK), (1, 6)),
        ("oracle-majority-inspect-1", OraclePolicy("majority", INSPECT), (1, 6)),
    ):
        cfg = source_env_cfg(data.plan, iw, bw)
        refs[label] = {
            "val": _slim(evaluate_loaded_runs(pol, val_runs, env_cfg=cfg,
                                              min_group_flows=min_group_flows)),
            "test": eval_test(pol, cfg),
        }  # fmt: skip

    return {
        "meta": {
            "kind": "policy_frontier", "model": "hgb-pair-frontier", "source": source,
            "seed": seed, "eval_stride": eval_stride, "benign_rate": benign_rate,
            "n_obs_features": len(keep), "drop_groups": list(drop_groups),
            "keep_groups": list(keep_groups), "fprs": list(fprs),
            "block_windows": list(block_windows),
            "minutes": (time.perf_counter() - t0) / 60.0,
        },
        "points": points,
        "references": refs,
    }  # fmt: skip


def rl_overlay(
    runs_dir: str | Path,
    source: str,
    exclude: tuple[str, ...] = ("quick", "temporal_grid"),
    include: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """In-dataset test metrics (mean over seeds) of existing `rl_env` runs, per model.

    Models whose label contains any `exclude` substring (short smoke runs, the temporal grid)
    are skipped; pass `exclude=()` to keep everything. If `include` is given, only models whose
    label contains one of its substrings are listed. Columns that older runs lack (detection-only
    rates, source-validation metrics) are None.
    """
    from nidsrl.eval.report import collect_results

    df = collect_results(runs_dir, kind="rl_env")
    if df.empty:
        return []
    df = df[
        (df["source"] == source)
        & (df["target"] == source)
        & (df["kind"] == "in_dataset")
    ]
    # one row per model and seed: collect_results lists runs in timestamp order, so keep the
    # latest (a smoke run and the full run of the same seed must not be averaged together)
    df = df.drop_duplicates(["model", "seed"], keep="last")
    out = []
    for model, g in df.groupby("model", sort=True):
        if any(x in model for x in exclude):
            continue
        if include and not any(x in model for x in include):
            continue

        def mean(col: str, g=g) -> float | None:
            if col not in g or g[col].dropna().empty:
                return None
            return float(g[col].astype(float).mean())

        out.append({
            "model": model, "n_seeds": int(g["seed"].nunique()),
            "macro_f1": float(g["macro_f1"].mean()), "tpr": float(g["tpr"].mean()),
            "fpr": float(g["fpr"].mean()),
            "prevented": float(g["prevented"].mean()),
            "collateral": float(g["collateral"].mean()),
            "det_tpr": mean("det_tpr"), "det_fpr": mean("det_fpr"),
            "val_f1": mean("val_macro_f1"), "val_prevented": mean("val_prevented"),
            "val_collateral": mean("val_collateral"),
        })  # fmt: skip
    return out


def _test_metrics(p: dict[str, Any]) -> dict[str, Any] | None:
    t = p.get("test")
    return t if t and "macro_f1" in t else None


def frontier_markdown(
    result: dict[str, Any], overlay: list[dict[str, Any]] | None = None
) -> str:
    """Tables: val-front points scored on test, references, and the RL overlay verdict."""
    m = result["meta"]
    f3 = lambda v: "-" if v is None else f"{v:.3f}"
    lines = [
        f"## Policy frontier: {m['source']} seed {m['seed']} (eval stride {m['eval_stride']})",
        "",
        (
            "Rule = supervised pair-window HGB, alert above a validation-FPR threshold, then "
            "inspect/block. Test columns exist only for points on the VALIDATION Pareto front "
            "(prevented up, collateral down) or tagged."
        ),
        "",
        (
            "| rule | FPR budget | thr | val F1 | val prev | val coll | test F1 | test TPR "
            "| test FPR | test prev | test coll | tags |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    shown = [p for p in result["points"] if _test_metrics(p)]
    for p in sorted(shown, key=lambda p: (p["rule"], p["fpr_target"])):
        v, t = p["val"], p["test"]
        tags = ", ".join(p["tags"] + (["val-front"] if p["on_val_front"] else []))
        lines.append(
            f"| {p['rule']} | {p['fpr_target']} | {p['threshold']:.4f} | {f3(v['macro_f1'])} "
            f"| {f3(v['prevented'])} | {f3(v['collateral'])} | {f3(t['macro_f1'])} "
            f"| {f3(t['tpr'])} | {f3(t['fpr'])} | {f3(t['prevented'])} "
            f"| {f3(t['collateral'])} | {tags} |"
        )
    lines += [
        "",
        "References (test): ",
        "",
        "| policy | F1 | prevented | collateral |",
        "|---|---|---|---|",
    ]
    for name, r in result["references"].items():
        t = r["test"]
        if "macro_f1" in t:
            lines.append(
                f"| {name} | {f3(t['macro_f1'])} | {f3(t['prevented'])} | {f3(t['collateral'])} |"
            )
    if overlay:
        pts = [(t["prevented"], t["collateral"]) for p in shown if (t := _test_metrics(p))
               and t["prevented"] is not None and t["collateral"] is not None]  # fmt: skip
        lines += [
            "",
            (
                "Existing RL-environment runs vs the frontier (in-dataset test, mean over seeds; "
                "runs made with a different eval stride are not exactly comparable):"
            ),
            "",
            (
                "| model | seeds | F1 | prevented | collateral | detection-only TPR / FPR "
                "| val F1 / prev / coll | matched or beaten by a frontier rule? |"
            ),
            "|---|---|---|---|---|---|---|---|",
        ]
        for o in overlay:
            verdict = (
                "yes" if dominated_by(o["prevented"], o["collateral"], pts) else "no"
            )
            lines.append(
                f"| {o['model']} | {o['n_seeds']} | {f3(o['macro_f1'])} | {f3(o['prevented'])} "
                f"| {f3(o['collateral'])} | {f3(o.get('det_tpr'))} / {f3(o.get('det_fpr'))} "
                f"| {f3(o.get('val_f1'))} / {f3(o.get('val_prevented'))} / "
                f"{f3(o.get('val_collateral'))} | {verdict} |"
            )
    return "\n".join(lines)
