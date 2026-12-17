"""Does extra label-free context make the detector better? (no torch)

Fits the same pair-window HGB with each context variant on SOURCE TRAIN only (final model, no
out-of-fold step) and reports, on source VALIDATION and TEST, the group-level ROC-AUC and the
flow-weighted TPR / FPR at thresholds chosen on validation for fixed benign-flow FPR budgets.
This isolates detector quality from the response environment.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nidsrl.data.scaling import load_scaler
from nidsrl.data.taxonomy import BENIGN, GROUPS
from nidsrl.experiments.pair_baseline import weighted_threshold_at_fpr
from nidsrl.experiments.rl_common import make_data
from nidsrl.rl.detector import CONTEXT_KINDS, DetectorBank, DetectorConfig, static_columns
from nidsrl.rl.env import class_weights
from nidsrl.rl.obs import obs_keep_indices
from nidsrl.rl.rundata import load_run, run_ids
from nidsrl.utils.seed import seed_everything


def _gather(bank: DetectorBank, runs, split: str):
    s, a, b, c = [], [], [], []
    for r in runs:
        if r.n_groups:
            s.append(bank.score(split, r))
            a.append(r.g_A.astype(np.float64))
            b.append(r.g_B.astype(np.float64))
            c.append(r.g_cats.astype(np.float64))
    return np.concatenate(s), np.concatenate(a), np.concatenate(b), np.concatenate(c)


def oracle_ceiling(runs) -> dict[str, dict[str, float]]:
    """Share of each attack category's flows that sit in attack-majority groups.

    Groups are labelled attack when attack flows are at least the benign flows, so this is the
    most recall ANY group-level detector can reach per category. A low value means the labelling
    unit, not the features, caps the recall (for example scan flows buried in benign-majority
    pair-windows).
    """
    a = np.concatenate([r.g_A for r in runs]).astype(np.float64)
    b = np.concatenate([r.g_B for r in runs]).astype(np.float64)
    cats = np.concatenate([r.g_cats for r in runs]).astype(np.float64)
    return _per_category(cats, (a >= b) & (a > 0))


def category_auc(s: np.ndarray, a: np.ndarray, b: np.ndarray, cats: np.ndarray) -> dict[str, float]:
    """Flow-weighted AUC of each attack category's groups against pure-benign groups.

    A group belongs to category c when it is attack-majority and c is its largest attack
    category. AUC near 0.5 means the scores cannot tell that category from benign traffic at
    all; a high AUC with low recall at a budget means the category is ranked above most benign
    traffic but not above the threshold.
    """
    from sklearn.metrics import roc_auc_score

    attack_idx = np.array([i for i, n in enumerate(GROUPS) if n != BENIGN])
    dom = attack_idx[cats[:, attack_idx].argmax(axis=1)]
    atk_major = (a >= b) & (a > 0)
    benign = a <= 0
    w_all = a + b
    out: dict[str, float] = {}
    for i in attack_idx:
        m = atk_major & (dom == i)
        if m.sum() == 0 or benign.sum() == 0:
            continue
        y = np.concatenate([np.ones(m.sum()), np.zeros(benign.sum())])
        out[GROUPS[i]] = float(
            roc_auc_score(
                y,
                np.concatenate([s[m], s[benign]]),
                sample_weight=np.concatenate([w_all[m], w_all[benign]]),
            )
        )
    return out


def _per_category(cats: np.ndarray, fire: np.ndarray) -> dict[str, dict[str, float]]:
    """Flow-weighted recall of each attack category (coarse taxonomy groups)."""
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(GROUPS):
        n = float(cats[:, i].sum())
        if name != BENIGN and n > 0:
            out[name] = {"n_flows": n, "recall": float(cats[fire, i].sum() / n)}
    return out


def _rates(s, a, b, thr):
    fire = s > thr
    return float(a[fire].sum() / max(a.sum(), 1)), float(b[fire].sum() / max(b.sum(), 1))


def compare_detectors(
    root: str | Path,
    source: str,
    seed: int,
    *,
    variants: tuple[str, ...] = CONTEXT_KINDS,
    drop_groups: tuple[str, ...] = ("host_fingerprint",),
    keep_groups: tuple[str, ...] = (),
    fprs: tuple[float, ...] = (0.01, 0.03),
    max_iter: int = 200,
    benign_rate: float = 0.2,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    root = Path(root)
    seed_everything(seed)
    data = make_data(root, source)
    cols = static_columns(obs_keep_indices(drop_groups, keep_groups))
    u_a, u_b = class_weights(data.plan, "train")
    runs = {sp: [r for r in data.runs(sp) if r.n_groups] for sp in ("train", "val")}
    scaler = load_scaler(root / "scalers" / f"{source}.json")  # test runs: same loader as eval
    runs["test"] = [
        r
        for r in (
            load_run(root / source, data.plan, "test", rid, scaler)
            for rid in run_ids(root / source, data.plan, "test")
        )
        if r.n_groups
    ]
    rows: list[dict[str, Any]] = []
    for kind in variants:
        t0 = time.perf_counter()
        cfg = DetectorConfig(max_iter=max_iter, benign_rate=benign_rate, context=kind)
        bank = DetectorBank(cols, cfg, u_a, u_b, seed)
        bank.fit([r.run_id for r in runs["train"]], {r.run_id: r for r in runs["train"]}.get,
                 log=lambda *_: None, oof=False)  # fmt: skip
        sv, av, bv, _ = _gather(bank, runs["val"], "val")
        st, at, bt, ct = _gather(bank, runs["test"], "test")
        s_tr, a_tr, b_tr, c_tr = _gather(bank, runs["train"], "train")  # in-sample: final model
        row: dict[str, Any] = {
            "context": kind,
            "n_features": int(bank.final.n_features_in_),
            "val_auc": float(roc_auc_score((av >= bv) & (av > 0), sv)),
            "test_auc": float(roc_auc_score((at >= bt) & (at > 0), st)),
            "per_category_auc": {
                "test": category_auc(st, at, bt, ct),
                "train": category_auc(s_tr, a_tr, b_tr, c_tr),
            },
            "budgets": {},
            "minutes": (time.perf_counter() - t0) / 60.0,
        }
        for f in fprs:
            thr = float(weighted_threshold_at_fpr(sv, bv, f))
            row["budgets"][str(f)] = {
                "thr": thr,
                "val_tpr": _rates(sv, av, bv, thr)[0],
                "val_fpr": _rates(sv, av, bv, thr)[1],
                "test_tpr": _rates(st, at, bt, thr)[0],
                "test_fpr": _rates(st, at, bt, thr)[1],
                "per_category": _per_category(ct, st > thr),
                "per_category_train": _per_category(c_tr, s_tr > thr),
            }
        rows.append(row)
        log(f"[detector-compare/{source}/s{seed}] {kind}: test AUC {row['test_auc']:.4f}")
    return {
        "meta": {"kind": "detector_compare", "source": source, "seed": seed,
                 "drop_groups": list(drop_groups), "fprs": list(fprs)},
        "oracle_ceiling": oracle_ceiling(runs["test"]),
        "rows": rows,
    }  # fmt: skip


def compare_markdown(res: dict[str, Any]) -> str:
    m = res["meta"]
    fprs = [str(f) for f in m["fprs"]]
    head = "| context | features | val AUC | test AUC |" + "".join(
        f" test TPR @{f} (FPR) |" for f in fprs
    )
    lines = [
        f"## Detector context comparison: {m['source']} seed {m['seed']}",
        "",
        (
            "Flow-weighted rates; thresholds chosen on source validation at the benign-flow FPR "
            "budget, rates reported on test."
        ),
        "",
        head,
        "|---|---|---|---|" + "---|" * len(fprs),
    ]
    for r in res["rows"]:
        cells = "".join(
            f" {r['budgets'][f]['test_tpr']:.3f} ({r['budgets'][f]['test_fpr']:.3f}) |"
            for f in fprs
        )
        lines.append(
            f"| {r['context']} | {r['n_features']} | {r['val_auc']:.4f} | "
            f"{r['test_auc']:.4f} |{cells}"
        )
    # which attack categories does each variant miss? (test recall at each budget)
    for f in fprs:
        cats = sorted({c for r in res["rows"] for c in r["budgets"][f]["per_category"]})
        if not cats:
            continue
        lines += [
            "",
            f"### Test recall per attack category at the {f} budget (flow-weighted)",
            "",
            "| category | test flows | " + " | ".join(r["context"] for r in res["rows"]) + " |",
            "|---|---|" + "---|" * len(res["rows"]),
        ]
        for c in cats:
            n = max(
                r["budgets"][f]["per_category"].get(c, {"n_flows": 0})["n_flows"]
                for r in res["rows"]
            )
            cells = " | ".join(
                f"{r['budgets'][f]['per_category'][c]['recall']:.3f}"
                if c in r["budgets"][f]["per_category"]
                else "-"
                for r in res["rows"]
            )
            lines.append(f"| {c} | {int(n):,} | {cells} |")
    for r in res["rows"]:
        auc, f = r["per_category_auc"], fprs[-1]
        lines += [
            "",
            (
                f"### Learnability, context={r['context']}: AUC of each category vs benign "
                f"groups, and recall at the {f} budget"
            ),
            "",
            "| category | test AUC | train AUC (in-sample) | test recall | train recall (in-sample) |",
            "|---|---|---|---|---|",
        ]
        for c in sorted(auc["test"]):
            te = r["budgets"][f]["per_category"].get(c, {}).get("recall")
            tr = r["budgets"][f]["per_category_train"].get(c, {}).get("recall")
            fmt = lambda v: "-" if v is None else f"{v:.3f}"
            lines.append(
                f"| {c} | {auc['test'][c]:.3f} | {fmt(auc['train'].get(c))} | {fmt(te)} | {fmt(tr)} |"
            )
    ceiling = res.get("oracle_ceiling") or {}
    if ceiling:
        lines += [
            "",
            "### Ceiling: share of each category's test flows inside attack-majority groups",
            "",
            "| category | test flows | ceiling recall |",
            "|---|---|---|",
        ]
        lines += [
            f"| {c} | {int(v['n_flows']):,} | {v['recall']:.3f} |" for c, v in ceiling.items()
        ]
    return "\n".join(lines)
