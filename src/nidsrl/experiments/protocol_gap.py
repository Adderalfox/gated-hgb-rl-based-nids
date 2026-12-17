"""How much does the evaluation protocol change the detector's scores? (no torch)

Same detector, same features, same flow-weighted metrics; only the way groups are assigned to
train / validation / test changes:

    purged_runs    the project split: 30-minute runs, stratified, 5 minutes purged at the cuts
                   (every attack family appears in every split; ADR 0005)
    chronological  runs ordered by time: earliest runs train, then validation, latest test
                   (the strictest reference; attack families may only appear later)
    random_groups  all (window, pair) groups pooled and split at random, ignoring time and runs
                   (the group-level analogue of the usual random flow split; neighbouring windows
                   of the same pair and campaign land on both sides)

`shared_run_share` is the fraction of test groups whose run also contributes training groups, a
direct measure of how much of the test set sits next to training data.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nidsrl.data.scaling import load_scaler
from nidsrl.experiments.detector_compare import _per_category, _rates, category_auc
from nidsrl.experiments.pair_baseline import weighted_threshold_at_fpr
from nidsrl.experiments.rl_common import make_data
from nidsrl.rl.detector import static_columns, static_matrix
from nidsrl.rl.env import class_weights
from nidsrl.rl.obs import obs_keep_indices
from nidsrl.rl.rundata import load_run, run_ids
from nidsrl.utils.seed import seed_everything

PROTOCOLS = ("purged_runs", "chronological", "random_groups")
_SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def build_pool(root: Path, source: str, cols: np.ndarray) -> dict[str, np.ndarray]:
    """Every group of every run in the project split, with its run id and original split."""
    data = make_data(root, source)
    scaler = load_scaler(root / "scalers" / f"{source}.json")
    runs = []
    for split in ("train", "val", "test"):
        if split == "test":
            found = [
                load_run(root / source, data.plan, "test", rid, scaler)
                for rid in run_ids(root / source, data.plan, "test")
            ]
        else:
            found = data.runs(split)
        runs += [(split, r) for r in found if r.n_groups]
    return {
        "X": np.concatenate([static_matrix(r, cols) for _, r in runs]),
        "A": np.concatenate([r.g_A for _, r in runs]).astype(np.float64),
        "B": np.concatenate([r.g_B for _, r in runs]).astype(np.float64),
        "cats": np.concatenate([r.g_cats for _, r in runs]).astype(np.float64),
        "run": np.concatenate([np.full(r.n_groups, r.run_id) for _, r in runs]),
        "split": np.concatenate([np.full(r.n_groups, _SPLIT_CODE[s]) for s, r in runs]),
    }


def make_split(
    protocol: str,
    pool: dict[str, np.ndarray],
    seed: int,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> np.ndarray:
    """Split code (0 train, 1 val, 2 test) for every group under `protocol`."""
    n = len(pool["A"])
    if protocol == "purged_runs":
        return pool["split"].copy()
    if protocol == "chronological":
        ids, counts = np.unique(pool["run"], return_counts=True)  # ids ascend with time
        cum = np.cumsum(counts) / n
        run_code = np.where(
            cum <= fractions[0], 0, np.where(cum <= fractions[0] + fractions[1], 1, 2)
        )
        run_code[0] = 0
        lookup = dict(zip(ids.tolist(), run_code.tolist(), strict=True))
        return np.array([lookup[r] for r in pool["run"].tolist()])
    if protocol == "random_groups":
        rng = np.random.default_rng(seed)
        attack = (pool["A"] >= pool["B"]) & (pool["A"] > 0)
        code = np.zeros(n, dtype=np.int64)
        for cls in (True, False):  # stratify on the group label
            idx = rng.permutation(np.flatnonzero(attack == cls))
            a, b = int(len(idx) * fractions[0]), int(len(idx) * (fractions[0] + fractions[1]))
            code[idx[a:b]], code[idx[b:]] = 1, 2
        return code
    raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")


def evaluate_split(
    pool: dict[str, np.ndarray],
    code: np.ndarray,
    seed: int,
    *,
    fprs: tuple[float, ...],
    max_iter: int,
    benign_rate: float,
    learning_rate: float = 0.1,
) -> dict[str, Any]:
    """Fit on the train groups, choose thresholds on validation, report on test."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    X, A, B, cats = pool["X"], pool["A"], pool["B"], pool["cats"]
    tr, va, te = (np.flatnonzero(code == k) for k in range(3))
    plan = {"stats": {"train": {"attacks": float(A[tr].sum()), "flows": float((A + B)[tr].sum())}}}
    u_a, u_b = class_weights(plan, "train")
    attack = (A >= B) & (A > 0)
    rng = np.random.default_rng(seed)
    keep = attack[tr] | (rng.random(len(tr)) < benign_rate)  # same row selection as the detector
    fit = tr[keep]
    weight = np.log1p(u_a * A[fit] + u_b * B[fit]) * np.where(attack[fit], 1.0, 1.0 / benign_rate)
    est = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=learning_rate, early_stopping=False, random_state=seed
    )
    est.fit(X[fit], attack[fit].astype(np.int64), sample_weight=weight)
    s_va, s_te = est.predict_proba(X[va])[:, 1], est.predict_proba(X[te])[:, 1]
    row: dict[str, Any] = {
        "n_groups": {"train": len(tr), "val": len(va), "test": len(te)},
        "shared_run_share": float(np.isin(pool["run"][te], np.unique(pool["run"][tr])).mean()),
        "val_auc": float(roc_auc_score(attack[va], s_va)),
        "test_auc": float(roc_auc_score(attack[te], s_te)),
        "category_auc_test": category_auc(s_te, A[te], B[te], cats[te]),
        "budgets": {},
    }
    for f in fprs:
        thr = float(weighted_threshold_at_fpr(s_va, B[va], f))
        v_tpr, v_fpr = _rates(s_va, A[va], B[va], thr)
        t_tpr, t_fpr = _rates(s_te, A[te], B[te], thr)
        row["budgets"][str(f)] = {
            "thr": thr, "val_tpr": v_tpr, "val_fpr": v_fpr, "test_tpr": t_tpr, "test_fpr": t_fpr,
            "per_category": _per_category(cats[te], s_te > thr),
        }  # fmt: skip
    return row


def protocol_gap(
    root: str | Path,
    source: str,
    seed: int,
    *,
    protocols: tuple[str, ...] = PROTOCOLS,
    drop_groups: tuple[str, ...] = ("host_fingerprint",),
    keep_groups: tuple[str, ...] = (),
    fprs: tuple[float, ...] = (0.01, 0.03),
    max_iter: int = 200,
    benign_rate: float = 0.2,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    root = Path(root)
    seed_everything(seed)
    cols = static_columns(obs_keep_indices(drop_groups, keep_groups))
    pool = build_pool(root, source, cols)
    log(f"[protocol-gap/{source}/s{seed}] pooled {len(pool['A']):,} groups from the project split")
    rows = []
    for protocol in protocols:
        t0 = time.perf_counter()
        code = make_split(protocol, pool, seed)
        row = evaluate_split(
            pool, code, seed, fprs=fprs, max_iter=max_iter, benign_rate=benign_rate
        )
        row.update(protocol=protocol, minutes=(time.perf_counter() - t0) / 60.0)
        rows.append(row)
        log(f"  {protocol}: test AUC {row['test_auc']:.4f}")
    return {
        "meta": {"kind": "protocol_gap", "source": source, "seed": seed, "fprs": list(fprs),
                 "drop_groups": list(drop_groups), "n_groups": len(pool["A"])},
        "rows": rows,
    }  # fmt: skip


def gap_markdown(res: dict[str, Any]) -> str:
    m, rows = res["meta"], res["rows"]
    fprs = [str(f) for f in m["fprs"]]
    lines = [
        f"## Protocol gap: {m['source']} seed {m['seed']}",
        "",
        (
            "Same detector and features; only the train / val / test assignment differs. Rates "
            "are flow-weighted at thresholds chosen on each protocol's validation set."
        ),
        "",
        "| protocol | train / val / test groups | test groups sharing a run with train | val AUC "
        "| test AUC |" + "".join(f" test TPR @{f} (FPR) |" for f in fprs),
        "|---|---|---|---|---|" + "---|" * len(fprs),
    ]
    for r in rows:
        n = r["n_groups"]
        cells = "".join(
            f" {r['budgets'][f]['test_tpr']:.3f} ({r['budgets'][f]['test_fpr']:.3f}) |"
            for f in fprs
        )
        lines.append(
            f"| {r['protocol']} | {n['train']:,} / {n['val']:,} / {n['test']:,} "
            f"| {r['shared_run_share']:.2f} | {r['val_auc']:.4f} | {r['test_auc']:.4f} |{cells}"
        )
    f = fprs[-1]
    cats = sorted({c for r in rows for c in r["budgets"][f]["per_category"]})
    lines += [
        "",
        f"### Test recall per attack category at the {f} budget",
        "",
        "| category | " + " | ".join(r["protocol"] for r in rows) + " |",
        "|---|" + "---|" * len(rows),
    ]
    for c in cats:
        cells = " | ".join(
            f"{r['budgets'][f]['per_category'][c]['recall']:.3f}"
            if c in r["budgets"][f]["per_category"]
            else "-"
            for r in rows
        )
        lines.append(f"| {c} | {cells} |")
    return "\n".join(lines)
