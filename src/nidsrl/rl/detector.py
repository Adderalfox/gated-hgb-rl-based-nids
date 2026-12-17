"""Supervised pair-window detector whose score is shown to the response agent (no torch).

Option-1 design: detection is a supervised problem and the RL agent only decides the
RESPONSE (monitor / inspect / block). The detector sees the same per-group features the agent
already sees (mean | max | log flow count) and returns P(attack-majority) for each
(window, host-pair) group. The score is a function of that group only, so it can be computed
once per run and attached as `RunData.g_det`.

Leakage control. The agent trains on TRAIN runs. If those runs were scored by a detector fitted
on them, the scores would be over-confident and the agent would learn to trust a signal that
does not exist on val/test. So train runs are scored OUT-OF-FOLD: runs are split into K
contiguous blocks of run ids, and each block is scored by a model that never saw it. Val, test
and transfer runs are scored by the final model fitted on all train runs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from nidsrl.rl.env import N_CONT
from nidsrl.rl.rundata import N_FEATURES, N_PORT_FEATURES, RunData

STATIC_COLS = N_FEATURES + N_CONT + 1  # observation columns before the history block


CONTEXT_KINDS = ("none", "temporal", "host", "both", "ports", "all")
N_TEMPORAL_SCALARS = 6
N_HOST = 4


@dataclass
class DetectorConfig:
    folds: int = 4
    max_iter: int = 200
    learning_rate: float = 0.1
    benign_rate: float = 0.2  # keep this share of non-attack-majority groups (re-weighted)
    # Extra label-free, action-free context for the detector (see `context_features`):
    # "temporal" = the pair's own past windows, "host" = same-window fan-out / fan-in counts,
    # "ports" = port / target diversity (scan signals), "both" = temporal + host, "all" = all three.
    context: str = "none"

    def __post_init__(self) -> None:
        if self.context not in CONTEXT_KINDS:
            raise ValueError(f"context must be one of {CONTEXT_KINDS}, got {self.context!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def static_columns(keep: np.ndarray) -> np.ndarray:
    """Kept observation columns that depend on the group alone (no action history)."""
    keep = np.asarray(keep, dtype=np.int64)
    return keep[keep < STATIC_COLS]


def temporal_features(run: RunData, mean_cols: np.ndarray) -> np.ndarray:
    """Each group's own pair history, from PAST windows only: (G, 6 + len(mean_cols)).

    Columns: has_prev, gap to the previous group /30 (capped), previous log-count /10, change in
    log-count /10, groups in the last 6 windows /6, log1p(groups so far)/5, then the mean of the
    previous three groups' mean features (within 12 windows). Uses no labels and no actions.
    """
    G = run.n_groups
    out = np.zeros((G, N_TEMPORAL_SCALARS + len(mean_cols)), dtype=np.float32)
    if G == 0:
        return out
    o = run.order_pw
    pair, win = run.g_pair[o], run.g_win[o]
    logn = np.log1p(run.g_n[o].astype(np.float64))
    mean = run.g_mean[o][:, mean_cols].astype(np.float64)
    idx = np.arange(G)
    new = np.concatenate([[True], pair[1:] != pair[:-1]])
    rank = idx - np.maximum.accumulate(np.where(new, idx, 0))
    recent = np.zeros(G)
    hist_sum = np.zeros((G, len(mean_cols)))
    hist_cnt = np.zeros(G)
    for j in range(1, min(6, G - 1) + 1):
        same = np.zeros(G, dtype=bool)
        same[j:] = pair[j:] == pair[:-j]
        dw = np.zeros(G)
        dw[j:] = win[j:] - win[:-j]
        recent += same & (dw <= 6)
        if j <= 3:
            ok = same & (dw <= 12)
            shifted = np.zeros_like(hist_sum)
            shifted[j:] = mean[:-j]
            hist_sum += np.where(ok[:, None], shifted, 0.0)
            hist_cnt += ok
    has_prev = ~new
    gap = np.zeros(G)
    gap[1:] = win[1:] - win[:-1]
    prev_logn = np.zeros(G)
    prev_logn[1:] = logn[:-1]
    feat = np.zeros_like(out, dtype=np.float64)
    feat[:, 0] = has_prev
    feat[:, 1] = np.where(has_prev, np.minimum(gap, 30.0) / 30.0, 0.0)
    feat[:, 2] = np.where(has_prev, prev_logn / 10.0, 0.0)
    feat[:, 3] = np.where(has_prev, (logn - prev_logn) / 10.0, 0.0)
    feat[:, 4] = recent / 6.0
    feat[:, 5] = np.log1p(rank) / 5.0
    feat[:, N_TEMPORAL_SCALARS:] = hist_sum / np.maximum(hist_cnt, 1.0)[:, None]
    out[o] = feat.astype(np.float32)
    return out


def host_features(run: RunData) -> np.ndarray:
    """Same-window host context, (G, 4): log fan-out of the source, fan-in of the destination,
    and the log flow volume of each. Counts only, no host identities."""
    G = run.n_groups
    out = np.zeros((G, N_HOST), dtype=np.float32)
    if G == 0:
        return out
    n_hosts = int(max(run.pair_src.max(), run.pair_dst.max())) + 1
    flows = run.g_n.astype(np.float64)
    for col, host in ((0, run.pair_src[run.g_pair]), (1, run.pair_dst[run.g_pair])):
        key = run.g_win.astype(np.int64) * n_hosts + host.astype(np.int64)
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        vol = np.bincount(inv, weights=flows)
        out[:, col] = np.log1p(cnt[inv]) / 5.0
        out[:, 2 + col] = np.log1p(vol[inv]) / 10.0
    return out


def ports_features(run: RunData) -> np.ndarray:
    """Port / target diversity per group (`RunData.g_ports`), (G, 5)."""
    if run.g_ports is None:
        if run.n_groups == 0:
            return np.zeros((0, N_PORT_FEATURES), dtype=np.float32)
        raise ValueError("context 'ports'/'all' needs runs loaded with port metadata (g_ports)")
    return run.g_ports.astype(np.float32)


def context_features(run: RunData, mean_cols: np.ndarray, kind: str) -> np.ndarray:
    """Context columns for `kind` (see `CONTEXT_KINDS`); empty for "none"."""
    parts = []
    if kind in ("temporal", "both", "all"):
        parts.append(temporal_features(run, mean_cols))
    if kind in ("host", "both", "all"):
        parts.append(host_features(run))
    if kind in ("ports", "all"):
        parts.append(ports_features(run))
    if not parts:
        return np.zeros((run.n_groups, 0), dtype=np.float32)
    return np.concatenate(parts, axis=1)


def static_matrix(run: RunData, cols: np.ndarray, context: str = "none") -> np.ndarray:
    """[mean | max | log1p(count)/10] of a run's groups, restricted to `cols` (same as env obs),
    followed by the optional context columns (`DetectorConfig.context`)."""
    x = np.concatenate(
        [run.g_mean, run.g_max, (np.log1p(run.g_n) / 10.0).astype(np.float32)[:, None]], axis=1
    )
    x = x[:, cols].astype(np.float32)
    if context == "none":
        return x
    mean_cols = np.asarray(cols)[np.asarray(cols) < N_FEATURES]
    return np.concatenate([x, context_features(run, mean_cols, context)], axis=1)


def _training_rows(run: RunData, cols: np.ndarray, u_a: float, u_b: float, rate: float,
                   rng: np.random.Generator, context: str = "none"):  # fmt: skip
    """Same row selection and weights as the supervised pair baseline."""
    a, b = run.g_A.astype(np.float64), run.g_B.astype(np.float64)
    attack = (a >= b) & (a > 0)
    sel = attack | (rng.random(run.n_groups) < rate)
    x = static_matrix(run, cols, context)[sel]
    y = attack[sel].astype(np.int64)
    w = np.log1p(u_a * a[sel] + u_b * b[sel]) * np.where(attack[sel], 1.0, 1.0 / rate)
    return x, y, w


class DetectorBank:
    """K out-of-fold detectors for train runs plus a final detector for everything else."""

    def __init__(
        self,
        cols: np.ndarray,
        cfg: DetectorConfig,
        u_a: float,
        u_b: float,
        seed: int = 0,
    ) -> None:
        self.cols, self.cfg, self.u_a, self.u_b, self.seed = cols, cfg, u_a, u_b, seed
        self.fold_of: dict[int, int] = {}
        self.trained_on: list[list[int]] = []  # run ids each fold model was fitted on
        self.models: list[Any] = []
        self.final: Any = None
        self.ready = False

    def _fit_model(self, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]):
        from sklearn.ensemble import HistGradientBoostingClassifier

        x = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        w = np.concatenate([p[2] for p in parts])
        if y.min() == y.max():
            raise ValueError("Detector training rows contain a single class")
        est = HistGradientBoostingClassifier(
            max_iter=self.cfg.max_iter, learning_rate=self.cfg.learning_rate,
            early_stopping=False, random_state=self.seed,
        )  # fmt: skip
        return est.fit(x, y, sample_weight=w)

    def fit(
        self,
        train_ids: list[int],
        load_run: Callable[[int], RunData],
        log: Callable[[str], None] = print,
        oof: bool = True,
    ) -> DetectorBank:
        """Fit the out-of-fold models (unless `oof=False`) and the final model on all train runs."""
        ids = sorted(int(i) for i in train_ids)
        k = min(max(self.cfg.folds, 2), len(ids))
        if len(ids) < 2:
            raise ValueError("Need at least two train runs for out-of-fold detector scores")
        chunks = np.array_split(np.arange(len(ids)), k)
        self.fold_of = {ids[i]: f for f, ch in enumerate(chunks) for i in ch}
        rng = np.random.default_rng(self.seed)
        rows: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for rid in ids:
            run = load_run(rid)
            if run.n_groups:
                rows[rid] = _training_rows(
                    run, self.cols, self.u_a, self.u_b, self.cfg.benign_rate, rng, self.cfg.context
                )
        log(f"[detector] {len(rows)} train runs with data, {k} folds, {len(self.cols)} features")
        self.models, self.trained_on = [], []
        if not oof:
            self.fold_of = {}
            k = 0
        for f in range(k):
            used = [r for r in rows if self.fold_of[r] != f]
            self.trained_on.append(used)
            self.models.append(self._fit_model([rows[r] for r in used]))
            log(f"[detector] fold {f + 1}/{k} fitted on {len(used)} runs")
        self.final = self._fit_model(list(rows.values()))
        log("[detector] final model fitted on all train runs")
        self.ready = True
        return self

    def score(self, split: str, run: RunData) -> np.ndarray:
        """Train runs get their out-of-fold model; every other run gets the final model."""
        if not self.ready:
            raise RuntimeError("DetectorBank.fit() has not been called")
        if run.n_groups == 0:
            return np.zeros(0, dtype=np.float32)
        model = self.final
        if split == "train" and run.run_id in self.fold_of:
            model = self.models[self.fold_of[run.run_id]]
        p = model.predict_proba(static_matrix(run, self.cols, self.cfg.context))[:, 1]
        return p.astype(np.float32)

    def attach(self, split: str, run: RunData) -> RunData:
        run.g_det = self.score(split, run)
        return run
