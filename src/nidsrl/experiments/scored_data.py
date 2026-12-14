"""SourceData whose runs carry supervised detector scores (`RunData.g_det`).

Drop-in replacement for `SourceData` (same `runs`/`get`/`ids` interface). The detector is fitted
once at construction on the SOURCE TRAIN runs (out-of-fold scores for train runs, a final model
for everything else; see `nidsrl.rl.detector`). `attach_eval` is the hook for evaluation runs
that are loaded outside this class (`evaluate_pair_rl(run_hook=...)`).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from nidsrl.experiments.pair_baseline import weighted_threshold_at_fpr
from nidsrl.experiments.rl_common import SourceData
from nidsrl.rl.detector import DetectorBank, DetectorConfig, static_columns
from nidsrl.rl.env import class_weights, det_feature
from nidsrl.rl.rundata import RunData


def det_threshold(val_runs: list[RunData], fpr: float) -> float:
    """Threshold on the detector observation column at a flow-weighted validation FPR budget."""
    runs = [r for r in val_runs if r.n_groups and r.g_det is not None]
    if not runs:
        raise ValueError("det_threshold needs validation runs that carry detector scores")
    s = np.concatenate([det_feature(r.g_det) for r in runs])
    b = np.concatenate([r.g_B.astype(np.float64) for r in runs])
    return float(weighted_threshold_at_fpr(s, b, fpr))


class ScoredSourceData(SourceData):
    def __init__(
        self,
        root: Path,
        source: str,
        keep: np.ndarray,
        det_cfg: DetectorConfig,
        seed: int = 0,
        log: Callable[[str], None] = print,
        **kw,
    ) -> None:
        self.bank: DetectorBank | None = None  # loaders run unscored until the fit is done
        super().__init__(root, source, **kw)
        u_a, u_b = class_weights(self.plan, "train")
        bank = DetectorBank(static_columns(keep), det_cfg, u_a, u_b, seed)
        bank.fit(self.ids("train"), lambda rid: SourceData.load_uncached(self, "train", rid), log)
        self.bank = bank

    def load_uncached(self, split: str, rid: int) -> RunData:
        run = super().load_uncached(split, rid)
        return self.bank.attach(split, run) if self.bank is not None else run

    def attach_eval(self, split: str, run: RunData) -> RunData:
        """Hook for evaluate_pair_rl: score an evaluation run with the final detector."""
        if self.bank is None:
            raise RuntimeError("Detector is not fitted")
        return self.bank.attach(split, run)
