"""Policies built on a Q-function or a score function (numpy only)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from nidsrl.graph.snapshot import PairTemporalHistory, Snapshot, build_snapshot
from nidsrl.rl.env import BLOCK, OBS_DIM, HostPairEnv
from nidsrl.rl.targets import attack_score, select_actions


class QPolicy:
    """Epsilon-greedy policy over q_fn(obs) -> (n, 3). eps=0 gives the evaluation policy.

    `keep` selects observation columns (feature policy); the SAME mask must be used for
    training and evaluation.
    """

    def __init__(
        self,
        q_fn: Callable[[np.ndarray], np.ndarray],
        keep: np.ndarray | None = None,
        eps: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.q_fn, self.keep, self.eps = q_fn, keep, eps
        self.rng = rng or np.random.default_rng(0)

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        x = obs["obs"]
        n = len(x)
        if n == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        if self.keep is not None:
            x = x[:, self.keep]
        q = np.asarray(self.q_fn(x))
        return select_actions(q, self.eps, self.rng), attack_score(q)


class ThresholdPolicy:
    """score_fn(obs) -> attack score; alert (action `alert_action`) when score > threshold."""

    def __init__(
        self,
        score_fn: Callable[[np.ndarray], np.ndarray],
        threshold: float,
        alert_action: int = BLOCK,
        keep: np.ndarray | None = None,
    ) -> None:
        self.score_fn, self.threshold = score_fn, threshold
        self.alert_action, self.keep = alert_action, keep

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        x = obs["obs"]
        if len(x) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        if self.keep is not None:
            x = x[:, self.keep]
        s = np.asarray(self.score_fn(x), dtype=np.float32)
        return np.where(s > self.threshold, self.alert_action, 0).astype(np.int64), s


class GraphThresholdPolicy:
    """Alert when score_fn(snapshot) > threshold. The snapshot is the current window's graph."""

    def __init__(
        self,
        score_fn: Callable[[Snapshot], np.ndarray],
        threshold: float,
        alert_action: int = BLOCK,
        keep: np.ndarray | None = None,
    ) -> None:
        self.score_fn, self.threshold = score_fn, threshold
        self.alert_action, self.keep = alert_action, keep

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        if len(obs["obs"]) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        snap = build_snapshot(obs["obs"], obs["src"], obs["dst"], self.keep)
        s = np.asarray(self.score_fn(snap), dtype=np.float32)
        return np.where(s > self.threshold, self.alert_action, 0).astype(np.int64), s


class GraphQPolicy:
    """Epsilon-greedy over a graph Q-function q_fn(snapshot) -> (E, 3)."""

    def __init__(
        self,
        q_fn: Callable[[Snapshot], np.ndarray],
        keep: np.ndarray | None = None,
        eps: float = 0.0,
        rng: np.random.Generator | None = None,
        temporal_window: int = 1,
    ) -> None:
        self.q_fn, self.keep, self.eps = q_fn, keep, eps
        self.rng = rng or np.random.default_rng(0)
        self.temporal = PairTemporalHistory(temporal_window) if temporal_window > 1 else None

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        if obs["t"] == 0 and self.temporal is not None:
            self.temporal.reset()
        if len(obs["obs"]) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        seq = lengths = None
        if self.temporal is not None:
            keys = env.run.g_pair[obs["gids"]]
            seq, lengths = self.temporal.build(obs["obs"], keys, obs["t"], self.keep)
        snap = build_snapshot(obs["obs"], obs["src"], obs["dst"], self.keep, seq, lengths)
        q = np.asarray(self.q_fn(snap))
        return select_actions(q, self.eps, self.rng), attack_score(q)


def _alert_action(q: np.ndarray) -> np.ndarray:
    return np.where(q[:, 2] > q[:, 1], BLOCK, 1).astype(np.int64)


class QThresholdPolicy:
    """Q-agent with a source-validation-calibrated operating point.

    Alert when attack_score(Q) > threshold; the alert type (inspect/block) is the better of
    the two alerting actions by Q. Same threshold protocol as the supervised baselines.
    """

    def __init__(
        self,
        q_fn: Callable[[np.ndarray], np.ndarray],
        threshold: float,
        keep: np.ndarray | None = None,
    ) -> None:
        self.q_fn, self.threshold, self.keep = q_fn, threshold, keep

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        x = obs["obs"]
        if len(x) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        q = np.asarray(self.q_fn(x[:, self.keep] if self.keep is not None else x))
        s = attack_score(q)
        return np.where(s > self.threshold, _alert_action(q), 0).astype(np.int64), s


class DetGatedQPolicy:
    """Detector gates the alert, the Q-agent picks the response (inspect vs block).

    Alert when the detector column exceeds `det_threshold` (chosen on SOURCE validation at a
    flow-weighted FPR budget); the alert type is the better of inspect / block by Q. Detection
    is therefore exactly the supervised detector's, and RL only decides the response.
    """

    def __init__(
        self,
        q_fn: Callable[[np.ndarray], np.ndarray],
        det_threshold: float,
        keep: np.ndarray | None = None,
        det_col: int = OBS_DIM,
    ) -> None:
        self.q_fn, self.det_threshold, self.keep, self.det_col = q_fn, det_threshold, keep, det_col

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        x = obs["obs"]
        if len(x) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        s = x[:, self.det_col].astype(np.float32)
        q = np.asarray(self.q_fn(x[:, self.keep] if self.keep is not None else x))
        return np.where(s > self.det_threshold, _alert_action(q), 0).astype(np.int64), s


class GraphQThresholdPolicy:
    def __init__(
        self,
        q_fn: Callable[[Snapshot], np.ndarray],
        threshold: float,
        keep: np.ndarray | None = None,
        temporal_window: int = 1,
    ) -> None:
        self.q_fn, self.threshold, self.keep = q_fn, threshold, keep
        self.temporal = PairTemporalHistory(temporal_window) if temporal_window > 1 else None

    def act(self, obs: dict[str, Any], env: HostPairEnv) -> tuple[np.ndarray, np.ndarray]:
        if obs["t"] == 0 and self.temporal is not None:
            self.temporal.reset()
        if len(obs["obs"]) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        seq = lengths = None
        if self.temporal is not None:
            keys = env.run.g_pair[obs["gids"]]
            seq, lengths = self.temporal.build(obs["obs"], keys, obs["t"], self.keep)
        snap = build_snapshot(obs["obs"], obs["src"], obs["dst"], self.keep, seq, lengths)
        q = np.asarray(self.q_fn(snap))
        s = attack_score(q)
        return np.where(s > self.threshold, _alert_action(q), 0).astype(np.int64), s
