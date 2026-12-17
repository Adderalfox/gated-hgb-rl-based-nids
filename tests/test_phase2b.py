import json
import sys
import types

import numpy as np
import pytest
from rl_helpers import LinearLearner
from test_env import SCENARIO, make_run

from nidsrl.experiments.action_audit import audit_runs, one_step_rewards
from nidsrl.experiments.scored_data import ScoredSourceData, det_threshold
from nidsrl.rl.detector import DetectorConfig
from nidsrl.rl.env import (
    BLOCK,
    INSPECT,
    MONITOR,
    OBS_DIM,
    EnvConfig,
    HostPairEnv,
    RewardConfig,
    det_feature,
)
from nidsrl.rl.obs import add_detector_column, obs_keep_indices
from nidsrl.rl.policy import DetGatedQPolicy
from nidsrl.rl.rollout import rollout_run

PW = EnvConfig(
    inspect_windows=1,
    block_windows=3,
    reward=RewardConfig(u_a=0.7, u_b=1.3, miss_cost=1.2, form="per_window", gamma=0.9),
)
SMALL = DetectorConfig(folds=2, max_iter=10, benign_rate=0.5)


def test_reward_config_validates_form_and_gamma():
    with pytest.raises(ValueError):
        RewardConfig(form="nope")
    with pytest.raises(ValueError):
        RewardConfig(form="per_window", gamma=0.0)
    assert RewardConfig(form="decision", gamma=0.0).form == "decision"  # gamma unused there


@pytest.mark.parametrize("action", [MONITOR, INSPECT, BLOCK])
def test_per_window_reward_matches_the_audit_and_a_hand_calculation(action):
    run = make_run(SCENARIO, n_windows=8)
    want = one_step_rewards(run, PW, "per_window")
    env = HostPairEnv(PW)
    env.reset(run)
    while not env.done:
        gids = env.observe()["gids"]
        rew = env.step(np.full(len(gids), action, dtype=np.int64))
        np.testing.assert_allclose(rew, want[gids, action], rtol=1e-5, atol=1e-6)

    # hand check, first attack group of pair 1->9: window 0, attack 5 / benign 2 per window
    first = int(np.flatnonzero((run.g_win == 0) & (run.g_A > 0))[0])
    rc = PW.reward
    slog = lambda x: np.sign(x) * np.log1p(abs(x))
    flow = rc.det_gain * rc.u_a * 5 - rc.fp_cost * rc.u_b * 2
    held = sum(rc.gamma**j * slog(rc.u_a * 5 - rc.u_b * 2) for j in (1, 2, 3))
    manual = {
        MONITOR: slog(-rc.miss_cost * rc.u_a * 5),
        INSPECT: slog(flow) + rc.gamma * slog(rc.u_a * 5 - rc.u_b * 2) - rc.action_cost[INSPECT],
        BLOCK: slog(flow) + held - rc.action_cost[BLOCK],
    }[action]
    assert want[first, action] == pytest.approx(manual, rel=1e-6)


def test_per_window_reward_makes_block_win_stationary_value_on_a_persistent_attacker():
    run = make_run([(w, 1, 9, 40, 0) for w in range(30)], n_windows=30)
    cfg = EnvConfig(1, 6, RewardConfig(u_a=1.0, u_b=1.0, form="per_window", gamma=0.9))
    old = audit_runs([run], cfg, 0.9, "slog")["types"]["attack, persistent"]
    new = audit_runs([run], cfg, 0.9, "per_window")["types"]["attack, persistent"]
    assert old["best_stationary_value"]["inspect"] > 0.9  # the diagnosed flaw
    assert new["best_stationary_value"]["block"] > 0.7  # fixed by window-by-window credit


def test_per_window_with_gamma_zero_is_rejected_by_run_dqn(world, monkeypatch):
    root, _, _ = world
    _stub_torch(monkeypatch)
    import nidsrl.experiments.dqn as dq
    from nidsrl.rl.trainer import TrainConfig

    with pytest.raises(ValueError, match="gamma > 0"):
        dq.run_dqn(root, "a", 0, train_cfg=TrainConfig(gamma=0.0), reward_form="per_window",
                   min_group_flows=50, log=lambda *_: None)  # fmt: skip


def test_det_gated_policy_alerts_by_detector_and_picks_response_by_q():
    q_table = np.zeros((4, 3), dtype=np.float32)
    q_table[:, INSPECT] = [1.0, 0.0, 1.0, 0.0]
    q_table[:, BLOCK] = [0.0, 1.0, 0.0, 1.0]
    obs = {"obs": np.zeros((4, OBS_DIM + 1), dtype=np.float32)}
    obs["obs"][:, OBS_DIM] = [0.9, 0.9, -0.5, -0.5]  # first two pass the gate
    obs["obs"][:, 0] = [0, 1, 2, 3]  # lets q_fn identify the row

    pol = DetGatedQPolicy(lambda x: q_table[x[:, 0].astype(int)], 0.0, np.array([0]))
    a, s = pol.act(obs, None)
    assert a.tolist() == [INSPECT, BLOCK, MONITOR, MONITOR]
    np.testing.assert_allclose(s, [0.9, 0.9, -0.5, -0.5])
    assert pol.act({"obs": np.zeros((0, OBS_DIM + 1))}, None)[0].size == 0


def test_det_threshold_respects_the_fpr_budget(world):
    root, _, _ = world
    data = ScoredSourceData(root, "a", obs_keep_indices(), SMALL, 0, log=lambda *_: None)
    runs = [r for r in data.runs("val") if r.n_groups]
    s = np.concatenate([det_feature(r.g_det) for r in runs])
    b = np.concatenate([r.g_B.astype(float) for r in runs])
    thr = det_threshold(runs, 0.1)
    assert (b[s > thr].sum() / b.sum()) <= 0.1 + 1e-9
    assert det_threshold(runs, 0.5) <= thr  # looser budget -> lower threshold
    with pytest.raises(ValueError):
        det_threshold([], 0.1)


def _stub_torch(monkeypatch):
    """Stand in for the torch learner so run_dqn's glue runs without torch."""

    class FakeTorchLearner(LinearLearner):
        def __init__(self, obs_dim, hidden, dueling, lr=0.02, tau=0.05, device="cpu"):
            super().__init__(obs_dim, lr=0.05, tau=tau)

        def state(self):
            return {"W": self.W.copy(), "b": self.b.copy()}

        def load(self, st):
            self.W, self.b = st["W"].copy(), st["b"].copy()

    mod = types.ModuleType("nidsrl.rl.dqn")
    mod.TorchLearner = FakeTorchLearner
    monkeypatch.setitem(sys.modules, "nidsrl.rl.dqn", mod)
    import nidsrl.experiments.dqn as dq

    monkeypatch.setattr(dq, "resolve_device", lambda d: "cpu")


def test_run_dqn_glue_emits_gated_policies_and_reward_form(world, monkeypatch):
    root, _, _ = world
    _stub_torch(monkeypatch)
    import nidsrl.experiments.dqn as dq
    from nidsrl.rl.trainer import TrainConfig

    tc = TrainConfig(epochs=2, learn_start=200, batch_size=64, buffer_capacity=20000,
                     eps_decay_windows=200, patience=0, gamma=0.9)  # fmt: skip
    out = dq.run_dqn(
        root, "a", 0, train_cfg=tc, min_group_flows=50, detector=SMALL, reward_form="per_window",
        gate_fprs=(0.05, 0.2), targets=["a"], log=lambda *_: None,
    )  # fmt: skip
    assert list(out) == ["argmax", "cal", "gate5", "gate20"]
    for res in out.values():
        m = res["meta"]
        assert m["reward_form"] == "per_window" and m["reward"]["form"] == "per_window"
        assert m["detector"] is not None and m["n_obs_features"] == OBS_DIM + 1
        assert res["pairs"]
    assert out["gate5"]["meta"]["model"] == "d3qn-mlp-det-gate5"
    assert (
        out["gate5"]["meta"]["fpr_target"] == 0.05 and out["gate5"]["meta"]["threshold"] is not None
    )
    assert out["cal"]["meta"]["threshold"] is not None
    json.dumps(out)

    # without a detector there are no gated policies and the reward form is the old one
    out2 = dq.run_dqn(root, "a", 0, train_cfg=tc, min_group_flows=50, targets=["a"],
                      log=lambda *_: None)  # fmt: skip
    assert list(out2) == ["argmax", "cal"] and out2["cal"]["meta"]["reward_form"] == "decision"


def test_gated_policy_with_a_perfect_detector_prevents_more_than_inspect_only():
    """End to end on a persistent attacker: a gate that always fires plus Q preferring block."""
    run = make_run([(w, 1, 9, 40, 0) for w in range(20)], n_windows=20)
    run.g_det = np.full(run.n_groups, 0.99, dtype=np.float32)
    cfg = EnvConfig(1, 6, RewardConfig(u_a=1.0, u_b=1.0))

    def q_block(x):
        q = np.zeros((len(x), 3), dtype=np.float32)
        q[:, BLOCK] = 1.0
        return q

    def q_inspect(x):
        q = np.zeros((len(x), 3), dtype=np.float32)
        q[:, INSPECT] = 1.0
        return q

    gate = float(det_feature(np.array([0.5]))[0])
    keep = add_detector_column(obs_keep_indices())
    blk = rollout_run(HostPairEnv(cfg), run, DetGatedQPolicy(q_block, gate, keep))
    insp = rollout_run(HostPairEnv(cfg), run, DetGatedQPolicy(q_inspect, gate, keep))
    assert blk.n_block > 0 and insp.n_block == 0
    assert blk.held.sum() > insp.held.sum()


def test_source_env_cfg_passes_gains_and_reward_form():
    from nidsrl.experiments.rl_common import source_env_cfg

    plan = {"stats": {"train": {"attacks": 30, "flows": 100}}}
    cfg = source_env_cfg(
        plan, 1, 6, reward_form="per_window", gamma=0.8, det_gain=0.5, prevent_gain=2.0
    )
    rc = cfg.reward
    assert (rc.form, rc.gamma, rc.det_gain, rc.prevent_gain) == ("per_window", 0.8, 0.5, 2.0)
    assert source_env_cfg(plan, 1, 6).reward.prevent_gain == 1.0  # defaults unchanged


@pytest.mark.parametrize("action", [INSPECT, BLOCK])
def test_env_and_audit_agree_with_unequal_gains(action):
    cfg = EnvConfig(
        1, 3, RewardConfig(u_a=0.7, u_b=1.3, det_gain=0.5, prevent_gain=2.0, form="per_window")
    )
    run = make_run(SCENARIO, n_windows=8)
    want = one_step_rewards(run, cfg, "per_window")
    env = HostPairEnv(cfg)
    env.reset(run)
    while not env.done:
        gids = env.observe()["gids"]
        rew = env.step(np.full(len(gids), action, dtype=np.int64))
        np.testing.assert_allclose(rew, want[gids, action], rtol=1e-5, atol=1e-6)


def test_prevent_gain_above_det_gain_tilts_stationary_value_toward_block():
    run = make_run([(w, 1, 9, 40, 0) for w in range(30)], n_windows=30)

    def block_share(pg):
        cfg = EnvConfig(1, 6, RewardConfig(u_a=1.0, u_b=1.0, prevent_gain=pg, form="per_window"))
        t = audit_runs([run], cfg, 0.9, "per_window")["types"]["attack, persistent"]
        return t["best_stationary_value"]["block"]

    assert block_share(3.0) >= block_share(1.0)
    assert block_share(3.0) > 0.7  # groups in the last 6 windows have a truncated hold


def test_run_dqn_passes_gains_into_the_environment(world, monkeypatch):
    root, _, _ = world
    _stub_torch(monkeypatch)
    import nidsrl.experiments.dqn as dq
    from nidsrl.rl.trainer import TrainConfig

    tc = TrainConfig(epochs=1, learn_start=100, batch_size=64, buffer_capacity=5000,
                     eps_decay_windows=100, patience=0)  # fmt: skip
    out = dq.run_dqn(root, "a", 0, train_cfg=tc, min_group_flows=50, targets=["a"],
                     reward_form="per_window", det_gain=0.5, prevent_gain=2.0,
                     log=lambda *_: None)  # fmt: skip
    rw = out["argmax"]["meta"]["reward"]
    assert (rw["det_gain"], rw["prevent_gain"], rw["form"]) == (0.5, 2.0, "per_window")


def test_run_dqn_with_detector_context_keeps_the_agent_observation_width(world, monkeypatch):
    root, _, _ = world
    _stub_torch(monkeypatch)
    import nidsrl.experiments.dqn as dq
    from nidsrl.rl.trainer import TrainConfig

    tc = TrainConfig(epochs=1, learn_start=100, batch_size=64, buffer_capacity=5000,
                     eps_decay_windows=100, patience=0)  # fmt: skip
    det = DetectorConfig(folds=2, max_iter=10, benign_rate=0.5, context="both")
    out = dq.run_dqn(root, "a", 0, train_cfg=tc, min_group_flows=50, targets=["a"],
                     detector=det, gate_fprs=(0.1,), log=lambda *_: None)  # fmt: skip
    for res in out.values():
        assert res["meta"]["n_obs_features"] == OBS_DIM + 1  # context lives inside the detector
        assert res["meta"]["detector"]["context"] == "both"


# ---- detection-only metrics, validation metrics, per-category recall


def _result(alert, held, A, B, cats):
    from nidsrl.rl.env import RunResult

    n = len(alert)
    held = np.array(held, bool)
    return RunResult(
        alert=np.array(alert, bool), score=np.zeros(n, np.float32), held=held,
        A=np.array(A, np.int64), B=np.array(B, np.int64), cats=np.array(cats, np.int64),
        n_inspect=0, n_block=0, n_decisions=int((~held).sum()), final_transitions={},
    )  # fmt: skip


def test_monitor_detection_scores_every_group_and_differs_from_response_metrics():
    from nidsrl.rl.rollout import summarize_results

    def c(b=0, dos=0, recon=0):  # columns follow GROUPS: benign, dos, recon, ...
        return [b, dos, recon, 0, 0, 0, 0, 0]

    cats = [c(dos=10), c(recon=10), c(dos=10), c(b=10), c(b=10)]
    A, B = [10, 10, 10, 0, 0], [0, 0, 0, 10, 10]
    # closed loop: group 0 alerted, groups 2 and 4 were HELD (inherit the alert)
    res = _result([True, False, True, False, True], [False, False, True, False, True], A, B, cats)
    # monitoring mode: nothing held, every group decided by its own alert
    mon = _result([True, False, True, False, False], [False] * 5, A, B, cats)
    out = summarize_results([res], min_group_flows=1, monitor_results=[mon])
    assert out["binary"]["tpr"] == pytest.approx(2 / 3)  # response accounting credits held flows
    assert out["binary"]["fpr"] == pytest.approx(0.5)  # ... and charges held benign flows
    det = out["monitor_detection"]
    assert det["n_decided_groups"] == 5
    assert det["binary"]["tpr"] == pytest.approx(2 / 3)  # 20 of 30 attack flows alerted
    assert det["binary"]["fpr"] == pytest.approx(0.0)
    assert det["per_category_recall"]["dos"]["recall"] == pytest.approx(1.0)
    assert det["per_category_recall"]["recon"]["recall"] == pytest.approx(0.0)
    assert summarize_results([res], min_group_flows=1)["monitor_detection"] is None


def test_monitor_pass_isolates_detection_from_the_credit_a_hold_gives():
    from nidsrl.rl.rollout import evaluate_loaded_runs

    run = make_run([(w, 1, 9, 40, 0) for w in range(20)], n_windows=20)
    run.g_det = np.where(run.g_win < 5, 0.99, 0.01).astype(np.float32)  # detector fires early only
    cfg = EnvConfig(1, 12, RewardConfig(u_a=1.0, u_b=1.0))

    def q_block(x):
        q = np.zeros((len(x), 3), dtype=np.float32)
        q[:, BLOCK] = 1.0
        return q

    gate = float(det_feature(np.array([0.5]))[0])
    keep = add_detector_column(obs_keep_indices())
    pol = DetGatedQPolicy(q_block, gate, keep)
    rep = evaluate_loaded_runs(pol, [run], env_cfg=cfg, min_group_flows=1, detection=True)
    assert rep["monitor_detection"]["binary"]["tpr"] == pytest.approx(5 / 20)  # detector alone
    assert rep["binary"]["tpr"] > 0.6  # held windows are credited by response accounting
    plain = evaluate_loaded_runs(pol, [run], env_cfg=cfg, min_group_flows=1)
    assert plain["monitor_detection"] is None  # off unless asked (training validation)


def test_run_dqn_stores_validation_and_detection_metrics_for_every_policy(world, monkeypatch):
    root, _, _ = world
    _stub_torch(monkeypatch)
    import nidsrl.experiments.dqn as dq
    from nidsrl.rl.trainer import TrainConfig

    tc = TrainConfig(epochs=1, learn_start=100, batch_size=64, buffer_capacity=5000,
                     eps_decay_windows=100, patience=0)  # fmt: skip
    out = dq.run_dqn(root, "a", 0, train_cfg=tc, min_group_flows=50, targets=["a"],
                     detector=SMALL, gate_fprs=(0.1,), log=lambda *_: None)  # fmt: skip
    for key, res in out.items():
        v = res["meta"]["val"]
        assert set(v) >= {"macro_f1", "prevented", "collateral", "det_tpr", "det_fpr"}, key
        assert all(v[k] is not None for k in ("macro_f1", "prevented", "det_tpr")), key
        assert "binary" in res["pairs"][0]["monitor_detection"]
    json.dumps(out)


def test_overlay_exposes_detection_and_validation_columns_and_include_filter(tmp_path):
    from nidsrl.experiments.policy_frontier import rl_overlay

    def write(name, model, with_val):
        d = tmp_path / name
        d.mkdir()
        meta = {"kind": "rl_env", "model": model, "variant": "", "seed": 0}
        if with_val:
            meta["val"] = {"macro_f1": 0.8, "prevented": 0.6, "collateral": 0.05,
                           "det_tpr": 0.7, "det_fpr": 0.02}  # fmt: skip
        pair = {
            "source": "a", "target": "a", "kind": "in_dataset", "eval_set": "test", "n_flows": 10,
            "binary": {"macro_f1": 0.9, "tpr": 0.8, "fpr": 0.03}, "ranking": {"roc_auc": 0.9},
            "response": {"prevented_attack_share": 0.5, "collateral_benign_share": 0.02},
            "monitor_detection": {"binary": {"tpr": 0.75, "fpr": 0.025, "macro_f1": 0.88}},
        }  # fmt: skip
        (d / "results.json").write_text(json.dumps({"meta": meta, "pairs": [pair]}))

    write("20261214-100000_rl-new", "d3qn-new-gate3", True)
    write("20261214-100001_rl-old", "d3qn-old", False)  # an older run without val metrics
    rows = {o["model"]: o for o in rl_overlay(tmp_path, "a")}
    assert rows["d3qn-new-gate3"]["val_prevented"] == pytest.approx(0.6)
    assert rows["d3qn-new-gate3"]["det_tpr"] == pytest.approx(0.75)
    assert rows["d3qn-old"]["val_prevented"] is None  # old runs simply lack validation columns
    only = rl_overlay(tmp_path, "a", include=("gate",))
    assert [o["model"] for o in only] == ["d3qn-new-gate3"]


def test_compare_detectors_reports_recall_per_attack_category(world):
    from nidsrl.experiments.detector_compare import compare_detectors, compare_markdown

    root, _, _ = world
    res = compare_detectors(root, "a", 0, variants=("none",), drop_groups=(), fprs=(0.1,),
                            max_iter=10, benign_rate=0.5, log=lambda *_: None)  # fmt: skip
    pc = res["rows"][0]["budgets"]["0.1"]["per_category"]
    assert pc and all(0.0 <= v["recall"] <= 1.0 and v["n_flows"] > 0 for v in pc.values())
    assert "benign" not in pc
    ceil = res["oracle_ceiling"]
    assert set(ceil) == set(pc) and all(0.0 <= v["recall"] <= 1.0 for v in ceil.values())
    md = compare_markdown(res)
    assert "Test recall per attack category" in md and "Ceiling" in md and "Learnability" in md
    auc = res["rows"][0]["per_category_auc"]
    assert set(auc) == {"test", "train"} and auc["test"]
    assert all(0.0 <= v <= 1.0 for v in auc["test"].values())
    assert "per_category_train" in res["rows"][0]["budgets"]["0.1"]
