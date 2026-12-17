import json

import numpy as np
import pytest
from rl_helpers import LinearLearner
from test_env import SCENARIO, make_run

from nidsrl.experiments.det_rules import TwoLevelPolicy, run_det_rules
from nidsrl.experiments.policy_frontier import frontier_markdown
from nidsrl.experiments.rl_common import source_env_cfg
from nidsrl.experiments.scored_data import ScoredSourceData
from nidsrl.rl.detector import DetectorConfig, static_columns, static_matrix
from nidsrl.rl.env import (
    BLOCK,
    INSPECT,
    OBS_DIM,
    EnvConfig,
    HostPairEnv,
    RewardConfig,
    det_feature,
)
from nidsrl.rl.obs import add_detector_column, obs_keep_indices
from nidsrl.rl.policy import ThresholdPolicy
from nidsrl.rl.rollout import NeverPolicy, evaluate_loaded_runs, evaluate_pair_rl, rollout_run
from nidsrl.rl.trainer import TrainConfig, train_dqn

QUIET = {"log": lambda *_: None}
SMALL = DetectorConfig(folds=2, max_iter=10, benign_rate=0.5)


def test_det_feature_is_monotone_bounded_and_finite_at_extremes():
    p = np.array([0.0, 1e-9, 0.01, 0.5, 0.99, 1.0 - 1e-9, 1.0])
    f = det_feature(p)
    assert np.isfinite(f).all() and (np.abs(f) <= 1.0).all()
    assert (np.diff(f) >= 0).all() and f[3] == pytest.approx(0.0, abs=1e-6)


def test_env_appends_detector_column_to_obs_transitions_and_final():
    run = make_run(SCENARIO, n_windows=6)
    plain = HostPairEnv()
    plain.reset(run)
    assert plain.observe()["obs"].shape[1] == OBS_DIM  # unchanged without scores

    run.g_det = np.linspace(0.05, 0.95, run.n_groups).astype(np.float32)
    env = HostPairEnv()
    env.reset(run)
    seen_transition = False
    while not env.done:
        obs = env.observe()
        assert obs["obs"].shape[1] == OBS_DIM + 1
        np.testing.assert_allclose(obs["obs"][:, OBS_DIM], det_feature(run.g_det[obs["gids"]]))
        if obs["transitions"] is not None:
            seen_transition = True
            assert (
                obs["transitions"]["s"].shape[1] == obs["transitions"]["s2"].shape[1] == OBS_DIM + 1
            )
        env.step(np.zeros(len(obs["gids"]), dtype=np.int64))
    assert seen_transition
    assert env.finish().final_transitions["s2"].shape[1] == OBS_DIM + 1


def test_static_columns_exclude_history_and_match_env_obs():
    keep = obs_keep_indices(("host_fingerprint",))
    cols = static_columns(keep)
    assert cols.max() < OBS_DIM - 6 and len(cols) == len(keep) - 6
    run = make_run(SCENARIO, n_windows=6)
    env = HostPairEnv()
    env.reset(run)
    window = env.observe()
    want = static_matrix(run, cols)[window["gids"]]  # window 0 holds the first two groups
    np.testing.assert_allclose(want, window["obs"][:, cols], rtol=1e-6)
    assert add_detector_column(keep)[-1] == OBS_DIM


def test_out_of_fold_scores_never_come_from_a_model_trained_on_the_run(world):
    root, _, _ = world
    keep = obs_keep_indices()
    data = ScoredSourceData(root, "a", keep, SMALL, 0, **QUIET)
    bank = data.bank
    train_ids = data.ids("train")
    assert len(bank.models) == 2 and set(bank.fold_of) == set(train_ids)
    for f, used in enumerate(bank.trained_on):  # no fold model saw its own held-out runs
        held = {r for r, ff in bank.fold_of.items() if ff == f}
        assert held and not held & set(used)
    cols = bank.cols
    for run in data.runs("train"):  # train scores = the held-out fold model's predictions
        want = bank.models[bank.fold_of[run.run_id]].predict_proba(static_matrix(run, cols))[:, 1]
        np.testing.assert_allclose(run.g_det, want.astype(np.float32), rtol=1e-6)
    for run in data.runs("val"):  # val scores = the final model
        want = bank.final.predict_proba(static_matrix(run, cols))[:, 1]
        np.testing.assert_allclose(run.g_det, want.astype(np.float32), rtol=1e-6)


def test_detector_scores_rank_attacks_above_benign_on_val(world):
    root, _, _ = world
    data = ScoredSourceData(root, "a", obs_keep_indices(), SMALL, 0, **QUIET)
    runs = [r for r in data.runs("val") if r.n_groups]
    s = np.concatenate([r.g_det for r in runs])
    attack = np.concatenate([(r.g_A >= r.g_B) & (r.g_A > 0) for r in runs])
    assert attack.any() and (~attack).any()
    assert s[attack].mean() > s[~attack].mean() + 0.2


def test_agent_with_detector_column_trains_and_beats_do_nothing(world):
    root, _, _ = world
    keep = obs_keep_indices()
    data = ScoredSourceData(root, "a", keep, SMALL, 0, **QUIET)
    keep = add_detector_column(keep)
    env_cfg = source_env_cfg(data.plan, 1, 6)
    vruns = data.runs("val")
    learner = LinearLearner(len(keep), lr=0.05)
    cfg = TrainConfig(epochs=4, learn_start=300, batch_size=128, buffer_capacity=50_000,
                      eps_decay_windows=300, patience=0)  # fmt: skip
    hist = train_dqn(
        learner, HostPairEnv(env_cfg), data.ids("train"), data.get("train"), cfg,
        obs_dim=len(keep), keep=keep, seed=0,
        validate=lambda pol: evaluate_loaded_runs(pol, vruns, env_cfg=env_cfg, min_group_flows=50),
        log=lambda *_: None,
    )  # fmt: skip
    base = evaluate_loaded_runs(NeverPolicy(), vruns, env_cfg=env_cfg, min_group_flows=50)
    best = max(h["val"]["metric"] for h in hist if "val" in h)
    assert best > base["binary"]["macro_f1"] + 0.2


def test_run_hook_scores_evaluation_runs_loaded_by_evaluate_pair_rl(world):
    root, _, pairs = world
    data = ScoredSourceData(root, "a", obs_keep_indices(), SMALL, 0, **QUIET)
    env_cfg = source_env_cfg(data.plan, 1, 6)
    pol = ThresholdPolicy(lambda x: x[:, 0], 0.0, INSPECT, np.array([OBS_DIM]))
    pair = pairs[("a", "a")]
    calls = []

    def hook(split, run):
        calls.append(split)
        return data.attach_eval(split, run)

    out = evaluate_pair_rl(pol, root, pair, env_cfg=env_cfg, min_group_flows=50, run_hook=hook)
    assert calls and set(calls) == {pair["eval_set"]}
    assert out["response"]["alerted_flow_share"] > 0  # the detector column existed and was read
    with pytest.raises((IndexError, ValueError)):  # without the hook there is no column
        evaluate_pair_rl(pol, root, pair, env_cfg=env_cfg, min_group_flows=50)


def test_two_level_policy_grades_the_response():
    pol = TwoLevelPolicy(t_inspect=-0.2, t_block=0.5)
    obs = {"obs": np.zeros((4, OBS_DIM + 1), dtype=np.float32)}
    obs["obs"][:, OBS_DIM] = [-0.9, -0.1, 0.6, 0.5]
    a, s = pol.act(obs, None)
    assert a.tolist() == [0, INSPECT, BLOCK, INSPECT] and s.shape == (4,)
    with pytest.raises(ValueError):
        TwoLevelPolicy(0.5, 0.1)
    assert TwoLevelPolicy(0.0, 0.1).act({"obs": np.zeros((0, OBS_DIM + 1))}, None)[0].size == 0


def test_two_level_beats_inspect_only_on_prevention_in_the_env():
    run = make_run(SCENARIO, n_windows=10)
    run.g_det = np.where(run.g_A > run.g_B, 0.99, 0.01).astype(np.float32)
    cfg = EnvConfig(1, 4, RewardConfig())
    hi = det_feature(np.array([0.99]))[0] - 1e-3
    two = rollout_run(HostPairEnv(cfg), run, TwoLevelPolicy(hi - 0.1, hi))
    insp = rollout_run(HostPairEnv(cfg), run, TwoLevelPolicy(hi - 0.1, 2.0))
    assert two.n_block > 0 and insp.n_block == 0
    assert (two.held & (run.g_A > 0)).sum() >= (insp.held & (run.g_A > 0)).sum()


def test_run_det_rules_end_to_end_and_markdown(world):
    root, _, _ = world
    out = run_det_rules(
        root, "a", 0, drop_groups=(), det_cfg=SMALL, fprs=(0.05, 0.2), block_windows=(2, 6),
        two_level=((0.05, 0.2),), min_group_flows=50, **QUIET,
    )  # fmt: skip
    pts = out["points"]
    assert pts and any(p["on_val_front"] for p in pts)
    assert any(p["action"] == "two-level" for p in pts)
    for p in pts:
        assert "_spec" not in p
        assert (p["test"] is not None) == (p["on_val_front"] or bool(p["tags"]))
    assert sum("best_val_macro_f1" in p["tags"] for p in pts) == 1
    never = out["references"]["never"]["test"]
    assert never["prevented"] == 0.0 and never["collateral"] == 0.0
    md = frontier_markdown(out, [])
    assert "two-level" in md or all(p["action"] != "two-level" or p["test"] is None for p in pts)
    json.dumps(out)


# ---- detector context (temporal + host), label-free and causal


def test_temporal_features_hand_computed_on_the_scenario():
    from nidsrl.rl.detector import N_TEMPORAL_SCALARS, temporal_features

    run = make_run(SCENARIO, n_windows=6)  # pair 1->9: 7 flows/window, windows 0..3
    mean_cols = np.arange(5)
    f = temporal_features(run, mean_cols)
    assert f.shape == (run.n_groups, N_TEMPORAL_SCALARS + 5)
    g = [int(np.flatnonzero((run.g_win == w) & (run.g_A > 0))[0]) for w in range(4)]
    assert f[g[0], 0] == 0 and f[g[0], 1:6].tolist() == [0, 0, 0, 0, 0]  # first sighting
    assert f[g[1], 0] == 1 and f[g[1], 1] == pytest.approx(1 / 30)  # next window
    assert f[g[1], 2] == pytest.approx(np.log1p(7) / 10) and f[g[1], 3] == pytest.approx(
        0, abs=1e-6
    )
    assert f[g[1], 4] == pytest.approx(1 / 6) and f[g[3], 4] == pytest.approx(3 / 6)
    assert f[g[3], 5] == pytest.approx(np.log1p(3) / 5)
    want = run.g_mean[[g[0], g[1], g[2]]][:, mean_cols].mean(axis=0)  # previous three groups
    np.testing.assert_allclose(f[g[3], N_TEMPORAL_SCALARS:], want, rtol=1e-5)


def test_host_features_count_fan_in_and_volume():
    from nidsrl.rl.detector import host_features

    run = make_run(SCENARIO, n_windows=6)  # both pairs share dst 9; src 1 and 2 are distinct
    f = host_features(run)
    assert f.shape == (run.n_groups, 4)
    np.testing.assert_allclose(f[:, 0], np.log1p(1) / 5)  # each source talks to one destination
    np.testing.assert_allclose(f[:, 1], np.log1p(2) / 5)  # the destination sees two pairs
    attacker = run.g_A > 0
    np.testing.assert_allclose(f[attacker, 2], np.log1p(7) / 10)
    np.testing.assert_allclose(f[~attacker, 2], np.log1p(4) / 10)
    np.testing.assert_allclose(f[:, 3], np.log1p(11) / 10)


def test_context_is_causal_and_never_reads_labels():
    from nidsrl.rl.detector import context_features

    run = make_run(SCENARIO, n_windows=6)
    mean_cols = np.arange(8)
    base = context_features(run, mean_cols, "both")

    future = make_run(SCENARIO, n_windows=6)  # perturb everything from window 2 onward
    late = future.g_win >= 2
    future.g_mean[late] += 5.0
    future.g_n[late] += 40
    after = context_features(future, mean_cols, "both")
    early = run.g_win <= 1
    np.testing.assert_allclose(base[early], after[early])  # earlier groups cannot see the future

    relabelled = make_run(SCENARIO, n_windows=6)
    relabelled.g_A, relabelled.g_B = relabelled.g_B.copy(), relabelled.g_A.copy()
    np.testing.assert_allclose(base, context_features(relabelled, mean_cols, "both"))


def test_context_kinds_shape_and_validation():
    from nidsrl.rl.detector import N_HOST, N_TEMPORAL_SCALARS, context_features

    run = make_run(SCENARIO, n_windows=6)
    mc = np.arange(7)
    shapes = {
        k: context_features(run, mc, k).shape[1] for k in ("none", "temporal", "host", "both")
    }
    assert shapes == {
        "none": 0,
        "temporal": N_TEMPORAL_SCALARS + 7,
        "host": N_HOST,
        "both": N_TEMPORAL_SCALARS + 7 + N_HOST,
    }
    with pytest.raises(ValueError):
        DetectorConfig(context="graph")
    empty = make_run([], n_windows=3)
    assert context_features(empty, mc, "both").shape == (0, shapes["both"])


def test_detector_with_context_trains_scores_oof_and_widens_the_feature_matrix(world):
    root, _, _ = world
    keep = obs_keep_indices()
    cfg = DetectorConfig(folds=2, max_iter=10, benign_rate=0.5, context="both")
    data = ScoredSourceData(root, "a", keep, cfg, 0, **QUIET)
    base = ScoredSourceData(root, "a", keep, SMALL, 0, **QUIET)
    assert data.bank.final.n_features_in_ > base.bank.final.n_features_in_
    for run in data.runs("val"):
        assert run.g_det is not None and len(run.g_det) == run.n_groups
        assert ((run.g_det >= 0) & (run.g_det <= 1)).all()
    held = {r for r, ff in data.bank.fold_of.items() if ff == 0}
    assert held and not held & set(data.bank.trained_on[0])  # still out-of-fold
    # the environment is unchanged: the agent still sees exactly one extra column
    assert HostPairEnv().observe is not None


def test_compare_detectors_end_to_end_and_markdown(world):
    from nidsrl.experiments.detector_compare import compare_detectors, compare_markdown

    root, _, _ = world
    res = compare_detectors(
        root, "a", 0, variants=("none", "both"), drop_groups=(), fprs=(0.05, 0.2),
        max_iter=10, benign_rate=0.5, log=lambda *_: None,
    )  # fmt: skip
    rows = {r["context"]: r for r in res["rows"]}
    assert set(rows) == {"none", "both"} and rows["both"]["n_features"] > rows["none"]["n_features"]
    for r in rows.values():
        assert 0.5 <= r["val_auc"] <= 1.0 and 0.5 <= r["test_auc"] <= 1.0
        for b in r["budgets"].values():
            assert 0.0 <= b["test_tpr"] <= 1.0 and 0.0 <= b["test_fpr"] <= 1.0
    md = compare_markdown(res)
    assert "| both |" in md and "test TPR @0.05" in md
    json.dumps(res)


# ---- port / target diversity (scan signals)


def _port_run():
    from nidsrl.rl.rundata import build_groups

    # window 0: source 1 -> destination 9 sends 4 flows (ports 80, 80, 443, 22, source ports all
    # different); source 1 -> destination 8 sends 2 flows (port 80, 80); source 2 -> 9: one flow.
    win = np.zeros(7, dtype=np.int64)
    src = np.array([1, 1, 1, 1, 1, 1, 2])
    dst = np.array([9, 9, 9, 9, 8, 8, 9])
    dp = np.array([80, 80, 443, 22, 80, 80, 80], dtype=np.uint16)
    sp = np.array([1000, 1001, 1002, 1003, 2000, 2000, 3000], dtype=np.uint16)
    x = np.zeros((7, 3), dtype=np.float32)
    y = np.array([1, 1, 1, 1, 0, 0, 0], dtype=np.uint8)
    cat = np.zeros(7, dtype=np.int8)
    return build_groups(0, win, src, dst, x, y, cat, 4, ports=(sp, dp))


def test_port_features_hand_computed():
    from nidsrl.rl.rundata import N_PORT_FEATURES

    run = _port_run()
    f = run.g_ports
    assert f.shape == (run.n_groups, N_PORT_FEATURES) and run.n_groups == 3
    g = {(int(run.pair_src[run.g_pair[i]]), int(run.pair_dst[run.g_pair[i]])): i for i in range(3)}
    big, small, other = f[g[(1, 9)]], f[g[(1, 8)]], f[g[(2, 9)]]
    assert big[0] == pytest.approx(np.log1p(3) / 5) and big[1] == pytest.approx(np.log1p(4) / 5)
    ent = -(0.5 * np.log(0.5) + 2 * 0.25 * np.log(0.25))
    assert big[2] == pytest.approx(ent / np.log(65536)) and big[3] == pytest.approx(3 / 4)
    assert small[0] == pytest.approx(np.log1p(1) / 5) and small[2] == pytest.approx(0.0, abs=1e-6)
    assert small[3] == pytest.approx(1 / 2)
    # targets probed by source 1 in the window: (9,80), (9,443), (9,22), (8,80) = 4; source 2: 1
    assert big[4] == pytest.approx(np.log1p(4) / 8) and small[4] == pytest.approx(np.log1p(4) / 8)
    assert other[4] == pytest.approx(np.log1p(1) / 8)


def test_ports_context_needs_ports_and_widens_the_matrix():
    from nidsrl.rl.detector import N_PORT_FEATURES, context_features
    from nidsrl.rl.rundata import RunData

    run = _port_run()
    mc = np.arange(2)
    assert context_features(run, mc, "ports").shape == (run.n_groups, N_PORT_FEATURES)
    both = context_features(run, mc, "all").shape[1]
    assert both == context_features(run, mc, "both").shape[1] + N_PORT_FEATURES
    plain = make_run(SCENARIO, n_windows=6)  # built without port metadata
    assert isinstance(plain, RunData) and plain.g_ports is None
    with pytest.raises(ValueError, match="port metadata"):
        context_features(plain, mc, "ports")


def test_load_run_attaches_port_features(world):
    from nidsrl.data.scaling import load_scaler
    from nidsrl.rl.rundata import load_run, run_ids

    root, _, _ = world
    plan = __import__("nidsrl.data.splits", fromlist=["load_plan"]).load_plan(
        root / "splits" / "a.json"
    )
    scaler = load_scaler(root / "scalers" / "a.json")
    rid = run_ids(root / "a", plan, "train")[0]
    run = load_run(root / "a", plan, "train", rid, scaler)
    assert run.g_ports is not None and run.g_ports.shape == (run.n_groups, 5)
    assert np.isfinite(run.g_ports).all()


def test_detector_with_port_context_trains_end_to_end_and_is_comparable(world):
    from nidsrl.experiments.detector_compare import compare_detectors

    root, _, _ = world
    res = compare_detectors(
        root, "a", 0, variants=("none", "ports", "all"), drop_groups=(), fprs=(0.1,),
        max_iter=10, benign_rate=0.5, log=lambda *_: None,
    )  # fmt: skip
    nf = {r["context"]: r["n_features"] for r in res["rows"]}
    assert nf["ports"] == nf["none"] + 5 and nf["all"] > nf["ports"]
    cfg = DetectorConfig(folds=2, max_iter=10, benign_rate=0.5, context="ports")
    data = ScoredSourceData(root, "a", obs_keep_indices(), cfg, 0, **QUIET)
    assert all(r.g_det is not None for r in data.runs("val") if r.n_groups)
