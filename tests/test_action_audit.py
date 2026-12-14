import json

import numpy as np
import pytest
from test_env import SCENARIO, make_run

from nidsrl.experiments.action_audit import (
    ACTIONS,
    audit_markdown,
    audit_runs,
    group_types,
    lookahead_all,
    one_step_rewards,
)
from nidsrl.experiments.policy_frontier import rl_overlay
from nidsrl.rl.env import BLOCK, INSPECT, MONITOR, EnvConfig, HostPairEnv, RewardConfig

CFG = EnvConfig(
    inspect_windows=1, block_windows=3, reward=RewardConfig(u_a=0.7, u_b=1.3, miss_cost=1.2)
)


@pytest.mark.parametrize("action", [MONITOR, INSPECT, BLOCK])
def test_one_step_rewards_match_the_environment(action):
    run = make_run(SCENARIO, n_windows=8)
    want = one_step_rewards(run, CFG)
    env = HostPairEnv(CFG)
    env.reset(run)
    seen = 0
    while not env.done:
        obs = env.observe()
        gids = obs["gids"]
        rew = env.step(np.full(len(gids), action, dtype=np.int64))
        np.testing.assert_allclose(rew, want[gids, action], rtol=1e-5, atol=1e-6)
        seen += len(gids)
    assert seen > 0


def test_lookahead_matches_a_hand_count():
    run = make_run(SCENARIO, n_windows=8)  # pair 1->9: attack 5 / benign 2 in windows 0..3
    first = int(np.flatnonzero((run.g_win == 0) & (run.g_A > 0))[0])
    a_h, b_h = lookahead_all(run, 2)  # windows 1 and 2 -> 10 attack, 4 benign
    assert (a_h[first], b_h[first]) == (10.0, 4.0)
    a_h, _ = lookahead_all(run, 6)  # only windows 1..3 exist
    assert a_h[first] == 15.0
    assert lookahead_all(run, 0)[0].sum() == 0


def test_group_types_partition_the_groups():
    run = make_run(SCENARIO, n_windows=8)
    types = group_types(run, CFG)
    stacked = np.stack(list(types.values()))
    assert (stacked.sum(axis=0) == 1).all()  # every group is in exactly one type
    assert types["pure benign"].sum() == 4
    assert types["attack, persistent"].sum() == 3  # windows 0..2 still have attacks ahead
    assert types["attack, one-shot"].sum() == 1  # the last attack window


def _persistent_attacker(n_windows=30, attack_flows=40):
    return make_run([(w, 1, 9, attack_flows, 0) for w in range(n_windows)], n_windows=n_windows)


def test_log_compression_favours_short_holds_but_linear_reward_favours_block():
    """The mechanism the audit exposes, on a pure persistent attacker.

    Groups in the last 6 windows have a truncated lookahead, so block cannot win there even with
    a linear reward; hence the 0.7 bound rather than 1.0.
    """
    run = _persistent_attacker()
    cfg = EnvConfig(inspect_windows=1, block_windows=6, reward=RewardConfig(u_a=1.0, u_b=1.0))
    slog = audit_runs([run], cfg, gamma=0.9, reward_form="slog")["types"]["attack, persistent"]
    lin = audit_runs([run], cfg, gamma=0.9, reward_form="linear")["types"]["attack, persistent"]
    # one-step, block collects 6 windows of prevention in one decision, so it wins either way
    assert slog["best_one_step"]["block"] > 0.7 and lin["best_one_step"]["block"] > 0.7
    # as a repeating policy the log-compressed reward makes short holds more valuable ...
    assert slog["best_stationary_value"]["inspect"] > 0.9
    assert slog["best_stationary_value"]["block"] < 0.1
    # ... while the raw sum rewards the longer hold on every group with a full lookahead
    assert lin["best_stationary_value"]["block"] > 0.7


def test_audit_summary_is_serialisable_and_renders():
    run = make_run(SCENARIO, n_windows=8)
    res = audit_runs([run], CFG)
    json.dumps(res)
    md = audit_markdown(res, "(test)")
    assert "pure benign" in md and "attack, persistent" in md
    for t in res["types"].values():
        for key in ("best_one_step", "best_stationary_value"):
            assert sum(t[key].values()) == pytest.approx(1.0)
        assert set(t["mean_reward"]) == set(ACTIONS)


def test_rl_overlay_keeps_only_the_latest_run_per_model_and_seed(tmp_path):
    def write(name, f1, prevented):
        d = tmp_path / name
        d.mkdir()
        res = {
            "meta": {"kind": "rl_env", "model": "m", "variant": "", "seed": 0},
            "pairs": [{
                "source": "a", "target": "a", "kind": "in_dataset", "eval_set": "test",
                "n_flows": 10, "binary": {"macro_f1": f1, "tpr": 0.5, "fpr": 0.1},
                "ranking": {"roc_auc": 0.6},
                "response": {"prevented_attack_share": prevented, "collateral_benign_share": 0.1},
            }],
        }  # fmt: skip
        (d / "results.json").write_text(json.dumps(res), encoding="utf-8")

    write("20261209-111710_rl-m_s0", 0.2, 0.1)  # smoke run
    write("20261209-123032_rl-m_s0", 0.8, 0.5)  # full run, same seed, later
    (row,) = rl_overlay(tmp_path, "a")
    assert row["n_seeds"] == 1
    assert row["macro_f1"] == pytest.approx(0.8) and row["prevented"] == pytest.approx(0.5)
