import json

import numpy as np

from nidsrl.experiments.policy_frontier import (
    dominated_by,
    frontier_markdown,
    pareto_mask,
    rl_overlay,
    rule_configs,
    run_policy_frontier,
)


def test_pareto_mask_keeps_only_non_dominated_points():
    prev = [0.9, 0.5, 0.9, 0.7, None]
    coll = [0.05, 0.01, 0.02, 0.04, 0.0]
    m = pareto_mask(prev, coll)
    # point 2 (0.9 @ 0.02) dominates point 0 (0.9 @ 0.05) and point 3 (0.7 @ 0.04)
    assert m.tolist() == [False, True, True, False, False]


def test_pareto_mask_equal_points_do_not_eliminate_each_other():
    assert pareto_mask([0.5, 0.5], [0.1, 0.1]).tolist() == [True, True]


def test_dominated_by():
    pts = [(0.8, 0.02)]
    assert dominated_by(0.7, 0.03, pts)
    assert dominated_by(0.8, 0.02, pts)  # matched counts as not justifying RL
    assert not dominated_by(0.9, 0.03, pts)  # more prevented -> not dominated
    assert not dominated_by(0.7, 0.01, pts)  # less collateral -> not dominated


def test_rule_configs_has_inspect_and_block_variants():
    names = [c[0] for c in rule_configs((2, 5))]
    assert names == ["inspect-1", "block-2", "block-5"]


def test_policy_frontier_end_to_end_and_markdown(world, tmp_path):
    root, _, _ = world
    out = run_policy_frontier(
        root, "a", 0, fprs=(0.01, 0.1), block_windows=(1, 6), min_group_flows=50,
        benign_rate=0.5, max_iter=15, drop_groups=(), log=lambda *_: None,
    )  # fmt: skip
    pts = out["points"]
    assert pts and any(p["on_val_front"] for p in pts)
    # test scores exist exactly for front/tagged points, never for dominated untagged ones
    for p in pts:
        scored = p["test"] is not None
        assert scored == (p["on_val_front"] or bool(p["tags"]))
    assert sum("best_val_macro_f1" in p["tags"] for p in pts) == 1
    assert set(out["references"]) >= {"never", "oracle-majority-block-6"}
    never = out["references"]["never"]["test"]
    assert never["prevented"] == 0.0 and never["collateral"] == 0.0
    # a block rule held longer prevents at least as much as a 1-window block on validation
    by = {(p["rule"], p["fpr_target"]): p["val"]["prevented"] for p in pts}
    for f in (0.01, 0.1):
        if ("block-1", f) in by and ("block-6", f) in by:
            assert by[("block-6", f)] >= by[("block-1", f)] - 1e-9

    # overlay reads rl_env runs, ignores other kinds, and feeds the markdown verdict column
    runs = tmp_path / "runs"
    (runs / "r0").mkdir(parents=True)
    fake = {
        "meta": {"kind": "rl_env", "model": "fake-rl", "variant": "", "seed": 0},
        "pairs": [{
            "source": "a", "target": "a", "kind": "in_dataset", "eval_set": "test", "n_flows": 10,
            "binary": {"macro_f1": 0.5, "tpr": 0.5, "fpr": 0.1},
            "ranking": {"roc_auc": 0.6},
            "response": {"prevented_attack_share": 0.0, "collateral_benign_share": 0.5},
        }],
    }  # fmt: skip
    (runs / "r0" / "results.json").write_text(json.dumps(fake), encoding="utf-8")
    ov = rl_overlay(runs, "a")
    assert [o["model"] for o in ov] == ["fake-rl"] and np.isclose(
        ov[0]["collateral"], 0.5
    )
    md = frontier_markdown(out, ov)
    assert (
        "fake-rl" in md and "| yes |" in md
    )  # 0 prevented @ 50% collateral is dominated
    json.dumps(out)  # results are JSON-serialisable
