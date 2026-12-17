import json

import numpy as np
import pytest

from nidsrl.experiments.protocol_gap import (
    PROTOCOLS,
    build_pool,
    gap_markdown,
    make_split,
    protocol_gap,
)
from nidsrl.rl.detector import static_columns
from nidsrl.rl.obs import obs_keep_indices


@pytest.fixture
def pool(world):
    root, _, _ = world
    return root, build_pool(root, "a", static_columns(obs_keep_indices()))


def _runs_of(pool, code, k):
    return set(pool["run"][code == k].tolist())


def test_every_protocol_partitions_the_groups(pool):
    _, p = pool
    n = len(p["A"])
    for protocol in PROTOCOLS:
        code = make_split(protocol, p, seed=0)
        assert code.shape == (n,) and set(np.unique(code)) <= {0, 1, 2}
        assert all((code == k).any() for k in (0, 1, 2)), protocol


def test_run_based_protocols_never_share_a_run_but_random_groups_do(pool):
    _, p = pool
    for protocol in ("purged_runs", "chronological"):
        code = make_split(protocol, p, seed=0)
        assert not _runs_of(p, code, 0) & _runs_of(p, code, 2), protocol
        assert not _runs_of(p, code, 0) & _runs_of(p, code, 1), protocol
    code = make_split("random_groups", p, seed=0)
    assert _runs_of(p, code, 0) & _runs_of(p, code, 2)  # the leakage the protocol gap measures


def test_purged_runs_reproduces_the_project_split_and_chronological_is_ordered(pool):
    _, p = pool
    assert (make_split("purged_runs", p, 0) == p["split"]).all()
    code = make_split("chronological", p, 0)
    assert max(_runs_of(p, code, 0)) < min(_runs_of(p, code, 1)) <= max(_runs_of(p, code, 1))
    assert max(_runs_of(p, code, 1)) < min(_runs_of(p, code, 2))


def test_random_groups_is_stratified_seeded_and_changes_with_the_seed(pool):
    _, p = pool
    a, b, c = (make_split("random_groups", p, s) for s in (0, 0, 1))
    assert (a == b).all() and not (a == c).all()
    label = (p["A"] >= p["B"]) & (p["A"] > 0)
    shares = [label[a == k].mean() for k in (0, 1, 2)]
    assert max(shares) - min(shares) < 0.05
    assert 0.6 < (a == 0).mean() < 0.8
    with pytest.raises(ValueError):
        make_split("nope", p, 0)


def test_protocol_gap_end_to_end_and_markdown(world):
    root, _, _ = world
    res = protocol_gap(root, "a", 0, drop_groups=(), fprs=(0.05, 0.2), max_iter=10,
                       benign_rate=0.5, log=lambda *_: None)  # fmt: skip
    rows = {r["protocol"]: r for r in res["rows"]}
    assert set(rows) == set(PROTOCOLS)
    assert rows["purged_runs"]["shared_run_share"] == 0.0
    assert rows["chronological"]["shared_run_share"] == 0.0
    assert rows["random_groups"]["shared_run_share"] > 0.9
    for r in rows.values():
        assert 0.5 <= r["test_auc"] <= 1.0 and r["n_groups"]["test"] > 0
        for b in r["budgets"].values():
            assert 0.0 <= b["test_tpr"] <= 1.0 and 0.0 <= b["test_fpr"] <= 1.0
    md = gap_markdown(res)
    assert "| random_groups |" in md and "sharing a run with train" in md
    json.dumps(res)
