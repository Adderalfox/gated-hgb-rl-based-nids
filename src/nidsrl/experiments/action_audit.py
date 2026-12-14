"""Action-reward audit: which action does the environment's reward actually favour? (no torch)

Hypothesis under test: the per-decision reward `slog(flow + resp) - cost` folds a whole hold
(6 windows for block) into ONE log-compressed number, while inspect earns a fresh compressed
reward every ~2 windows, and gamma**dt discounts block's next decision more than inspect's.
Both push the learned policy toward short holds, so block stays dormant whatever the epsilon
schedule or learning rate.

For every (window, host-pair) group this module computes the one-step reward of each action
exactly as `HostPairEnv.step` does, then summarises, by group type:

    mean reward per action,
    share of groups where each action has the highest ONE-STEP reward (what gamma = 0 sees),
    share where each has the highest STATIONARY VALUE  r / (1 - gamma**dt)  (what a repeating
        policy on a persistent pair would be worth; dt = 1 + hold windows).

The stationary value is a proxy: it assumes the same reward repeats at every decision.
`reward_form="linear"` swaps the log compression for the raw sum, as a what-if for a redesign.
`reward_form="per_window"` is the semi-MDP reward (`RewardConfig.form`): the decision window
earns slog(flow) and each held window earns gamma**gap * slog(its response term).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nidsrl.rl.env import BLOCK, INSPECT, MONITOR, EnvConfig
from nidsrl.rl.rundata import RunData

ACTIONS = ("monitor", "inspect", "block")
_HOLD_LOOKAHEAD_MAX = 64


def _slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def lookahead_all(run: RunData, hold: int) -> tuple[np.ndarray, np.ndarray]:
    """Attack / benign flows of each group's pair in the next `hold` windows (as the env does)."""
    G = run.n_groups
    a_h = np.zeros(G, dtype=np.float64)
    b_h = np.zeros(G, dtype=np.float64)
    if G == 0 or hold <= 0:
        return a_h, b_h
    pos = run.pos_in_pw
    win = run.g_win
    for j in range(1, min(hold, _HOLD_LOOKAHEAD_MAX) + 1):
        p2 = np.minimum(pos + j, G - 1)
        g2 = run.order_pw[p2]
        ok = (pos + j < G) & (run.g_pair[g2] == run.g_pair) & (win[g2] <= win + hold)
        a_h += np.where(ok, run.g_A[g2], 0)
        b_h += np.where(ok, run.g_B[g2], 0)
    return a_h, b_h


def held_window_rewards(run: RunData, hold: int, cfg: EnvConfig, gamma: float) -> np.ndarray:
    """Per group: sum over the next `hold` windows of gamma**gap * slog(response term)."""
    G = run.n_groups
    out = np.zeros(G, dtype=np.float64)
    if G == 0 or hold <= 0:
        return out
    rc = cfg.reward
    pos, win = run.pos_in_pw, run.g_win
    for j in range(1, min(hold, _HOLD_LOOKAHEAD_MAX) + 1):
        p2 = np.minimum(pos + j, G - 1)
        g2 = run.order_pw[p2]
        ok = (pos + j < G) & (run.g_pair[g2] == run.g_pair) & (win[g2] <= win + hold)
        resp = rc.prevent_gain * rc.u_a * run.g_A[g2] - rc.collateral_cost * rc.u_b * run.g_B[g2]
        gap = np.maximum(win[g2].astype(np.float64) - win, 0.0)
        out += np.where(ok, gamma**gap * _slog(resp), 0.0)
    return out


def one_step_rewards(
    run: RunData, cfg: EnvConfig, reward_form: str = "slog", gamma: float | None = None
) -> np.ndarray:
    """(G, 3) reward of [monitor, inspect, block] for every group, same formula as env.step.

    `reward_form` is "slog" / "linear" (one number per decision) or "per_window" (needs `gamma`,
    default `cfg.reward.gamma`).
    """
    rc = cfg.reward
    A = run.g_A.astype(np.float64)
    B = run.g_B.astype(np.float64)
    squash = _slog if reward_form in ("slog", "per_window") else (lambda x: x)
    out = np.zeros((run.n_groups, 3), dtype=np.float64)
    out[:, MONITOR] = squash(-rc.miss_cost * rc.u_a * A) - rc.action_cost[MONITOR]
    for act, hold in ((INSPECT, cfg.inspect_windows), (BLOCK, cfg.block_windows)):
        flow = rc.det_gain * rc.u_a * A - rc.fp_cost * rc.u_b * B
        if reward_form == "per_window":
            g = rc.gamma if gamma is None else gamma
            out[:, act] = _slog(flow) + held_window_rewards(run, hold, cfg, g) - rc.action_cost[act]
            continue
        a_h, b_h = lookahead_all(run, hold)
        resp = rc.prevent_gain * rc.u_a * a_h - rc.collateral_cost * rc.u_b * b_h
        out[:, act] = squash(flow + resp) - rc.action_cost[act]
    return out


def group_types(run: RunData, cfg: EnvConfig) -> dict[str, np.ndarray]:
    """Boolean masks: attack-majority split into persistent / one-shot, mixed, pure benign."""
    A, B = run.g_A, run.g_B
    attack = (A >= B) & (A > 0)
    a_block, _ = lookahead_all(run, cfg.block_windows)
    return {
        "attack, persistent": attack & (a_block > 0),
        "attack, one-shot": attack & (a_block <= 0),
        "benign-majority with attack flows": ~attack & (A > 0),
        "pure benign": A <= 0,
    }


def _dts(cfg: EnvConfig) -> np.ndarray:
    return np.array([1, 1 + cfg.inspect_windows, 1 + cfg.block_windows], dtype=np.float64)


def audit_runs(
    runs: list[RunData],
    cfg: EnvConfig,
    gamma: float = 0.9,
    reward_form: str = "slog",
) -> dict[str, Any]:
    rewards, types, weights = [], {}, {}
    for run in runs:
        if run.n_groups == 0:
            continue
        rewards.append(one_step_rewards(run, cfg, reward_form, gamma))
        for name, m in group_types(run, cfg).items():
            types.setdefault(name, []).append(m)
        weights.setdefault("A", []).append(run.g_A.astype(np.float64))
        weights.setdefault("B", []).append(run.g_B.astype(np.float64))
    r = np.concatenate(rewards)
    a_w, b_w = np.concatenate(weights["A"]), np.concatenate(weights["B"])
    dt = _dts(cfg)
    value = r / (1.0 - gamma**dt) if gamma > 0 else r.copy()
    out: dict[str, Any] = {
        "n_groups": len(r), "gamma": gamma, "reward_form": reward_form,
        "det_gain": cfg.reward.det_gain, "prevent_gain": cfg.reward.prevent_gain,
        "block_windows": cfg.block_windows, "inspect_windows": cfg.inspect_windows, "types": {},
    }  # fmt: skip
    for name, ms in types.items():
        m = np.concatenate(ms)
        if not m.any():
            continue
        w = a_w if name.startswith("attack") else b_w if name == "pure benign" else (a_w + b_w)
        ww = w[m] / max(w[m].sum(), 1e-12)
        one = r[m].argmax(axis=1)
        val = value[m].argmax(axis=1)
        out["types"][name] = {
            "n": int(m.sum()),
            "mean_reward": {ACTIONS[i]: float(r[m][:, i].mean()) for i in range(3)},
            "best_one_step": {ACTIONS[i]: float((one == i).mean()) for i in range(3)},
            "best_one_step_flow_weighted": {
                ACTIONS[i]: float(ww[one == i].sum()) for i in range(3)
            },
            "best_stationary_value": {ACTIONS[i]: float((val == i).mean()) for i in range(3)},
            "best_stationary_value_flow_weighted": {
                ACTIONS[i]: float(ww[val == i].sum()) for i in range(3)
            },
        }
    return out


def audit_markdown(res: dict[str, Any], title: str = "") -> str:
    f = lambda v: f"{100 * v:.0f}%"
    lines = [
        f"## Action-reward audit {title}".rstrip(),
        "",
        (
            f"{res['n_groups']:,} groups; reward={res['reward_form']}, inspect hold "
            f"{res['inspect_windows']}, block hold {res['block_windows']}, gamma={res['gamma']}, "
            f"det_gain={res.get('det_gain', 1.0)}, prevent_gain={res.get('prevent_gain', 1.0)}."
        ),
        "Flow-weighted shares weight attack groups by attack flows, benign by benign flows.",
        "",
        (
            "| group type | n | mean r (mon / insp / blk) | best action, one-step (mon/insp/blk) "
            "| best action, stationary value (mon/insp/blk) |"
        ),
        "|---|---|---|---|---|",
    ]
    for name, t in res["types"].items():
        mr = " / ".join(f"{t['mean_reward'][a]:.2f}" for a in ACTIONS)
        one = " / ".join(f(t["best_one_step_flow_weighted"][a]) for a in ACTIONS)
        val = " / ".join(f(t["best_stationary_value_flow_weighted"][a]) for a in ACTIONS)
        lines.append(f"| {name} | {t['n']:,} | {mr} | {one} | {val} |")
    return "\n".join(lines)
