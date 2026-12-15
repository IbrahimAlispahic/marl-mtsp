"""Baseline policies (CONTRACTS.md §5)."""

from __future__ import annotations

import numpy as np
import pytest

from marl_mtsp.algos.policies import BASELINES, classical_routes, make_policy, plan_routes
from marl_mtsp.config import EnvConfig, PolicySpec
from marl_mtsp.env import Layout, VecMtspEnv, seeded_layout
from marl_mtsp.eval.evaluate import run_episodes


def baseline(name: str, cfg: EnvConfig | None = None, seed: int = 0):
    return make_policy(PolicySpec(kind="baseline", name=name), cfg, seed=seed)


@pytest.mark.parametrize("name", ["greedy", "classical"])
@pytest.mark.parametrize("action_set", [9, 4])
def test_greedy_and_classical_solve_small_layouts(name, action_set):
    cfg = EnvConfig(action_set=action_set)
    layouts = [seeded_layout(s, n, m, cfg) for n, m in [(1, 3), (2, 6), (3, 10)] for s in range(4)]
    stats = run_episodes(baseline(name, cfg), layouts, cfg)
    assert all(s.success for s in stats)
    assert all(s.targets_visited == s.n_targets for s in stats)


def test_random_policy_runs():
    p = baseline("random")
    assert p.score_kind is None and p.action_set == 9
    env = VecMtspEnv(4, 3, 5, seed=0)
    obs = env.reset()
    p.reset(env)
    for _ in range(50):
        a, scores = p.act(env, obs)
        assert a.shape == (4, 3) and scores is None
        assert a.min() >= 0 and a.max() < 9
        obs, *_ = env.step(a)
    stats = run_episodes(baseline("random"), [seeded_layout(0, 1, 1, EnvConfig())], EnvConfig())
    assert stats[0].length <= 440


def test_make_policy_unknown_baseline():
    assert BASELINES == ["random", "greedy", "classical"]
    with pytest.raises(ValueError):
        baseline("nope")
    assert baseline("greedy", EnvConfig(action_set=4)).action_set == 4


@pytest.mark.parametrize(("n", "m"), [(1, 1), (1, 7), (3, 12), (4, 2), (5, 1), (10, 50)])
def test_classical_routes_cover_every_target_once(n, m):
    layout = seeded_layout(3, n, m, EnvConfig())
    routes = classical_routes(layout, EnvConfig())
    assert len(routes) == n
    for a, r in enumerate(routes):
        assert r[0] == layout.agents[a].tolist()
    visited = sorted(tuple(p) for r in routes for p in r[1:])
    assert visited == sorted(tuple(t) for t in layout.targets.tolist())
    ids = sorted(j for r in plan_routes(layout) for j in r)
    assert ids == list(range(m))


def test_classical_tour_is_sensible_on_a_line():
    # one agent, targets on a line: the planned open tour visits them in order
    layout = Layout(
        np.array([[0.1, 0.5]], np.float32), np.array([[0.7, 0.5], [0.3, 0.5], [0.5, 0.5]], np.float32)
    )
    assert plan_routes(layout) == [[1, 2, 0]]
