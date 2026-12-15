"""Unit tests for the batched mTSP environment (CONTRACTS.md §2)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from marl_mtsp.algos.policies import GreedyPolicy
from marl_mtsp.config import EnvConfig, RewardConfig
from marl_mtsp.env import (
    Layout,
    MtspEnv,
    VecMtspEnv,
    action_names,
    action_vectors,
    max_steps_for,
    obs_dim,
    sample_layout,
    seeded_layout,
)
from marl_mtsp.env.core import ACTIONS_9

KT, KA = 8, 4
T0 = 8  # first target slot
A0 = 8 + 6 * KT  # first other-agent slot
G = A0 + 6 * KA  # global context
W = G + 3  # walls
NONE = RewardConfig(progress_mode="none")
STEP = RewardConfig().step


def lay(agents, targets) -> Layout:
    return Layout(np.array(agents, np.float32), np.array(targets, np.float32))


def make(layouts, n_max=None, m_max=None, cfg=None, rc=None, auto_reset=False, seed=0) -> VecMtspEnv:
    if isinstance(layouts, Layout):
        layouts = [layouts]
    n_max = n_max or max(len(x.agents) for x in layouts)
    m_max = m_max or max(len(x.targets) for x in layouts)
    env = VecMtspEnv(len(layouts), n_max, m_max, cfg, rc, seed=seed, auto_reset=auto_reset)
    env.reset(layouts)
    return env


def acts(env: VecMtspEnv, *rows) -> np.ndarray:
    a = np.zeros((env.B, env.n_max), np.int64)
    for b, row in enumerate(rows):
        a[b, : len(row)] = row
    return a


# ---------------- independent loop-based references ----------------


def ref_assign(env: VecMtspEnv, b: int) -> list[int]:
    n, m = int(env.n[b]), int(env.m[b])
    free = [t for t in range(m) if not env.visited[b, t]]
    d = {(a, t): float(np.linalg.norm(env.pos[b, a] - env.tpos[b, t])) for a in range(n) for t in free}
    out = [-1] * n
    used_t: set[int] = set()
    for (a, t), _ in sorted(d.items(), key=lambda kv: (kv[1], kv[0])):
        if out[a] < 0 and t not in used_t:
            out[a], used_t = t, used_t | {t}
    for a in range(n):  # spare agents: nearest unvisited
        if out[a] < 0 and free:
            out[a] = min(free, key=lambda t: (d[a, t], t))
    return out


def ref_obs(env: VecMtspEnv, b: int) -> np.ndarray:
    n, m = int(env.n[b]), int(env.m[b])
    pos, tpos, asg = env.pos[b].astype(float), env.tpos[b].astype(float), env.assigned[b]
    out = np.zeros((env.n_max, env.obs_dim))
    for a in range(n):
        p = pos[a]
        f = [*p, *env.vel[b, a], env.t[b] / env.max_steps[b]]
        rel = tpos[asg[a]] - p if asg[a] >= 0 else np.zeros(2)
        f += [*rel, np.linalg.norm(rel)]
        free = [t for t in range(m) if not env.visited[b, t]]
        near = sorted(free, key=lambda t: (np.linalg.norm(tpos[t] - p), t))[:KT]
        for t in near:
            r = tpos[t] - p
            other = any(asg[o] == t for o in range(n) if o != a)
            f += [*r, np.linalg.norm(r), float(asg[a] == t), float(other), 1.0]
        f += [0.0] * 6 * (KT - len(near))
        others = sorted((o for o in range(n) if o != a), key=lambda o: (np.linalg.norm(pos[o] - p), o))[:KA]
        for o in others:
            r = pos[o] - p
            tr = tpos[asg[o]] - p if asg[o] >= 0 else np.zeros(2)
            f += [*r, np.linalg.norm(r), *tr, 1.0]
        f += [0.0] * 6 * (KA - len(others))
        f += [len(free) / m, n / 10, m / 50, p[0], 1 - p[0], p[1], 1 - p[1]]
        out[a] = f
    return out


# ---------------- movement, walls ----------------


def test_movement_all_9_actions_have_step_length():
    env = make([lay([[0.5, 0.5]], [[0.9, 0.1]])] * 9, rc=NONE)
    _, r, *_ = env.step(np.arange(9)[:, None])
    delta = env.pos[:, 0] - 0.5
    np.testing.assert_allclose(delta, ACTIONS_9 * 0.01, atol=1e-6)
    lengths = np.linalg.norm(delta, axis=1)
    np.testing.assert_allclose(lengths, [0] + [0.01] * 8, atol=1e-6)  # diagonals normalised
    np.testing.assert_allclose(env.path_len[:, 0], lengths, atol=1e-6)
    np.testing.assert_allclose(env.vel[:, 0], ACTIONS_9, atol=1e-5)
    np.testing.assert_allclose(r[:, 0], STEP)


def test_four_action_set():
    cfg = EnvConfig(action_set=4)
    assert action_names(4) == ["up", "down", "left", "right"]
    assert action_vectors(4).shape == (4, 2)
    env = make([lay([[0.5, 0.5]], [[0.9, 0.1]])] * 4, cfg=cfg)
    assert env.n_actions == 4 and env.obs_dim == 87
    env.step(np.arange(4)[:, None])
    np.testing.assert_allclose(env.pos[:, 0] - 0.5, [[0, 0.01], [0, -0.01], [-0.01, 0], [0.01, 0]], atol=1e-6)


def test_wall_clipping_and_boundary_penalty():
    starts = [[0.005, 0.5], [0.0, 0.5], [0.995, 0.995], [0.0, 0.5], [0.0, 0.5], [0.5, 0.5]]
    actions = [3, 3, 6, 4, 5, 4]  # left, left, up-right, right, up-left, right
    env = make([lay([s], [[0.5, 0.15]]) for s in starts], rc=NONE)
    _, r, *_ = env.step(np.array(actions)[:, None])
    expected_pos = [
        [0.0, 0.5],
        [0.0, 0.5],
        [1.0, 1.0],
        [0.01, 0.5],
        [0.0, 0.5 + 0.01 / math.sqrt(2)],
        [0.51, 0.5],
    ]
    np.testing.assert_allclose(env.pos[:, 0], expected_pos, atol=1e-6)
    np.testing.assert_allclose(r[:, 0], [STEP - 1, STEP - 1, STEP - 1, STEP, STEP - 1, STEP], atol=1e-6)
    assert env.pos.min() >= 0 and env.pos.max() <= 1


# ---------------- visits ----------------


def test_visit_radius_inside_and_outside():
    # agent moves up to y=0.51; targets 0.0499 / 0.0501 above that
    env = make(
        [lay([[0.5, 0.5]], [[0.5, 0.51 + 0.0499]]), lay([[0.5, 0.5]], [[0.5, 0.51 + 0.0501]])], rc=NONE
    )
    _, r, term, *_ = env.step(acts(env, [1], [1]))
    assert env.visited[:, 0].tolist() == [True, False]
    np.testing.assert_allclose(r[:, 0], [STEP + 20, STEP], atol=1e-5)
    assert term.tolist() == [True, False]


def test_no_visit_at_reset_only_on_step():
    env = make(lay([[0.5, 0.5]], [[0.5, 0.5], [0.9, 0.9]]))
    assert not env.visited[0, :2].any()
    env.step(acts(env, [0]))
    assert env.visited[0, :2].tolist() == [True, False]


def test_simultaneous_visit_goes_to_closest_agent_once():
    # both agents end within visit_radius of T0; agent0 ends 0.04 away, agent1 0.045 away
    env = make(lay([[0.5, 0.45], [0.5, 0.555]], [[0.5, 0.5], [0.9, 0.9]]), rc=NONE)
    _, r, term, _, info = env.step(acts(env, [1, 2]))
    assert info.visits[0].tolist() == [1, 0]
    assert env.visited[0].tolist() == [True, False]
    np.testing.assert_allclose(r[0], [STEP + 20, STEP], atol=1e-5)
    assert not term[0]


def test_two_agents_visit_two_targets_same_step():
    env = make(lay([[0.2, 0.2], [0.8, 0.8]], [[0.2, 0.23], [0.8, 0.77], [0.5, 0.5]]), rc=NONE)
    _, r, *_ = env.step(acts(env, [1, 2]))
    np.testing.assert_allclose(r[0], [STEP + 20, STEP + 20], atol=1e-5)
    assert env.visited[0, :3].tolist() == [True, True, False]


# ---------------- assignment ----------------


def test_assignment_is_global_closest_matching():
    # A0's nearest is T0 too, but A1-T0 is the global minimum, so A0 must take T1
    env = make(lay([[0.2, 0.5], [0.5, 0.5]], [[0.45, 0.5], [0.8, 0.5]]))
    assert env.assigned[0].tolist() == [1, 0]
    assert env.assigned[0].tolist() == ref_assign(env, 0)


def test_spare_agents_take_nearest_unvisited():
    env = make(lay([[0.1, 0.5], [0.9, 0.5], [0.15, 0.5]], [[0.2, 0.5], [0.8, 0.5]]))
    assert env.assigned[0].tolist() == [0, 1, 0]
    env = make(lay([[0.1, 0.1], [0.9, 0.9], [0.5, 0.5]], [[0.6, 0.6]]))
    assert env.assigned[0].tolist() == [0, 0, 0]


def test_reassignment_after_visit_skips_visited():
    env = make(lay([[0.5, 0.5]], [[0.5, 0.53], [0.9, 0.9], [0.1, 0.1]]))
    assert env.assigned[0, 0] == 0
    env.step(acts(env, [1]))
    assert env.visited[0, 0] and env.assigned[0, 0] in (1, 2)
    assert env.assigned[0].tolist() == ref_assign(env, 0)


def test_assignment_matches_reference_during_rollouts():
    rng = np.random.default_rng(3)
    env = VecMtspEnv(4, 5, 12, seed=1, sampler=lambda r: (int(r.integers(1, 6)), int(r.integers(1, 13))))
    obs = env.reset()
    greedy = GreedyPolicy()
    for _ in range(120):
        for b in range(env.B):
            assert env.assigned[b, : env.n[b]].tolist() == ref_assign(env, b)
            assert (env.assigned[b, env.n[b] :] == -1).all()
        a, _ = greedy.act(env, obs)
        a = np.where(rng.random(a.shape) < 0.3, rng.integers(0, 9, a.shape), a)
        obs, *_ = env.step(a)


# ---------------- collisions ----------------


def test_collision_pair_penalises_both():
    env = make(
        [lay([[0.5, 0.5], [0.52, 0.5]], [[0.1, 0.9]]), lay([[0.5, 0.5], [0.535, 0.5]], [[0.1, 0.9]])], rc=NONE
    )
    _, r, _, _, info = env.step(acts(env, [0, 0], [0, 0]))
    assert info.collisions_step.tolist() == [1, 0]
    assert env.collisions.tolist() == [1, 0]
    np.testing.assert_allclose(r, [[STEP - 1, STEP - 1], [STEP, STEP]], atol=1e-6)
    env.step(acts(env, [0, 0], [0, 0]))
    assert env.collisions.tolist() == [2, 0]


def test_collision_triple_counts_per_partner():
    env = make(lay([[0.5, 0.5], [0.52, 0.5], [0.51, 0.515]], [[0.1, 0.9]]), rc=NONE)
    _, r, _, _, info = env.step(acts(env, [0, 0, 0]))
    assert info.collisions_step[0] == 3
    np.testing.assert_allclose(r[0], [STEP - 2] * 3, atol=1e-6)


def test_padded_agents_never_collide():
    # padded agent slots sit at the origin; a real agent next to it must not collide
    env = make(lay([[0.01, 0.01]], [[0.9, 0.9]]), n_max=3, rc=NONE)
    _, r, _, _, info = env.step(acts(env, [0]))
    assert info.collisions_step[0] == 0
    np.testing.assert_allclose(r[0], [STEP, 0, 0], atol=1e-6)


# ---------------- termination / truncation ----------------


@pytest.mark.parametrize(
    ("n", "m", "expected"),
    [(1, 1, 440), (4, 20, 600), (3, 10, 560), (1, 50, 2400), (2, 50, 1400), (10, 50, 600)],
)
def test_max_steps_formula(n, m, expected):
    assert max_steps_for(EnvConfig(), n, m) == expected == min(400 + 40 * math.ceil(m / n), 3000)


def test_max_steps_cap():
    assert max_steps_for(EnvConfig(max_steps_base=2900), 1, 50) == 3000
    env = VecMtspEnv(1, 3, 10, seed=0)
    env.reset([seeded_layout(1, 3, 10, EnvConfig())])
    assert env.max_steps[0] == 560


def test_truncation_at_max_steps():
    cfg = EnvConfig(max_steps_base=3, max_steps_per_target=0)
    env = make(lay([[0.5, 0.5]], [[0.9, 0.9]]), cfg=cfg)
    assert env.max_steps[0] == 3
    for _ in range(2):
        _, _, term, trunc, info = env.step(acts(env, [0]))
        assert not term[0] and not trunc[0] and not info.episodes
    _, _, term, trunc, info = env.step(acts(env, [0]))
    assert not term[0] and trunc[0]
    ((i, st),) = info.episodes
    assert i == 0 and not st.success and st.length == 3 and st.targets_visited == 0
    assert not env.active[0]


def test_termination_wins_over_truncation_on_same_step():
    cfg = EnvConfig(max_steps_base=1, max_steps_per_target=0)
    env = make(lay([[0.5, 0.5]], [[0.5, 0.53]]), cfg=cfg)
    _, _, term, trunc, info = env.step(acts(env, [1]))
    assert term[0] and not trunc[0]
    st = info.episodes[0][1]
    assert st.success and st.length == 1 and st.targets_visited == 1 and st.n_agents == 1


def test_auto_reset_returns_final_obs():
    env = make(lay([[0.5, 0.5]], [[0.5, 0.53]]), auto_reset=True)
    old_layout = env.layouts[0]
    obs, r, term, trunc, info = env.step(acts(env, [1]))
    assert term[0] and not trunc[0]
    fo = info.final_obs[0, 0]
    np.testing.assert_allclose(fo[:2], [0.5, 0.51], atol=1e-6)
    assert fo[G] == 0.0  # no targets remaining in the final obs
    assert fo[4] == pytest.approx(1 / 440)
    # env was reset in place
    assert env.layouts[0] is not old_layout and env.t[0] == 0 and env.active[0]
    assert obs[0, 0, 4] == 0.0 and obs[0, 0, G] == 1.0 and not env.visited[0, 0]
    assert env.cum_reward[0, 0] == 0 and env.path_len[0, 0] == 0
    st = info.episodes[0][1]
    assert st.success and st.total_reward == pytest.approx(float(r[0, 0]))


def test_no_auto_reset_inactive_env_ignores_actions():
    env = make([lay([[0.5, 0.5]], [[0.5, 0.53]]), lay([[0.5, 0.5]], [[0.9, 0.1]])])
    env.step(acts(env, [1], [1]))
    assert env.active.tolist() == [False, True]
    pos, cum = env.pos.copy(), env.cum_reward.copy()
    _, r, term, trunc, info = env.step(acts(env, [4], [1]))
    np.testing.assert_array_equal(env.pos[0], pos[0])
    assert r[0, 0] == 0 and env.cum_reward[0, 0] == cum[0, 0]
    assert not term[0] and not trunc[0] and not info.episodes
    assert env.t.tolist() == [1, 2]
    assert env.pos[1, 0, 1] == pytest.approx(0.52)


# ---------------- reward shaping ----------------


def test_progress_sign_mode():
    two = [[0.5, 0.7], [0.9, 0.9]]
    env = make([lay([[0.5, 0.5]], two)] * 3 + [lay([[0.5, 0.5]], [[0.5, 0.7]])] * 3)
    _, r, *_ = env.step(np.array([1, 2, 0, 1, 2, 0])[:, None])  # closer, away, stay (x2)
    np.testing.assert_allclose(
        r[:, 0], [STEP + 0.2, STEP - 0.5, STEP, STEP + 0.2, STEP - 5.0, STEP], atol=1e-5
    )


def test_progress_uses_previous_assignment_on_visit_step():
    # T0 gets visited; the agent moved toward T0 (old assignment) -> +0.2, although it moved away from T1
    env = make(lay([[0.5, 0.5]], [[0.5, 0.555], [0.5, 0.3]]))
    _, r, *_ = env.step(acts(env, [1]))
    assert env.visited[0].tolist() == [True, False] and env.assigned[0, 0] == 1
    assert r[0, 0] == pytest.approx(STEP + 20 + 0.2, abs=1e-5)


def test_progress_potential_mode():
    rc = RewardConfig(progress_mode="potential")
    env = make([lay([[0.5, 0.5]], [[0.5, 0.7], [0.9, 0.9]])] * 3, rc=rc)
    _, r, *_ = env.step(np.array([1, 2, 0])[:, None])
    exp = [STEP + rc.potential_coef * (0.2 - rc.potential_gamma * d) for d in (0.19, 0.21, 0.2)]
    np.testing.assert_allclose(r[:, 0], exp, atol=1e-5)


def test_team_reward_mixing_excludes_padded_agents():
    layout = lay([[0.5, 0.5], [0.2, 0.2]], [[0.5, 0.555], [0.9, 0.9]])
    env = make(layout, n_max=3, rc=RewardConfig(progress_mode="none", team_lambda=0.5))
    _, r, *_ = env.step(acts(env, [1, 0, 5]))
    mean = (STEP + 20 + STEP) / 2
    np.testing.assert_allclose(r[0], [0.5 * (STEP + 20) + 0.5 * mean, 0.5 * STEP + 0.5 * mean, 0], atol=1e-5)
    env = make(layout, n_max=3, rc=RewardConfig(progress_mode="none", team_lambda=1.0))
    _, r, *_ = env.step(acts(env, [1, 0, 5]))
    np.testing.assert_allclose(r[0], [mean, mean, 0], atol=1e-5)


# ---------------- observations ----------------


def test_obs_shape_and_padding_n1_m1():
    assert obs_dim() == 87
    env = make(lay([[0.3, 0.4]], [[0.6, 0.8]]))
    o = env.obs[0, 0]
    assert env.obs.shape == (1, 1, 87) and env.obs.dtype == np.float32
    np.testing.assert_allclose(o[:8], [0.3, 0.4, 0, 0, 0, 0.3, 0.4, 0.5], atol=1e-6)
    np.testing.assert_allclose(o[T0 : T0 + 6], [0.3, 0.4, 0.5, 1, 0, 1], atol=1e-6)
    assert not o[T0 + 6 : A0].any()  # 7 padded target slots
    assert not o[A0:G].any()  # no other agents
    np.testing.assert_allclose(o[G:], [1.0, 0.1, 0.02, 0.3, 0.7, 0.4, 0.6], atol=1e-6)


def test_obs_matches_reference_at_reset():
    layout = lay([[0.2, 0.3], [0.6, 0.7], [0.25, 0.36]], [[0.25, 0.3], [0.6, 0.5]])
    env = make(layout, n_max=4, m_max=6)
    assert env.obs[0, :3].any(axis=1).all()  # not zero placeholders
    assert not env.obs[0, 3].any()
    np.testing.assert_allclose(env.obs[0], ref_obs(env, 0), atol=1e-5)
    # agent 2 is spare and shares T0 with agent 0: both see is_me=1 and is_other=1 for T0
    assert env.assigned[0].tolist() == [0, 1, 0, -1]
    np.testing.assert_allclose(env.obs[0, 2, 5:8], [0.0, -0.06, 0.06], atol=1e-6)
    np.testing.assert_allclose(env.obs[0, 2, T0 : T0 + 6], [0.0, -0.06, 0.06, 1, 1, 1], atol=1e-6)
    np.testing.assert_allclose(env.obs[0, 0, T0 : T0 + 6], [0.05, 0.0, 0.05, 1, 1, 1], atol=1e-6)
    np.testing.assert_allclose(env.obs[0, 1, T0 + 3 : T0 + 6], [1, 0, 1])  # T1 is agent 1's alone
    assert not env.obs[0, :3, T0 + 12 : A0].any()  # only 2 targets
    # agent 1's view of agent 2 (nearest other is agent 2): rel pos, dist, agent 2's target rel. to agent 1
    np.testing.assert_allclose(env.obs[0, 1, A0 + 3 : A0 + 5], [0.25 - 0.6, 0.3 - 0.7], atol=1e-6)


def test_obs_matches_reference_during_rollouts_mixed_sizes():
    rng = np.random.default_rng(0)
    env = VecMtspEnv(4, 6, 10, seed=2, sampler=lambda r: (int(r.integers(1, 7)), int(r.integers(1, 11))))
    obs = env.reset()
    greedy = GreedyPolicy()
    for _ in range(100):
        for b in range(env.B):
            np.testing.assert_allclose(obs[b], ref_obs(env, b), atol=1e-5)
        a, _ = greedy.act(env, obs)
        a = np.where(rng.random(a.shape) < 0.3, rng.integers(0, 9, a.shape), a)
        obs, *_ = env.step(a)


def test_padded_agents_zero_obs_and_zero_reward():
    layouts = [seeded_layout(1, 2, 3, EnvConfig()), seeded_layout(2, 4, 6, EnvConfig())]
    env = make(layouts, n_max=4, m_max=6, rc=RewardConfig(team_lambda=0.3))
    assert env.agent_mask.tolist() == [[True, True, False, False], [True] * 4]
    assert env.target_mask[0].tolist() == [True] * 3 + [False] * 3
    rng = np.random.default_rng(0)
    for _ in range(30):
        obs, r, *_ = env.step(rng.integers(0, 9, (2, 4)))
        assert not obs[0, 2:].any() and not r[0, 2:].any()
        assert not env.pos[0, 2:].any() and not env.path_len[0, 2:].any()
        assert (env.assigned[0, 2:] == -1).all()
        # padded target slots never show up: env0 has 3 targets -> target slots 3..7 empty
        assert not obs[0, :2, T0 + 6 * 3 : A0].any()
        assert obs[1].any(axis=1).all()


# ---------------- layouts, seeding ----------------


def test_seeded_layouts_identical():
    cfg = EnvConfig()
    a, b = seeded_layout(7, 4, 20, cfg), seeded_layout(7, 4, 20, cfg)
    np.testing.assert_array_equal(a.agents, b.agents)
    np.testing.assert_array_equal(a.targets, b.targets)
    assert not np.array_equal(a.targets, seeded_layout(8, 4, 20, cfg).targets)
    assert a.to_json() == {"agents": a.agents.tolist(), "targets": a.targets.tolist()}

    env = VecMtspEnv(2, 4, 20, seed=0, layout_seed=7)
    env.reset()
    for _ in range(2):
        for i in range(2):
            np.testing.assert_array_equal(env.layouts[i].targets, a.targets)
        env.reset()

    m = MtspEnv(seed=0)
    m.reset(4, 20, mode="seeded", layout_seed=7)
    np.testing.assert_array_equal(m.layout.agents, a.agents)


@pytest.mark.parametrize(("n", "m"), [(1, 1), (4, 20), (6, 25), (10, 25)])
def test_random_layouts_respect_bounds_and_min_distances(n, m):
    cfg = EnvConfig()
    rng = np.random.default_rng(0)
    for _ in range(20):
        lo = sample_layout(rng, n, m, cfg)
        assert lo.agents.shape == (n, 2) and lo.targets.shape == (m, 2)
        for pts, min_d in ((lo.agents, 2 * cfg.collision_radius), (lo.targets, 2 * cfg.visit_radius)):
            assert pts.min() >= 0.1 and pts.max() <= 0.9
            for p, q in itertools.combinations(pts.astype(float), 2):
                assert np.linalg.norm(p - q) >= min_d - 1e-6


def test_max_size_layout_samples():
    lo = sample_layout(np.random.default_rng(0), 10, 50, EnvConfig())
    assert lo.agents.shape == (10, 2) and lo.targets.shape == (50, 2)


def test_determinism_under_seed():
    def rollout():
        env = VecMtspEnv(3, 3, 6, seed=42, sampler=lambda r: (int(r.integers(1, 4)), int(r.integers(1, 7))))
        out = [env.reset()]
        rng = np.random.default_rng(0)
        for _ in range(300):
            o, r, te, tr, _ = env.step(rng.integers(0, 9, (3, 3)))
            out += [o, r, te, tr]
        return out

    for x, y in zip(rollout(), rollout(), strict=True):
        np.testing.assert_array_equal(x, y)


def test_reset_seed_reproducible():
    env = VecMtspEnv(2, 3, 5)
    a = env.reset(seed=5)
    b = env.reset(seed=5)
    np.testing.assert_array_equal(a, b)


def test_capacity_check():
    env = VecMtspEnv(1, 2, 3)
    with pytest.raises(ValueError):
        env.reset([lay([[0.1, 0.1]] * 3, [[0.5, 0.5]])])


def test_mtsp_env_wrapper():
    env = MtspEnv(seed=0)
    obs = env.reset(mode="manual", layout=lay([[0.5, 0.5], [0.2, 0.2]], [[0.5, 0.53]]))
    assert obs.shape == (2, 87)
    obs, r, term, trunc, _ = env.step(np.array([1, 0]))
    assert obs.shape == (2, 87) and r.shape == (2,)
    assert term is True and trunc is False
    fr = env.state()
    assert fr["n_visited"] == 1 and fr["step"] == 1 and len(fr["positions"]) == 2
    with pytest.raises(ValueError):
        env.reset(mode="manual")
