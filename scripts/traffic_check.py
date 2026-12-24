"""Run with python -m scripts.traffic_check. No checkpoints required."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from defmarl.env import make_env, traffic_scenes as scenes
from defmarl.utils.utils import tree_index


def check_metrics(env):
    from defmarl.trainer.trainer import format_elapsed
    assert format_elapsed(93780) == "1d|02h|03m"
    route = jnp.array([[0, 0], [1, 1], [2, 2], [0, 0]])
    agent = jnp.zeros((4, 2, 1, 6))
    # One left exit, one right exit, one east exit and one wrong exit.
    xy = jnp.array([[1., 20.], [-1., -20.], [20., -2.], [20., -2.]])
    def graph(a):
        return SimpleNamespace(env_states=SimpleNamespace(agent=a, route=route))
    data = SimpleNamespace(graph=graph(agent), next_graph=graph(agent.at[:, 1, 0, :2].set(xy)),
                           actions=jnp.zeros((4, 2, 1, 2)),
                           costs_real=jnp.zeros((4, 2, 1, 3)).at[0, 0, 0, 1].set(.2).at[1, 1, 0, 2].set(.1))
    metrics = env.eval_metrics(data)
    assert metrics["eval/pass_frac"] == .75 and metrics["eval/pass_real_safe_frac"] == .25
    assert metrics["eval/late_stall_frac"] == .25
    assert metrics["eval/steer_over_10_frac"] == 0.


def check_steering():
    def make():
        return make_env("AHEOMTraffic", 1, num_obs=8, comm_radius=60.)
    old = make()
    old.configure_traffic(checkpoint=SimpleNamespace(env="AHEOMTraffic"))
    for limit, step in ((20., 1.), (40., 1.), (20., 2.), (40., 2.)):
        env = make()
        saved = SimpleNamespace(env="AHEOMTraffic", steer_limit_deg=limit, steer_step_deg=step)
        env.configure_traffic(checkpoint=saved)
        graph, _ = env.reset_deterministic(0)
        @jax.jit
        def advance(state, command):
            vehicle = env.agent_step_euler(state.agent, command)
            steering = env._obstacles(state, command)[2]
            return vehicle[0, 5], steering[0]

        for sign in (-1., 1.):
            action = jnp.array([[0., sign]])
            command = env.transform_action(action)
            np.testing.assert_allclose(np.rad2deg(command[0, 1]), sign * limit, atol=1e-5)
            agent = graph.env_states.agent.at[0, 5].set(sign)
            np.testing.assert_allclose(np.rad2deg(env.clip_internal_state(agent)[0, 5]), sign * limit, atol=1e-5)
            first = advance(graph.env_states, command)
            np.testing.assert_allclose(np.rad2deg(first), sign * step, atol=1e-5)
            prev = -command[:, 1]
            for _ in range(100):
                angle = env._filter_delta(prev, command[:, 1])
                assert float(jnp.abs(angle - prev)[0]) <= np.deg2rad(step) + 1e-6
                prev = angle
            np.testing.assert_allclose(np.rad2deg(angle[0]), sign * limit, atol=.001)
        np.testing.assert_allclose(np.rad2deg(env.params["max_delta"]), step)
        assert env.params["delta_filter_alpha"] == .5
        env.configure_traffic(checkpoint=saved, steer_step_deg=1.5)
        np.testing.assert_allclose(np.rad2deg(env.params["max_delta"]), 1.5)
    np.testing.assert_allclose(np.rad2deg(old.params["delta_abs_max"]), 10.)
    np.testing.assert_allclose(np.rad2deg(old.params["max_delta"]), 1.)
    for invalid in (0., -1., float("nan"), float("inf")):
        with np.testing.assert_raises(ValueError):
            old.configure_traffic(steer_step_deg=invalid)
    for invalid in (0., -1., 90., float("nan"), float("inf")):
        with np.testing.assert_raises(ValueError):
            old.configure_traffic(steer_limit_deg=invalid)


def check():
    print("devices", jax.devices())
    check_steering()
    env = make_env("AHEOMTraffic", 1, num_obs=8, comm_radius=60.)
    v2 = make_env("AHEOMTrafficV2", 1, num_obs=8, comm_radius=60.)
    check_metrics(v2)
    cfg = env.params
    assert cfg["corner_segments"] == 8 and cfg["v_min"] == 0.
    np.testing.assert_allclose(cfg["ego_bb_size"], [2.625, 1.647])
    old = make_env("AHEOMCross", 4, num_obs=2)
    assert old.params["v_min"] > 0 and old.node_dim == 9
    assert env.node_dim == 13 and env.edge_dim == 6
    assert env.routes.shape == (3, env.num_goals, 6)
    np.testing.assert_allclose(env.routes[:, 0, 1], -1.85)
    np.testing.assert_allclose(env.routes[:2, -1, 0], [1.65, -1.65], atol=1e-4)
    keys = jax.random.split(jax.random.PRNGKey(24), 1024)
    graphs, _ = jax.jit(jax.vmap(env.reset))(keys)
    state = graphs.env_states
    assert state.obstacle.shape == (len(keys), 8, 6)
    counts = np.asarray(state.valid.sum(1))
    assert set(counts) == set(range(9))
    assert set(np.asarray(state.kind)[np.asarray(state.valid)]) == set(range(4))
    assert set(np.asarray(state.scene_id)) == set(range(5))
    left_turn = np.asarray(state.route) == scenes.MANEUVER_LEFT
    assert np.all(np.asarray(state.scene_id)[left_turn & (counts > 1)] == scenes.LEFT)
    for limit in (0, 1, 4):
        limited = jax.vmap(lambda key: scenes.generate(key, env.routes, limit, cfg["ego_lr"]))(keys[:32])
        assert limited.obstacle.shape == (32, 8, 6)
        assert int(limited.valid.sum(-1).max()) == limit
    # Beginnings are separated even using bounding circles.
    centers = state.agent[:, :, :2]+cfg["ego_lr"]*state.agent[:, :, 2:4]
    xy = jnp.concatenate((centers, state.obstacle[:, :, :2]), 1)
    radius = jnp.linalg.norm(env.sizes, axis=-1)/2
    r = jnp.concatenate((jnp.full((len(keys), 1), radius[0]), radius[state.kind]), axis=1)
    gap = jnp.linalg.norm(xy[:, :, None]-xy[:, None], axis=-1)-r[:, :, None]-r[:, None]
    valid = jnp.concatenate((jnp.ones((len(keys), 1), bool), state.valid), axis=1)
    pairs = valid[:, :, None] & valid[:, None, :] & ~jnp.eye(9, dtype=bool)
    assert float(jnp.min(jnp.where(pairs, gap, jnp.inf))) > 0.
    print("reset counts", np.bincount(counts), "min clearance", float(gap[pairs].min()))

    demos, _ = jax.jit(jax.vmap(env.reset_deterministic))(jnp.arange(env.demo_count))
    np.testing.assert_array_equal(demos.env_states.valid.sum(-1), [0, 3, 2, 8, 4])
    assert demos.nodes.shape == (5, 12, 13) and demos.edges.shape == (5, 10, 6)
    np.testing.assert_array_equal(demos.env_states.route, [2, 2, 2, 0, 2])
    features = np.asarray(demos.nodes[:, 3:11, 6:10])
    valid = np.asarray(demos.env_states.valid)
    kinds = np.asarray(demos.env_states.kind)[valid]
    assert not features[~valid].any()
    np.testing.assert_array_equal(features[valid], np.eye(4)[kinds])
    idle = tree_index(demos, 0)
    # Compare the two arms at exactly the same separating contact.
    st = idle.env_states
    xy = st.agent[0, :2] + jnp.array([cfg["ego_lr"] - cfg["ego_bb_size"][0] + .01, 0.])
    overlap = st._replace(valid=st.valid.at[0].set(True),
                          obstacle=st.obstacle.at[0, :2].set(xy).at[0, 2].set(1.))
    arms = [make_env("AHEOMTraffic", 1, num_obs=8, comm_radius=60.) for _ in range(2)]
    legacy = SimpleNamespace(env="AHEOMTraffic", name="reward_v1")
    assert arms[0].configure_traffic(checkpoint=legacy) == ("reward_v1", False)
    assert arms[1].configure_traffic("reward_v1", True) == ("reward_v1", True)
    assert env.configure_traffic() == ("original", False)
    assert v2.configure_traffic() == ("reward_v1", True)
    assert arms[0].params["aheom_horizon"] == 1.5 and v2.params["aheom_horizon"] == 1.
    probe = make_env("AHEOMTraffic", 1, num_obs=8, comm_radius=60.)
    saved = SimpleNamespace(env="AHEOMTraffic", aheom_horizon=.75)
    probe.configure_traffic(checkpoint=saved)
    turning = st._replace(obstacle=st.obstacle.at[:, 5].set(.2))
    np.testing.assert_allclose(probe.lateral_extension(turning), env.lateral_extension(turning) / 2)
    probe.configure_traffic(checkpoint=saved, horizon=1.)
    assert probe.params["aheom_horizon"] == 1. and env.params["aheom_horizon"] == 1.5
    for invalid in (0., -1., float("nan"), float("inf")):
        with np.testing.assert_raises(ValueError):
            probe.configure_traffic(horizon=invalid)
    def compare(graph):
        action = jnp.zeros((1, 2))
        return tuple((arm.get_reward(graph, action), *arm.get_cost(graph, action)) for arm in arms)
    paired = jax.jit(compare)
    (ra, ca, actual), (rb, cb, real) = paired(env.get_graph(overlap))
    np.testing.assert_array_equal(ra, rb)
    np.testing.assert_array_equal(actual, real)
    np.testing.assert_array_equal(ca[:, ::2], cb[:, ::2])
    assert real[0, 1] > 0. and ca[0, 1] <= 0. and cb[0, 1] >= 1. + real[0, 1]
    a, b = paired(idle)
    for original, guarded in zip(a, b):
        np.testing.assert_array_equal(original, guarded)
    print("paired cost without / with guard", ca[0, 1], cb[0, 1])
    poison = idle.env_states._replace(
        obstacle=jnp.tile(idle.env_states.agent, (8, 1)),
        contact_cache=jnp.ones((1, 8, 3)), kind=jnp.full((8,), scenes.WALKER))
    bad = env.get_graph(poison)
    for field in ("nodes", "edges", "receivers", "senders", "states"):
        np.testing.assert_array_equal(getattr(idle, field), getattr(bad, field))
    assert int((bad.receivers == 0).sum()) == 2
    run = jax.jit(lambda graph, action: env.step(graph, action, True))
    zero = jnp.zeros((1, 2))
    out = run(bad, zero)
    assert not out[-1]["aheom"].active.any()
    assert not out[0].env_states.contact_cache.any()
    assert out[3][0, 1] == -3 and out[4][0, 1] == -3 and not env.unsafe_mask(bad).any()
    for i in (1, 2, 3, 4):
        g = tree_index(demos, i)
        result = run(g, zero)
        sol = result[-1]["aheom"]
        assert not jnp.any(sol.active & ~g.env_states.valid)
        assert not sol.failed.any()
        assert jnp.isfinite(result[3]).all() and jnp.isfinite(result[4]).all()
    g = idle
    for _ in range(40):
        g = run(g, jnp.array([[-1., 0.]]))[0]
    assert g.env_states.agent[0, 4] == 0.
    np.testing.assert_array_equal(run(g, zero)[0].env_states.agent, g.env_states.agent)
    assert run(g, jnp.array([[1., 0.]]))[0].env_states.agent[0, 4] > 0.
    print("empty slots, contact cache, stop, hold and restart passed")

    # Each actual physical footprint touches at its own half-length.
    def probe(kind, delta):
        st = idle.env_states
        length = env.sizes[kind, 0]
        xy = st.agent[0, :2] + jnp.array([cfg["ego_lr"] +
              .5*(cfg["ego_bb_size"][0]+length)+delta, 0.])
        obs = st.obstacle.at[0, :2].set(xy).at[0, 2].set(1.)
        st = st._replace(kind=st.kind.at[0].set(kind), valid=st.valid.at[0].set(True), obstacle=obs)
        return env._physical_alpha(st)[0], env._obstacles(st, zero)[1].alpha[0, 0]
    physical, predicted = jax.jit(jax.vmap(jax.vmap(probe, (None, 0)), (0, None)))(
        jnp.arange(4), jnp.array([-.02, 0., .02]))
    np.testing.assert_allclose(physical[:, 1], 1., atol=3e-6)
    assert (physical[:, 0] < 1).all() and (physical[:, 2] > 1).all()
    assert (predicted[:, 1] < 1).all() and (predicted[:, 1] > 0).all()
    print("four physical contact scales", physical[:, 1], "envelope scales", predicted[:, 1])

    def advance(st):
        return scenes.advance(st, env.dt, env.sizes[st.kind], cfg["ego_bb_size"], cfg["ego_lr"])
    def drive(st):
        return jax.lax.fori_loop(0, 300, lambda _, s: advance(s), st)
    final = jax.jit(jax.vmap(drive))(demos.env_states)
    np.testing.assert_allclose(final.obstacle[1, 0, 1], 5., atol=1e-4)
    np.testing.assert_allclose(final.obstacle[2, 0, 1], -1.85, atol=1e-4)
    np.testing.assert_array_equal(final.obstacle[4, 0], demos.env_states.obstacle[4, 0])
    car = tree_index(demos, 3).env_states
    ahead = car.obstacle[0].at[0].add(-5.-cfg["ego_lr"]).at[4].set(0.)
    assert advance(car._replace(agent=ahead[None])).obstacle[0, 4] < car.obstacle[0, 4]
    print("crossing, diagonal entry, parked and leader braking passed")


if __name__ == "__main__":
    check()
