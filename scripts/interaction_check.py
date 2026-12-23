"""Randomized traffic regression with full-episode oriented-box checks."""
import argparse
import jax
import jax.numpy as jnp
import numpy as np

from defmarl.env import make_env, traffic_rules as rules, traffic_scenes as sc
from scripts.traffic_preview import observer


def separation(obs, valid, sizes):
    """SAT signed separation on the four body axes, positive for disjoint boxes.

    The pedestrian's bounding square is conservative for its physical disc.
    """
    d = obs[:, None, :2] - obs[None, :, :2]
    h = obs[:, 2:4]
    n = jnp.column_stack((-h[:, 1], h[:, 0]))
    c, s = jnp.abs(h@h.T), jnp.abs(n@h.T)
    a, b = sizes[:, 0]/2, sizes[:, 1]/2
    gx = jnp.abs((d*h[:, None]).sum(-1)) - a[:, None] - c*a - s*b
    gy = jnp.abs((d*n[:, None]).sum(-1)) - b[:, None] - s*a - c*b
    g = jnp.maximum(gx, gy)
    pairs = valid[:, None] & valid[None, :] & ~jnp.eye(len(obs), dtype=bool)
    return jnp.min(jnp.where(pairs, jnp.maximum(g, g.T), jnp.inf))


def check(env_id="AHEOMTraffic"):
    env = make_env(env_id, 1, num_obs=8, comm_radius=60.)
    cfg = env.params
    def run(key):
        graph, _ = env.reset(key)
        initial = graph.env_states
        sizes = env.sizes[initial.kind]
        rear = (initial.scene_id == sc.NORMAL) & initial.valid[1] & (initial.obstacle[1, 2] > 0.)
        # S3/5 must leave room to brake at reset even if the lead vehicle stops.
        gap = initial.obstacle[:, 0]-initial.agent[0, 0]-cfg["ego_lr"]-.5*(sizes[:, 0]+env.sizes[0, 0])
        lane = initial.valid & (initial.obstacle[:, 2] > .9) & (gap > 0.)
        stopping = initial.agent[0, 4]**2/(2*(-cfg["min_accel"]))+initial.agent[0, 4]*env.dt
        brake_margin = jnp.min(jnp.where(lane, gap-stopping, jnp.inf))

        def body(st, tick):
            obs = st.obstacle
            action, _ = observer(env, env.get_graph(st), None, tick)
            # In rear-following scenes give the leader a full braking challenge.
            action = action.at[0, 0].set(jnp.where(rear & (tick < 60), -1., action[0, 0]))
            nxt = sc.advance(st, env.dt, sizes, cfg["ego_bb_size"], cfg["ego_lr"])
            ego = env.agent_step_euler(st.agent, env.transform_action(action))
            nxt, _ = env._targets(nxt._replace(agent=ego))
            # After the ego turns, the former follower continues straight.
            # Test oriented footprints rather than x order on different roads.
            centre = st.agent[0].at[:2].add(cfg["ego_lr"]*st.agent[0, 2:4])
            behind = separation(jnp.stack((centre, obs[1])), jnp.ones(2, bool),
                                jnp.stack((env.sizes[0], sizes[1])))
            accel = (nxt.obstacle[:, 4]-obs[:, 4])/env.dt
            return nxt, jnp.stack((separation(obs, st.valid, sizes), obs[1, 4], behind,
                                    st.bypass, obs[1, 1], obs[1, 5], accel.min(), accel.max()))
        final, log = jax.lax.scan(body, initial, jnp.arange(512))
        return (initial.scene_id, initial.bypass, initial.kind[1], rear, brake_margin,
                log[:, 0].min(), log[:, 1].min(), log[:, 2].min(), (log[:, 3]==rules.WAIT).sum(),
                final.bypass, final.obstacle[1, 1], log[:, 5].min(), log[:, 5].max(),
                final.obstacle[1, 4], jnp.isfinite(log[:, 1:]).all(), log[:, 6].min(), log[:, 7].max(),
                initial.route, initial.kind[0], initial.obstacle[0, :4], final.obstacle[0, :2],
                initial.valid.sum())

    fn = jax.jit(jax.vmap(run))
    keys = jax.random.split(jax.random.PRNGKey(312), 1024)
    results = [jax.device_get(fn(chunk)) for chunk in jnp.split(keys, 8)]
    (scene, phase, kind, rear, margin, gap, low, rear_gap, waits, last, y, neg, pos, v, ok, amin, amax,
     route, primary, start, end, count) = (np.concatenate(col) for col in zip(*results))
    cross = scene == sc.CROSSING
    np.testing.assert_allclose(end[cross], start[cross, :2]+10*start[cross, 2:], atol=.01)
    if env_id == "AHEOMTrafficV2":
        exit_arm = np.abs(start[:, 1]) > sc.TURN_HALF
        assert not np.any(cross & exit_arm & (route == sc.MANEUVER_STRAIGHT))
        for turn, sign in ((sc.MANEUVER_LEFT, 1), (sc.MANEUVER_RIGHT, -1)):
            assert np.any((scene == sc.NORMAL) & (route == turn) & (count == 0))
            out = cross & exit_arm & (route == turn)
            assert np.all(start[out, 1]*sign > sc.TURN_HALF)
            assert np.all(start[out, 2] == -sign)
        variant = np.where(route == sc.MANEUVER_STRAIGHT, 0, 1+route+2*exit_arm)
        for who in (sc.WALKER, sc.CYCLE):
            counts = np.bincount(variant[cross & (primary == who)], minlength=5)
            print(sc.KINDS[who], 'straight / before L,R / after L,R', counts)
            assert np.all(counts > 0)
    else:
        assert np.all(route[cross] == sc.MANEUVER_STRAIGHT)
    bypass = phase != rules.NONE
    bike = bypass & (kind == sc.CYCLE)
    wait = bypass & (waits > 0)
    print('scene counts', np.bincount(scene), 'bypass / bike / yield / rear',
          bypass.sum(), bike.sum(), wait.sum(), rear.sum())
    print('minimum NPC separation, rear gap, initial braking margin', gap.min(), rear_gap[rear].min(), margin.min())
    print('obstacle acceleration range', amin.min(), amax.max())
    assert amin.min() >= -rules.BRAKE-1e-4 and amax.max() <= rules.ACCEL+1e-4
    print('overlaps by scene', np.bincount(scene[gap <= 0], minlength=5),
          'unfinished', np.count_nonzero(last[bypass] != rules.CLEAR))
    assert ok.all() and gap.min() > 0 and margin.min() > 0
    assert rear.any() and rear_gap[rear].min() > 0 and (low[rear] < .1).all() and (v[rear] > 0).all()
    assert wait.any() and (low[wait] < .1).any() and bike.any() and not wait[bike].any()
    assert (last[bypass] == rules.CLEAR).all()
    np.testing.assert_allclose(y[bypass], -sc.LANE_Y, atol=1e-4)
    assert (neg[bypass] < 0).all() and (pos[bypass] > 0).all()
    print('512-step interactions passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=("AHEOMTraffic", "AHEOMTrafficV2"), default="AHEOMTraffic")
    check(parser.parse_args().env)
