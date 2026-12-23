"""Scripted single-ego observer for inspecting random AHEOMTraffic samples in test.py."""
import jax.numpy as jnp

from defmarl.env import traffic_scenes as sc


def observer(env, graph, z, tick):
    """Simple preview-point tracking and staged braking. Never used by the trainer."""
    st = graph.env_states
    ego, obs = st.agent[0], st.obstacle
    t = tick*env.dt
    # Keep the ego behind the primary actor to expose NPC behaviour. In S5
    # stop before the parked vehicle, leaving room for the passer to return.
    dx = obs[:, 0]-ego[0]
    ahead = st.valid & (dx > 0.) & (obs[:, 2] > .8) & (obs[:, 1] < -.5)
    lead = jnp.min(jnp.where(ahead, jnp.maximum(0., dx-7.)*.8, jnp.inf))
    cruise = st.goal[0, 4]
    target = jnp.minimum(lead, cruise)
    # On the exit arm the crossing is along x, not y.
    on_exit = jnp.abs(obs[0, 1]) > sc.TURN_HALF
    direction = jnp.where(st.route == sc.MANEUVER_LEFT, 1., -1.)
    distance = jnp.where(on_exit, (obs[0, 1]-ego[1])*direction, dx[0])
    uncleared = jnp.where(on_exit, direction*obs[0, 0] > -.25, obs[0, 1] < .25)
    crossing_stop = jnp.sqrt(4.*jnp.maximum(distance-6., 0.))
    target = jnp.where((st.scene_id == sc.CROSSING) & uncleared,
                       jnp.minimum(crossing_stop, cruise), target)
    target = jnp.where(st.scene_id == sc.LEFT, jnp.where(t < 5., .56*cruise, cruise), target)
    braking = (st.scene_id == sc.NORMAL) & (t > 1.5) & (t < 5.5)
    target = jnp.where(braking, 0., target)
    accel = jnp.clip((target-ego[4])*3., -3.5, 2.)
    delta = st.goal[1, :2]-ego[:2]
    lateral = delta[1]*ego[2]-delta[0]*ego[3]
    steer = jnp.arctan2(2*env.params["ego_L"]*lateral, jnp.dot(delta, delta))
    lo, hi = env.action_lim()
    action = 2*(jnp.array([[accel, steer]])-lo)/(hi-lo)-1
    return jnp.clip(action, -1., 1.), tick+1
