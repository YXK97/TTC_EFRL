"""Turning AHEOM regression tests. Run with python -m scripts.turn_check."""
import jax
import jax.numpy as jnp
import numpy as np

from defmarl.aheom.geometry import BOX_TO_AXIS, Shape, boundary, obstacle_motion
from defmarl.aheom.render import contours
from defmarl.aheom.solver import solve, pose_scale
from defmarl.env import make_env, traffic_scenes as scenes
from defmarl.utils.utils import tree_index
from scripts.aheom_check import reference


def check_gradients():
    # Exercise both sides of the lateral expansion and reverse longitudinal motion.
    poses = np.array([[6., 3., np.pi/2], [-4., 3., .65], [2.6, -1.2, -.7],
                      [8., -2., .3], [-9., 3., -1.1], [5., -2.1, .15],
                      [2.1, 1.6, .9], [-1.5, -1.7, -1.2]])
    vx = np.array([6., 1., 0., 2., -3., 4., 3., 2.])
    omega = np.array([.3, -.22, .18, -.32, .15, -.27, .23, -.28])
    sizes = np.repeat([[4., 2.], [2.625, 1.647], [1.8, .7], [.6, .6]], 2, axis=0)
    ext, lat = 1.5*vx, 1.5*omega*sizes[:, 0]/2
    pairs = np.column_stack((poses[:, :2], np.cos(poses[:, 2]), np.sin(poses[:, 2]), ext, lat))
    def probe(pose, p, dims):
        shape = Shape(length=dims[0]*BOX_TO_AXIS, width=dims[1]*BOX_TO_AXIS)
        value, grad = jax.value_and_grad(pose_scale)(pose, p[4], shape, p[5])
        retry = solve(p, shape=shape, stages=(0, 0))
        cold = solve(p, shape=shape)
        prev = solve(p.at[5].multiply(-.9), shape=shape)
        warm = solve(p, prev.cache, shape=shape)
        return value, grad, retry.alpha, warm.alpha, retry.failed | warm.failed | cold.failed
    value, grad, retry, warm, failed = jax.jit(jax.vmap(probe))(poses, pairs, sizes)
    assert not failed.any()
    chi = obstacle_motion(jnp.asarray(pairs), grad, jnp.asarray(vx), jnp.asarray(omega))
    scales, grads, motion = [], [], []
    h = 1e-4
    for pose, v, w, dx, dy, size in zip(poses, vx, omega, ext, lat, sizes):
        def f(q):
            return reference(q, dx, dy, size)
        def moving(t):
            # Exact constant-turn centre trajectory; ego held fixed in the world frame.
            c, s = np.cos(w*t), np.sin(w*t)
            x, y = pose[:2] - v/w*np.array([s, 1-c])
            return f([c*x+s*y, -s*x+c*y, pose[2]-w*t])
        scales.append(f(pose))
        grads.append([(f(pose+d)-f(pose-d))/(2*h) for d in np.eye(3)*h])
        motion.append((moving(h)-moving(-h))/(2*h))
    for name, a, b, tol in [('alpha', value, scales, 1e-4), ('gradient', grad, grads, 1e-3),
                            ('chi', chi, motion, 1e-3), ('fallback', retry, scales, 1e-4),
                            ('warm', warm, scales, 1e-4)]:
        print(name, 'max error', np.max(abs(np.asarray(a)-b)))
        np.testing.assert_allclose(a, b, atol=tol, rtol=0)

    def compare(p):
        old, new = solve(p[:5]), solve(p.at[5].set(0.))
        return old.alpha-new.alpha, old.gradient-new.gradient, old.failed | new.failed
    diff, dg, failed = jax.jit(jax.vmap(compare))(jnp.asarray(pairs))
    assert not failed.any()
    np.testing.assert_allclose(diff, 0., atol=1e-5)
    np.testing.assert_allclose(dg, 0., atol=1e-4)
    shape = Shape(length=sizes[:, :1]*BOX_TO_AXIS, width=sizes[:, 1:]*BOX_TO_AXIS)
    _, outline = contours(jnp.array(vx), 1.5, shape, jnp.array(lat))
    residual = boundary(outline[..., 0], outline[..., 1], ext[:, None], shape, lat[:, None])[0]
    np.testing.assert_allclose(residual, 0., atol=4e-6)
    assert np.all(np.sign(np.asarray(outline[:, 32, 1]+outline[:, 96, 1])) == np.sign(omega))
    print('zero-rate equivalence and rendered asymmetric contours passed')


def check_traffic():
    env = make_env("AHEOMTraffic", 1, num_obs=8, comm_radius=60.)
    cfg = env.params
    keys = jax.random.split(jax.random.PRNGKey(24), 1024)
    graphs, _ = jax.jit(jax.vmap(env.reset))(keys)
    st = graphs.env_states
    flow = np.asarray(st.flow)
    counts = np.bincount(flow[flow >= 0], minlength=7)
    assert counts.min() > 0
    print("random S4 flows and S3 count", counts)
    assert set(np.asarray(st.kind)[flow == scenes.ENTRY, 0]) == {0, 1, 2}
    assert (np.asarray(st.route)[(flow >= 0) & (flow < 6)] == scenes.MANEUVER_LEFT).all()

    def trace(initial):
        def step(state, _):
            nxt = scenes.advance(state, env.dt, env.sizes[state.kind],
                                 cfg["ego_bb_size"], cfg["ego_lr"])
            return nxt, state.obstacle[0]
        return jax.lax.scan(step, initial, None, length=512)[1]

    # Use only randomized resets. The first actor in each flow reaches the junction.
    subset = jax.tree_util.tree_map(lambda x: x[np.flatnonzero(flow >= 0)], st)
    paths = np.asarray(jax.jit(jax.vmap(trace))(subset))
    types = flow[flow >= 0]
    turn, entry = types < 3, types == scenes.ENTRY
    rates = paths[:, :, 5]
    assert (rates[turn].max(1) > .1).all()
    assert not rates[~turn & ~entry].any()
    assert (rates[entry].max(1) > .01).all() and (rates[entry].min(1) < -.01).all()
    np.testing.assert_allclose(paths[entry, -1, 1], -scenes.LANE_Y, atol=1e-5)
    np.testing.assert_allclose(paths[entry, -1, 2], 1., atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(paths[:, :, 2:4], axis=-1), 1., atol=1e-6)
    # The centred difference averages over 0.1 s. At joins the interval
    # straddles two paths, so check the two-sided bounds instead.
    heading = np.unwrap(np.arctan2(paths[..., 3], paths[..., 2]), axis=1)
    numerical = (heading[:, 2:]-heading[:, :-2])/(2*env.dt)
    joins = (rates[:, 2:] == 0.) != (rates[:, :-2] == 0.)
    np.testing.assert_allclose(numerical[~joins], rates[:, 1:-1][~joins], atol=.002)
    lo, hi = np.minimum(rates[:, :-2], rates[:, 2:]), np.maximum(rates[:, :-2], rates[:, 2:])
    assert ((numerical[joins] >= lo[joins]-.0001) & (numerical[joins] <= hi[joins]+.0001)).all()
    # Verify every sampled point of the three left turns fits the road,
    # including the corners of the largest obstacle body.
    def road(flow_id):
        poses = scenes.junction_pose(flow_id, jnp.linspace(-12., scenes.ARC+12., 600), jnp.ones(600))
        h = poses[:, 2:4]
        corners = (poses[:, None, :2] + jnp.array([2., 2., -2., -2.])[None, :, None]*h[:, None]
                   + jnp.array([1., -1., 1., -1.])[None, :, None]*(h[:, None, ::-1]*jnp.array([-1., 1.])))
        return corners
    corners = np.abs(np.asarray(jax.vmap(road)(jnp.arange(3)))).reshape(-1, 2)
    curb = np.abs(np.asarray(env.corner_vertices()[2]))
    permitted = np.interp(corners[:, 0], curb[::-1, 0], curb[::-1, 1])
    assert np.all((corners[:, 0] <= curb[-1, 0]) | (corners[:, 1] <= permitted))
    print("turns, both signs of entry curvature and yaw rates passed")

    # Validate full Eq. (33)-(36) wiring, including rotating ego rear-axle offset.
    sample = tree_index(st, np.flatnonzero(flow == 1)[0])
    ego = jnp.array([[6.-cfg["ego_lr"], 3., 1., 0., 4., .09]])
    obs = sample.obstacle.at[0].set(jnp.array([0., 0., 1., 0., 6., .3]))
    sample = sample._replace(agent=ego, obstacle=obs, kind=sample.kind.at[0].set(scenes.CAR),
                             valid=jnp.arange(8) == 0)
    action = jnp.array([[0., .09]])
    raw, result, _, hd, norm, _ = jax.jit(env._obstacles)(sample, action)
    assert not result.failed.any() and result.active.sum() == 1
    def moving(t):
        e = 4*np.tan(.09)/cfg["ego_L"]*t
        o = .3*t
        x = 6.+4*t + cfg["ego_lr"]*(np.cos(e)-1) - 20*np.sin(o)
        y = 3.+cfg["ego_lr"]*np.sin(e) - 20*(1-np.cos(o))
        q = [x*np.cos(o)+y*np.sin(o), -x*np.sin(o)+y*np.cos(o), e-o]
        return reference(q, 9., .9)
    derivative = (moving(1e-4)-moving(-1e-4))/2e-4
    expected = cfg["aheom_beta"]-moving(0.) + (
        cfg["aheom_epsilon"]*float(norm[0, 0])-derivative)/cfg["aheom_lambda"]
    np.testing.assert_allclose(hd[0, 0], derivative, atol=1e-3)
    np.testing.assert_allclose(raw[0, 0], expected, atol=1e-3)
    print("moving ego and obstacle h_dot error", abs(float(hd[0, 0])-derivative))


if __name__ == "__main__":
    check_gradients()
    check_traffic()
