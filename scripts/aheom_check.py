"""Independent geometry, gradient and environment checks. Run as a module."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from defmarl.aheom.geometry import Shape
from defmarl.aheom.solver import pose_scale, solve
from defmarl.env import make_env


def reference(pose, extension, lateral=0., size=(4., 2.)):
    """Float64 SLSQP on (px,py,alpha), including Eq. (26)'s midpoint penalty."""
    X, Y, angle = pose
    c, s = np.cos(angle), np.sin(angle)
    # Derive the axes independently from the rectangle corner condition.
    a, b, length0, width0 = np.array([1.3125, .8235, size[0]/2, size[1]/2]) / np.sqrt(np.sqrt(.5))

    def objective(z):
        return z[2] + 1e-6 * ((z[0]-X/2)**2 + (z[1]-Y/2)**2)

    def constraints(z):
        x, y, scale = z
        u = ((x-X)*c + (y-Y)*s)/a
        v = ((y-Y)*c - (x-X)*s)/b
        length = length0 + (abs(extension) + extension*np.tanh(2*x))/2
        width = width0 + (abs(lateral) + lateral*np.tanh(2*y))/2
        return [scale - (u**4 + v**4)**.25, 1 - (x/length)**4 - (y/width)**4]

    def optimize(start):
        return minimize(objective, start, method="SLSQP",
                        bounds=[(None, None), (None, None), (1e-3, None)],
                        constraints=dict(type="ineq", fun=constraints),
                        options=dict(ftol=1e-11, maxiter=300))

    result = optimize([0., 0., np.hypot(X, Y)*2])
    if not result.success:
        # Restart slightly inside both constraints if the line search stalls.
        result = optimize(result.x * [.99, .99, 1.] + [0., 0., 1.])
    assert result.success, result.message
    return result.x[2]


def check_solver():
    poses = np.array([[6., 3., np.pi/2], [-4., 3., .65], [2.6, -1.2, -.7],
                      [8., -2., .3], [-9., 3., -1.1], [5., 1.2, .15]])
    extensions = np.array([9., 1., 0., 3., -5., 7.])
    grads = []
    scales = []
    for pose, extension in zip(poses, extensions):
        scales.append(reference(pose, extension))
        h = 1e-4
        grads.append([(reference(pose+step, extension)-reference(pose-step, extension))/(2*h)
                      for step in np.eye(3)*h])

    fn = jax.jit(jax.vmap(jax.value_and_grad(pose_scale)))
    values, gradients = fn(jnp.asarray(poses), jnp.asarray(extensions))
    np.testing.assert_allclose(values, scales, atol=1e-4, rtol=0)
    np.testing.assert_allclose(gradients, grads, atol=1e-3, rtol=0)
    print("max scale / gradient errors", np.max(abs(values-np.array(scales))),
          np.max(abs(gradients-np.array(grads))))

    a, length = Shape().a, Shape().length
    cases = jnp.array([[6., 3., 0., 1., 9.], [0., 0., 1., 0., 0.],
                       [length+.0005, 0., 1., 0., 0.], [length+a, 0., 1., 0., 0.],
                       [length+.5*a, 0., 1., 0., 0.], [120., 30., 1., 0., 3.],
                       [1.4315555, .99998945, -.94038063, -.3401242, 7.949956]])
    # Force the independent fallback, including a perpendicular encounter.
    out = jax.jit(lambda x: solve(x, active=x[:, 0]<100, stages=(0, 0)))(cases)
    assert out.fallback[0] and not out.failed.any()
    np.testing.assert_allclose(out.alpha, [scales[0], .001, .001, 1., .5, 0., .001], atol=1e-5)
    np.testing.assert_array_equal(out.floor, [False, True, True, False, False, False, True])
    np.testing.assert_array_equal(out.gradient[[1, 2, 5], :], 0.)
    np.testing.assert_array_equal(out.cache[[1, 2, 5], :], 0.)
    print("contact, floor, inactive and fallback checks passed")

    # The next obstacle grows. Remap the previous normalized contact and
    # compare the converged solution to an independent cold start.
    next_pair = cases[0].at[4].add(.01)
    # At this displacement both physical rectangles overlap at a corner.
    # The old inscribed model gave alpha=1.3053 for this pair.
    overlap = jnp.array([3.2, 1.7, 1., 0., 0.])
    pairs = jnp.stack([next_pair, next_pair, overlap])
    cache = jnp.zeros((3, 3)).at[0].set(out.cache[0])
    result = jax.jit(solve)(pairs, cache)
    assert result.warm[0] and not result.warm[1] and not result.failed.any()
    np.testing.assert_allclose(result.alpha[0], result.alpha[1], atol=1e-5)
    np.testing.assert_allclose(result.gradient[0], result.gradient[1], atol=1e-4)
    assert 0 < result.alpha[2] < 1
    np.testing.assert_allclose(result.alpha[2], reference([3.2, 1.7, 0.], 0.), atol=1e-5)


def check_environment():
    env = make_env("AHEOMCross", 1, num_obs=2, max_step=16)

    def check(key):
        initial, _ = env.reset(key)
        state = initial.env_states
        # Two aligned cars. Expanded envelope overlaps ego while physical
        # rectangles are still 8 - (2 + 1.3125) metres apart.
        ego = jnp.array([[8., -1.85, 1., 0., 4., 0.]])
        obs = jnp.array([[90., -1.85, 1., 0., 0., 0.], [0., -1.85, 1., 0., 6., 0.]])
        graph = env.get_graph(state._replace(agent=ego, obstacle=obs))
        action = jnp.zeros((1, 2))
        physical = env.transform_action(action)
        _, _, _, cost, real, _, info = env.step(graph, action, True)
        other, _ = env.get_cost(graph, physical.at[0, 1].set(.15))
        unsafe = env.unsafe_mask(graph)
        diag = env.get_safety_diagnostics(graph, physical)
        # Rear-end approach with static target. The geometry is safe, while
        # the analytic ISSf residual is positive at this speed.
        approaching = state._replace(agent=ego.at[0, 0].set(-5.5),
                                     obstacle=obs.at[1, 4].set(0.))
        approach, _ = env.get_cost(env.get_graph(approaching), physical)
        return state.contact_cache, cost, real, other, unsafe, info["aheom"], diag, approach

    cache, cost, real, other, unsafe, sol, diag, approach = jax.jit(check)(jax.random.PRNGKey(23))
    assert not cache.any() and not unsafe.any()
    assert not sol.active[0, 0] and sol.floor[0, 1]
    assert cost[0, 1] > 0 and real[0, 1] < 0
    np.testing.assert_allclose(cost[0, 2], other[0, 2])
    np.testing.assert_allclose(real[0, 2], 1 - diag.boundary_alpha[0])
    a, length = Shape().a, Shape().length
    raw = 1.05 - (5.5-length)/a + (4/a + .02/a**2)/1.5
    np.testing.assert_allclose(approach[0, 1], raw+1, atol=1e-5)
    print("independent physical labels, cache reset, gate and road checks passed")


def check_render_geometry():
    from types import SimpleNamespace
    from defmarl.aheom.geometry import boundary
    from defmarl.aheom.render import contours, vehicle_geometry, z_color
    from defmarl.env.designed_scene_gen_intersection_split_dynamic import _path_geometry

    env = make_env("AHEOMCross", 1, num_obs=2, max_step=16)
    cfg = env.params
    shape = env.aheom_shape
    np.testing.assert_allclose(shape, Shape(), rtol=1e-6)
    np.testing.assert_allclose(cfg["ego_bb_size"], [2.625, 1.647])
    np.testing.assert_allclose(cfg["obst_bb_size"], [4., 2.])
    speeds = jnp.array([-6., 0., 3., 8.])
    signs = jnp.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    corners = signs * cfg["ego_bb_size"]/2
    np.testing.assert_allclose((corners/jnp.array([shape.a, shape.b]))**4, .5, atol=1e-6)
    x, y = (signs * cfg["obst_bb_size"]/2).T
    corner_f = boundary(x, y, speeds[:, None]*cfg["aheom_horizon"], shape)[0]
    np.testing.assert_allclose(corner_f[1], 0., atol=1e-6)
    assert np.all(np.asarray(corner_f) <= 1e-6)
    ego, obs = contours(speeds, cfg["aheom_horizon"], shape)
    # Samples at 45, 135, 225 and 315 degrees land on the four physical corners.
    idx = np.arange(len(ego)//8, len(ego), len(ego)//4)
    np.testing.assert_allclose(abs(ego[idx]), abs(corners), atol=2e-6)
    np.testing.assert_allclose(abs(obs[1, idx]), abs(signs)*cfg["obst_bb_size"]/2, atol=2e-6)
    residual = boundary(obs[..., 0], obs[..., 1],
                        speeds[:, None]*cfg["aheom_horizon"], shape)[0]
    np.testing.assert_allclose(residual, 0., atol=3e-6)
    np.testing.assert_allclose((ego[:, 0]/shape.a)**4+(ego[:, 1]/shape.b)**4, 1., atol=1e-6)
    center, box, *_ = vehicle_geometry(np.array([1., 2., 0., 1., 0., 0.]),
                                       cfg["ego_lr"], np.asarray(cfg["ego_bb_size"]), np.asarray(ego))
    np.testing.assert_allclose(center, [1., 2.+cfg["ego_lr"]])
    np.testing.assert_allclose(box.mean(0), center)
    assert z_color(0)[2] > z_color(.5)[2] > z_color(1)[2]
    assert z_color(0)[0] < z_color(.5)[0] < z_color(1)[0]

    # Touch every chord at its midpoint with the outward-most corner of
    # an axis-aligned ego. Moving +/- 2 cm must flip the physical label.
    assert env.configure_corners() == 8
    assert env.corner_vertices().shape == (4, 9, 2)
    # Check both lanes of all three WestEnter routes at the reference spacing.
    def route(maneuver, lane):
        xy, heading, _, _ = jax.vmap(_path_geometry, (0, None, None, None))(
            jnp.arange(1001)*.1, 3, maneuver, lane)
        states = jnp.concatenate((xy, heading, jnp.zeros_like(xy)), axis=-1)
        return jnp.min(jax.vmap(env._intersection_alpha)(states))

    minima = jax.jit(jax.vmap(route))(jnp.repeat(jnp.arange(3), 2), jnp.tile(jnp.arange(2), 3))
    assert np.all(np.asarray(minima) > cfg["alpha_thresh"]), minima
    print("WestEnter minimum road scales (left/right/straight, two lanes)", minima)

    legacy = SimpleNamespace(env="AHEOMCross")
    current = SimpleNamespace(env="AHEOMCross", corner_segments=8)
    assert env.configure_corners(checkpoint=legacy) == 1
    assert env.configure_corners(checkpoint=current) == 8
    assert env.configure_corners(1, current) == 1
    old = np.asarray(env.corner_vertices())
    assert old.shape == (4, 2, 2)
    for count in (1, 8):
        cfg["corner_segments"] = count
        corners = np.asarray(env.corner_vertices())
        assert corners.shape == (4, count+1, 2)
        np.testing.assert_allclose(corners[:, [0, -1]], old, atol=1e-6)
        mid = ((corners[:, 1:] + corners[:, :-1])/2).reshape(-1, 2)
        positions = mid - np.sign(mid)*np.asarray(cfg["ego_bb_size"])/2 - [cfg["ego_lr"], 0.]
        poses = positions[:, None] + np.sign(mid[:, None])*np.array([-.02, 0., .02])[:, None]
        states = np.concatenate((poses, np.tile([1., 0., 0., 0.], (*poses.shape[:2], 1))), -1)
        scales = np.asarray(jax.jit(jax.vmap(jax.vmap(env._intersection_alpha)))(states))
        np.testing.assert_allclose(scales[:, 1], 1., atol=1e-5)
        assert np.all(scales[:, 0] > 1) and np.all(scales[:, 2] < 1)
    print("rendered contours, z palette and all road chords passed")


if __name__ == "__main__":
    check_solver()
    check_environment()
    check_render_geometry()
