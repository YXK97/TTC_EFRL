"""WestEnter with AHEOM obstacle costs and geometric road costs."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from defmarl.aheom.geometry import BOX_TO_AXIS, Shape, local_pair, obstacle_motion
from defmarl.aheom.solver import solve
from defmarl.utils.scaling_lowspeed import scaling_calc_parameterized
from .mve_intersection_lowspeed_ISSf_CBF_dynamic import (
    IntersectionSafetyDiagnostics, intersection_corner_extreme_points,
)
from .mve_intersection_lowspeed_ISSf_CBF_dynamic_WestEnter_new_scaling import (
    _parameterized_corner_alpha_without_gate,
)
from .mve_intersection_lowspeed_ISSf_CBF_dynamic_WestEnter_new_scaling_preview import (
    MVEIntersectionLowSpeedISSfCBFDynamicWestEnterNewScalingPreview as WestPreview,
)


class CrossState(NamedTuple):
    agent: jax.Array
    goal: jax.Array
    obstacle: jax.Array
    dynamic_obstacle_accel: jax.Array
    dynamic_obstacle_target_speed: jax.Array
    scene_id: jax.Array
    contact_cache: jax.Array  # [ego, obstacle, (u, y, valid)], not a node feature

    @property
    def n_agent(self):
        return self.agent.shape[0]


class AHEOMCross(WestPreview):
    """WestEnter dynamics and preview graph with eight chords per road corner."""

    PARAMS = dict(
        WestPreview.PARAMS,
        corner_segments=8,
        aheom_horizon=1.5,
        aheom_k=2.,
        aheom_floor=1e-3,
        aheom_reg=1e-6,
        aheom_beta=1.05,
        aheom_lambda=1.5,
        aheom_epsilon=.02,
        aheom_gate=True,
        aheom_distance=20.,
        aheom_time=3.,
        aheom_warm=True,
    )

    def configure_corners(self, segments=None, checkpoint=None):
        """Resolve geometry before JIT. Pre-versioning AHEOM runs used one chord."""
        if segments is None:
            if checkpoint is not None and checkpoint.env == "AHEOMCross":
                segments = getattr(checkpoint, "corner_segments", 1)
            else:
                segments = self.params["corner_segments"]
        if segments not in (1, 8):
            raise ValueError("AHEOMCross expects 1 or 8 segments per corner")
        self.params["corner_segments"] = segments
        return segments

    def _build_preview_reset(self, scene):
        graph, tracking = super()._build_preview_reset(scene)
        state = graph.env_states
        cache = jnp.zeros((state.n_agent, state.obstacle.shape[0], 3), state.agent.dtype)
        return graph._replace(env_states=CrossState(*state, cache)), tracking

    def corner_vertices(self):
        """Horizontal to vertical curb, reflected into SW, SE, NE, NW."""
        cfg = self.params
        main, aux = cfg["main_road_half_width"], cfg["auxiliary_road_half_width"]
        radius = cfg["intersection_radius"]
        count = cfg["corner_segments"]
        if count == 1:
            return intersection_corner_extreme_points(main, aux, radius)
        angle = np.linspace(0, np.pi/2, count + 1)
        arc = radius - np.stack(((radius-aux)*np.sin(angle), (radius-main)*np.cos(angle)), -1)
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return jnp.asarray(signs[:, None, :] * arc, dtype=jnp.float32)

    def _intersection_alpha(self, state):
        if self.params["corner_segments"] == 1:
            return super()._intersection_alpha(state)
        # Each forbidden polygon has two unbounded straight edges as well
        # as the chords. Orient all normals towards the intersection.
        vertices = self.corner_vertices()
        edges = jnp.diff(vertices, axis=1)
        normals = -jnp.sign(vertices[:, :1]) * jnp.abs(edges[..., ::-1])
        axes = -jnp.sign(vertices[:, :1]) * jnp.eye(2)
        A = jnp.concatenate((normals, axes), axis=1)
        points = jnp.concatenate((vertices[:, :-1], vertices[:, [-1, 0]]), axis=1)
        b = jnp.sum(A * points, axis=-1)
        scales = jax.vmap(_parameterized_corner_alpha_without_gate,
                          (None, 0, 0, 0, None, None))(
            state, A, b, vertices, self.params["ego_bb_size"], self.params["ego_lr"])
        return jnp.min(scales)

    def render_video(self, rollout, video_path, Ta_is_unsafe=None, n_goals=None, **kwargs):
        from defmarl.aheom.render import render_video
        render_video(self, rollout, video_path, dpi=kwargs.get("dpi", 100),
                     reference=kwargs.get("reference"))

    @property
    def aheom_shape(self):
        """Shared by solver and renderer. Road and physical costs keep the original boxes."""
        cfg = self.params
        return Shape(*(BOX_TO_AXIS*cfg["ego_bb_size"]), *(BOX_TO_AXIS*cfg["obst_bb_size"]),
                     cfg["aheom_k"], cfg["aheom_reg"], cfg["aheom_floor"])

    def _solve_pairs(self, state, pair, active):
        cache = state.contact_cache if self.params["aheom_warm"] else None
        return solve(pair, cache, active, self.aheom_shape)

    def lateral_extension(self, state):
        return None

    def _obstacles(self, state, action):
        cfg = self.params
        ego, obs = state.agent[:, None, :], state.obstacle[None, :, :]
        steering = self._filter_delta(state.agent[:, 5], action[:, 1])
        pair = local_pair(ego, obs, cfg["ego_lr"], cfg["obst_lr"], cfg["aheom_horizon"])
        radius = cfg["aheom_distance"] + cfg["aheom_time"] * jnp.abs(obs[..., 4])
        lateral = self.lateral_extension(state)
        if lateral is not None:
            extension = jnp.broadcast_to(lateral, pair.shape[:-1])
            pair = jnp.concatenate((pair, extension[..., None]), axis=-1)
            radius = radius + jnp.abs(extension)
        active = (jnp.sum(pair[..., :2]**2, axis=-1) <= radius**2
                  if cfg["aheom_gate"] else True)
        result = self._solve_pairs(state, pair, active)

        # Convert centre sensitivities to the rear-axle bicycle model.
        gx, gy, gt = jnp.moveaxis(result.gradient, -1, 0)
        c, s = pair[..., 2], pair[..., 3]
        rho1 = gx*c + gy*s
        yaw_grad = gt + cfg["ego_lr"] * (-gx*s + gy*c)
        rho2 = yaw_grad / cfg["ego_L"]
        chi = (-obs[..., 4]*gx if lateral is None else
               obstacle_motion(pair, result.gradient, obs[..., 4], obs[..., 5]))
        h_dot = chi + ego[..., 4] * (rho1 + rho2*jnp.tan(steering[:, None]))
        norm_sq = rho1**2 + rho2**2
        raw = (cfg["aheom_beta"] - result.alpha
               + (cfg["aheom_epsilon"]*norm_sq - h_dot) / cfg["aheom_lambda"])
        # Fail closed for the training signal only. Never corrupt physical labels.
        raw = jnp.where(result.failed | ~jnp.isfinite(raw), 3., raw)
        return jnp.where(result.active, raw, -3.), result, steering, h_dot, norm_sq, yaw_grad

    def _physical_alpha(self, state):
        cfg = self.params

        def physical(ego, obs):
            return scaling_calc_parameterized(
                ego, obs, cfg["ego_bb_size"], cfg["ego_lr"], cfg["obst_bb_size"], cfg["obst_lr"]
            )

        scales = jax.vmap(jax.vmap(physical, (None, 0)), (0, None))(state.agent, state.obstacle)
        return jnp.min(scales, axis=1)

    def _scaling_cost_intersection(self, graph):
        """Physical footprints and road polygons, shared with inherited unsafe_mask."""
        state, cfg = graph.env_states, self.params
        road = jax.vmap(self._intersection_alpha)(state.agent)
        alpha = jnp.stack((self._physical_alpha(state), road), axis=1)
        sentinel = jnp.full_like(alpha[:, :1], -3.)
        return (jnp.concatenate((sentinel, cfg["alpha_thresh"] - alpha), axis=1),
                jnp.concatenate((sentinel, 1. - alpha), axis=1))

    def _evaluate(self, graph, action):
        pair_cost, result, *_ = self._obstacles(graph.env_states, action)
        margins, real = self._scaling_cost_intersection(graph)
        cost = margins.at[:, 1].set(jnp.max(pair_cost, axis=1))
        cost = jnp.where(cost > 0., cost + 1., cost)
        return jnp.clip(cost, -3., 3.), real, result

    def get_cost(self, graph, action):
        """Like WestPreview, this expects already transformed physical actions."""
        return self._evaluate(graph, action)[:2]

    def step(self, graph, action, get_eval_info=False):
        state = graph.env_states
        action = self.transform_action(action)
        cost, real, result = self._evaluate(graph, action)
        agents = self.agent_step_euler(state.agent, action)
        obstacles = self.obst_step_euler(
            state.obstacle, state.dynamic_obstacle_accel, state.dynamic_obstacle_target_speed
        )
        goals, derivatives = self.goal_dsYddt_step(agents)
        next_state = state._replace(
            agent=agents, obstacle=obstacles, goal=goals, contact_cache=result.cache
        )
        info = {"aheom": result} if get_eval_info else {}
        return (self.get_graph(next_state), derivatives, self.get_reward(graph, action),
                cost, real, jnp.array(False), info)

    def get_safety_diagnostics(self, graph, transformed_action):
        """Legacy CSV layout. g_dot reports ||Lg h||, road is geometry only."""
        state = graph.env_states
        _, result, steering, h_dot, norm_sq, yaw_grad = self._obstacles(state, transformed_action)
        ego, obs = state.agent[:, None, :], state.obstacle[None, :, :]
        gx, gy = result.gradient[..., 0], result.gradient[..., 1]
        u = obs[..., 2:4] / jnp.maximum(jnp.linalg.norm(obs[..., 2:4], axis=-1, keepdims=True), 1e-8)
        yaw_grad = yaw_grad / jnp.maximum(jnp.sum(ego[..., 2:4]**2, axis=-1), 1e-8)
        grad = jnp.stack((gx*u[..., 0]-gy*u[..., 1], gx*u[..., 1]+gy*u[..., 0],
                          -ego[..., 3]*yaw_grad, ego[..., 2]*yaw_grad), axis=-1)
        road = jax.vmap(self._intersection_alpha)(state.agent)
        zeros = jnp.zeros_like(road)
        return IntersectionSafetyDiagnostics(
            steering, result.alpha, grad, h_dot, jnp.sqrt(norm_sq),
            road, jnp.zeros_like(state.agent[:, :4]), zeros, zeros
        )
