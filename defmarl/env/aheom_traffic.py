"""A single real-size ego interacting with a masked population at a two-way junction."""
import math

import jax
import jax.numpy as jnp

from . import traffic_scenes as scenes
from defmarl.aheom.geometry import BOX_TO_AXIS
from defmarl.aheom.solver import solve
from defmarl.utils.graph import EdgeBlock, GetGraph
from defmarl.utils.scaling_lowspeed import scaling_calc_parameterized
from .aheom_cross import AHEOMCross
from .mve import MVE


class AHEOMTraffic(AHEOMCross):
    """One west-entry ego. Other participants are observed at geometric centres."""

    PARAMS = dict(AHEOMCross.PARAMS, v_min=0., obst_lr=0., n_obsts=scenes.CAPACITY,
                  aheom_yaw_length_ratio=.5, traffic_reward="original", overlap_guard=False)
    demo_count = len(scenes.SCENES)
    kind_labels = scenes.KINDS
    walker_kind = scenes.WALKER
    num_obsts = scenes.CAPACITY

    def __init__(self, num_agents, *args, **kwargs):
        if num_agents != 1:
            raise ValueError("AHEOMTraffic uses one ego per environment. Set --num-agents 1.")
        super().__init__(num_agents, *args, **kwargs)
        if not 0 <= self.params["n_obsts"] <= scenes.CAPACITY:
            raise ValueError("AHEOMTraffic --obs must be between 0 and 8.")
        self.sizes = jnp.stack((self.params["ego_bb_size"], self.params["obst_bb_size"],
                                jnp.array([1.8, .7]), jnp.array([.6, .6])))
        self.routes = scenes.route_bank(self.num_goals, self.params["ego_L"])

    def configure_corners(self, segments=None, checkpoint=None):
        if segments is None and checkpoint is not None and checkpoint.env == type(self).__name__:
            segments = getattr(checkpoint, "corner_segments", 8)
        return super().configure_corners(segments)

    def configure_traffic(self, reward=None, guard=None, checkpoint=None, *, horizon=None,
                          steer_limit_deg=None, steer_step_deg=None):
        """Resolve traffic options before JIT, including legacy GPU1 runs."""
        if checkpoint is not None and checkpoint.env == type(self).__name__:
            if steer_limit_deg is None:
                steer_limit_deg = getattr(checkpoint, "steer_limit_deg", None)
            if steer_step_deg is None:
                steer_step_deg = getattr(checkpoint, "steer_step_deg", None)
            if horizon is None:
                horizon = getattr(checkpoint, "aheom_horizon", None)
            if reward is None:
                reward = getattr(checkpoint, "traffic_reward", None)
                if reward is None and getattr(checkpoint, "name", None) == "reward_v1":
                    reward = "reward_v1"
            if guard is None:
                guard = getattr(checkpoint, "overlap_guard", None)
        if steer_step_deg is not None:
            if not math.isfinite(steer_step_deg) or steer_step_deg <= 0:
                raise ValueError("--steer-step-deg must be finite and positive (degrees per step)")
            # _filter_delta is shared by the vehicle state update and the CBF.
            self.params["max_delta"] = math.radians(steer_step_deg)
        if steer_limit_deg is not None:
            if not math.isfinite(steer_limit_deg) or not 0 < steer_limit_deg < 90:
                raise ValueError("--steer-limit-deg must be between 0 and 90 degrees (exclusive)")
            # Both action_lim and clip_internal_state read this instance parameter.
            self.params["delta_abs_max"] = math.radians(steer_limit_deg)
        if horizon is not None:
            if not math.isfinite(horizon) or horizon <= 0:
                raise ValueError("--aheom-horizon must be finite and positive (seconds)")
            self.params["aheom_horizon"] = float(horizon)
        if reward is not None:
            if reward not in ("original", "reward_v1"):
                raise ValueError("Unknown traffic reward")
            self.params["traffic_reward"] = reward
        if guard is not None:
            self.params["overlap_guard"] = guard
        return self.params["traffic_reward"], self.params["overlap_guard"]

    @property
    def node_dim(self):
        return super().node_dim + len(scenes.KINDS)

    def lateral_extension(self, state):
        # Eq. (13). Use centre-to-front distance as the characteristic length.
        length = self.sizes[state.kind, 0] * self.params["aheom_yaw_length_ratio"]
        return self.params["aheom_horizon"] * length * state.obstacle[..., 5]

    def _targets(self, state):
        # Keep reference lookup independent of the last environment reset.
        route = self.routes[state.route]
        idx = jnp.argmin(jnp.sum((route[:, :2] - state.agent[0, :2])**2, axis=1))
        speed = state.agent[0, 4]
        cfg = self.params
        lookahead = jnp.minimum(cfg["preview_base_distance"] + cfg["preview_time"]*speed,
                                cfg["preview_max_distance"])
        steps = jnp.rint(lookahead/cfg["preview_reference_point_interval"]).astype(jnp.int32)
        goals = route[jnp.array([idx, jnp.minimum(idx+steps, self.num_goals-1)])]
        goals = goals.at[:, 4].set(state.goal[0, 4])
        goal = goals[0]
        curvature = jnp.tan(goal[5])/cfg["ego_L"]
        derivatives = jnp.array([[goal[1], goal[4]*goal[3], goal[4]**2*curvature*goal[2], 0.]])
        return state._replace(goal=goals), derivatives

    def _reset(self, key, index=None):
        state = scenes.generate(key, self.routes, self.params["n_obsts"], self.params["ego_lr"], index,
                                turn_crossings=self.params.get("turn_crossings", False))
        state = state._replace(goal=state.goal.at[:, 4].set(state.agent[0, 4]))
        state, derivatives = self._targets(state)
        return self.get_graph(state), derivatives

    def reset(self, key):
        return self._reset(key)

    def reset_deterministic(self, scene_index):
        return self._reset(jax.random.fold_in(jax.random.PRNGKey(1701), scene_index), scene_index)

    def get_render_scene_label(self, graph):
        state = graph.env_states
        i = int(state.scene_id)
        flow = int(state.flow)
        name = scenes.SCENES[i]
        if i == scenes.CROSSING:
            location = "exit" if abs(float(state.obstacle[0, 1])) > scenes.TURN_HALF else "approach"
            name = f"{self.kind_labels[int(state.kind[0])]} crossing / {location}"
        if flow == scenes.ENTRY:
            name = f"{self.kind_labels[int(state.kind[0])]} entry"
        elif flow >= 0:
            name = f"{name} / {scenes.FLOWS[flow]}"
        return f"Scene: S{i+1} / {name} / {scenes.ROUTES[int(state.route)]}"

    def edge_blocks(self, state):
        relative = state.agent[0] - jnp.concatenate((state.goal, state.obstacle))
        # Obstacle channel 5 is yaw rate (rad/s), not the ego steering angle.
        relative = relative.at[2:, 5].set(-state.obstacle[:, 5])
        distances = jnp.linalg.norm(relative[2:, :2], axis=-1)
        visible = state.valid & (distances < self.params["comm_radius"])
        mask = jnp.concatenate((jnp.ones(2, dtype=bool), visible))
        return [EdgeBlock(jnp.where(mask[:, None], relative, 0.)[None], mask[None],
                          jnp.array([0]), jnp.arange(1, len(relative)+1))]

    def get_graph(self, env_state, obst_as_agent=False):
        st = env_state
        obs = jnp.where(st.valid[:, None], st.obstacle, 0.)
        states = jnp.concatenate((st.agent, st.goal, obs))
        types = jnp.concatenate((jnp.array([MVE.AGENT, MVE.GOAL, MVE.GOAL]),
                                 jnp.where(st.valid, MVE.OBST, -1)))
        features = jax.nn.one_hot(st.kind, len(scenes.KINDS))
        nodes = jnp.zeros((len(states), self.node_dim)).at[:, :6].set(states)
        nodes = nodes.at[0, -1].set(1.).at[1:3, -2].set(1.)
        nodes = nodes.at[3:, 6:-3].set(jnp.where(st.valid[:, None], features, 0.))
        nodes = nodes.at[3:, -3].set(st.valid.astype(nodes.dtype))
        return GetGraph(nodes, types, self.edge_blocks(st), st, states).to_padded()

    def _solve_pairs(self, state, pair, active):
        # Per-slot vmap also broadcasts dimensions correctly inside fallback's angular grid.
        base = self.aheom_shape
        def one(p, cache, enabled, size):
            shape = base._replace(length=size[0]*BOX_TO_AXIS, width=size[1]*BOX_TO_AXIS)
            return solve(p, cache if self.params["aheom_warm"] else None, enabled, shape)
        return jax.vmap(one, (1, 1, 1, 0), out_axes=1)(
            pair, state.contact_cache, active & state.valid[None], self.sizes[state.kind])

    def _physical_alpha(self, state):
        cfg = self.params
        ego = state.agent[0]
        half = cfg["ego_bb_size"]/2
        def physical(obs, size):
            return scaling_calc_parameterized(ego, obs, 2*half, cfg["ego_lr"], size, 0.)
        sizes = self.sizes[state.kind]
        rectangles = jax.vmap(physical)(state.obstacle, sizes)
        # Pedestrians are discs. Find first contact as the oriented ego box grows.
        h = ego[2:4] / jnp.maximum(jnp.linalg.norm(ego[2:4]), 1e-8)
        axes = jnp.stack([h, jnp.array([-h[1], h[0]])])
        delta = jnp.abs((state.obstacle[:, :2]-ego[:2]-cfg["ego_lr"]*h) @ axes.T)
        radius = sizes[:, 0]/2
        def bisect(_, bracket):
            lo, hi = bracket
            mid = (lo+hi)*.5
            d = jnp.maximum(0., delta-mid[:, None]*half)
            inside = jnp.sum(d*d, axis=1) <= radius**2
            return jnp.where(inside, lo, mid), jnp.where(inside, mid, hi)
        upper = jnp.max(delta/half, axis=1)
        lo, _ = jax.lax.fori_loop(0, 24, bisect, (jnp.zeros_like(upper), upper))
        scales = jnp.where(state.kind == scenes.WALKER, lo, rectangles)
        nearest = jnp.min(jnp.where(state.valid, scales, jnp.inf), keepdims=True)
        return jnp.where(jnp.any(state.valid), nearest, 4.)

    def get_reward(self, graph, action):
        # WestEnter tracking weights, independent of any particular obstacle slot.
        state = graph.env_states
        error = state.agent[0] - state.goal[0]
        if self.params["traffic_reward"] == "reward_v1":
            # Phase-one GPU1 reward (0592817).
            speed_error = jnp.abs(error[4])
            tracking = jnp.sqrt(2e-5 * jnp.sum(error[:2]**2) + 2.5e-5 * speed_error**2)
            excess = jnp.maximum(speed_error - 1., 0.)
            return -(tracking + 2.5e-3 * excess**2)
        return -jnp.sqrt(2e-5*jnp.sum(error[:2]**2) + 1e-4*error[4]**2)

    def _evaluate(self, graph, action):
        cost, real, result = super()._evaluate(graph, action)
        if self.params["overlap_guard"]:
            # The derivative condition may clear while the bodies still overlap.
            overlap = real[:, 1]
            obstacle = jnp.where(overlap > 0., jnp.maximum(cost[:, 1], 1. + overlap), cost[:, 1])
            cost = cost.at[:, 1].set(obstacle)
        return cost, real, result

    def steering_metrics(self, rollouts):
        """Scalar diagnostics for either sampled or deterministic actions."""
        q = rollouts.actions[..., 0, 1]
        command = q * self.params["delta_abs_max"]
        prev = rollouts.graph.env_states.agent[..., 0, 5]
        actual = rollouts.next_graph.env_states.agent[..., 0, 5]
        requested_change = (1. - self.params["delta_filter_alpha"]) * (command - prev)
        return {
            # Recover the pre-tanh magnitude approximately, bounding the inverse at saturation.
            "steer_pre_tanh_abs_est": jnp.arctanh(jnp.minimum(jnp.abs(q), 1. - 1e-6)).mean(),
            "steer_cmd_abs_deg": jnp.rad2deg(jnp.abs(command)).mean(),
            "steer_actual_abs_deg": jnp.rad2deg(jnp.abs(actual)).mean(),
            "steer_over_10_frac": (jnp.abs(actual) > math.radians(10.)).mean(),
            "steer_near_limit_frac": (jnp.abs(actual) >= .95 * self.params["delta_abs_max"]).mean(),
            "steer_rate_limited_frac": (jnp.abs(requested_change) > self.params["max_delta"]).mean(),
        }

    def eval_metrics(self, rollouts):
        """Reach +20 m east, +20 m north or -20 m south on the assigned route."""
        ego = rollouts.graph.env_states.agent[:, :, 0]
        nxt = rollouts.next_graph.env_states.agent[:, :, 0]
        distances = jnp.linalg.norm(nxt[..., :2] - ego[..., :2], axis=-1)
        route = rollouts.graph.env_states.route[:, 0, None]
        progress = jnp.where(route == scenes.MANEUVER_STRAIGHT, nxt[..., 0],
                             jnp.where(route == scenes.MANEUVER_LEFT, nxt[..., 1], -nxt[..., 1]))
        passed = (progress >= scenes.TURN_HALF).any(axis=1)
        violations = (rollouts.costs_real[:, :, 0] >= 1e-6).any(axis=1)
        return {
            **{"eval/" + k: v for k, v in self.steering_metrics(rollouts).items()},
            "eval/late_stall_frac": (~passed & (ego[:, -100:, 4] < .5).all(axis=1)).mean(),
            "eval/mean_speed": ego[..., 4].mean(),
            "eval/stop_frac": (ego[..., 4] < .05).mean(),
            "eval/travel_distance": distances.sum(axis=1).mean(),
            "eval/reach_x_minus10_frac": (nxt[..., 0] >= -10.).any(axis=1).mean(),
            "eval/accel_saturation": (jnp.abs(rollouts.actions[:, :, 0, 0]) >= .999).mean(),
            "eval/pass_frac": passed.mean(),
            "eval/pass_real_safe_frac": (passed & ~violations.any(axis=1)).mean(),
            "eval/obstacle_collision_frac": violations[:, 1].mean(),
            "eval/road_violation_frac": violations[:, 2].mean(),
        }

    def step(self, graph, action, get_eval_info=False):
        st = graph.env_states
        action = self.transform_action(action)
        cost, real, result = self._evaluate(graph, action)
        nxt = scenes.advance(st, self.dt, self.sizes[st.kind],
                             self.params["ego_bb_size"], self.params["ego_lr"])
        nxt = nxt._replace(agent=self.agent_step_euler(st.agent, action), contact_cache=result.cache)
        nxt, derivatives = self._targets(nxt)
        info = {"aheom": result} if get_eval_info else {}
        return (self.get_graph(nxt), derivatives, self.get_reward(graph, action),
                cost, real, jnp.array(False), info)


class AHEOMTrafficV2(AHEOMTraffic):
    """Phase-two experiment. Preserve AHEOMTraffic for baseline checkpoints."""

    PARAMS = dict(AHEOMTraffic.PARAMS, turn_crossings=True, traffic_reward="reward_v1", overlap_guard=True,
                  aheom_horizon=1., aheom_lambda=2., aheom_epsilon=.01)
