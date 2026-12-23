"""West-entry, two-way single-lane approaches. Obstacle state uses centre xy and yaw rate."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr

from . import traffic_rules as rules
from .designed_scene_gen_intersection_split_dynamic import (
    MAIN_LANE_WIDTH, MANEUVER_LEFT, MANEUVER_RIGHT, MANEUVER_STRAIGHT,
    AUX_LANE_WIDTH, POINT_INTERVAL, ROAD_DIRS, ROAD_HALF, TURN_HALF, _generate_reference,
)

CAPACITY = 8
COMPACT, CAR, CYCLE, WALKER = range(4)
KINDS = ("Compact", "Car", "Cycle", "Walker")
NORMAL, CROSSING, MERGE, LEFT, PARKED = range(5)
SCENES = ("Cruise", "Crossing", "Cycle entry", "Unprotected left", "Parked car")
ROUTES = ("Left", "Right", "Straight")
LANE_Y = MAIN_LANE_WIDTH / 2
THROUGH_DISTANCE = 1e4  # metres, beyond any training episode
FLOWS = ("S left", "E left", "N left", "S straight", "E straight", "N straight")
ENTRY = len(FLOWS)
RADIUS = TURN_HALF + (MAIN_LANE_WIDTH + AUX_LANE_WIDTH)/4
ARC = jnp.pi*RADIUS/2
ENTRY_RUN = 12.


class TrafficState(NamedTuple):
    agent: jax.Array
    goal: jax.Array
    obstacle: jax.Array
    kind: jax.Array
    valid: jax.Array
    cruise: jax.Array
    delay: jax.Array
    remaining: jax.Array
    scene_id: jax.Array
    route: jax.Array
    flow: jax.Array
    progress: jax.Array
    bypass: jax.Array
    contact_cache: jax.Array

    @property
    def n_agent(self):
        return self.agent.shape[0]


def route_bank(points, wheelbase):
    """Right-hand traffic. West entrance uses the southern lane on every route."""
    def build(maneuver):
        goals, _, _ = _generate_reference(1, points, 3, maneuver, 1, 1., 0., wheelbase)
        return goals[0]
    return jax.vmap(build)(jnp.arange(3))


def _frame(flow):
    """Entrance tangent, left normal and start of an exact quarter turn."""
    road = flow % 3
    d = ROAD_DIRS[road]
    n = jnp.array([-d[1], d[0]])
    incoming = jnp.where(road == 1, LANE_Y, AUX_LANE_WIDTH/2)
    outgoing = jnp.where(road == 1, AUX_LANE_WIDTH/2, LANE_Y)
    return d, n, (outgoing-RADIUS)*d - incoming*n


def junction_pose(flow, s, speed):
    """Arc-length parametrization. On the curve omega = v/R, on each ray omega = 0."""
    d, n, origin = _frame(flow)
    arc = jnp.where(flow < 3, jnp.clip(s, 0., ARC), 0.)
    c, h = jnp.cos(arc/RADIUS), jnp.sin(arc/RADIUS)
    direction = c[:, None]*d + h[:, None]*n
    xy = (origin + RADIUS*(h[:, None]*d + (1.-c[:, None])*n)
          + (s-arc)[:, None]*direction)
    rate = jnp.where((flow < 3) & (s >= 0.) & (s < ARC), speed/RADIUS, 0.)
    return jnp.column_stack((xy, direction, speed, rate))


def _arrival(flow, path, x0, v0, ego_lr, offset, speed):
    """Align the first car at a crossing, merge, or closest pass of disjoint paths."""
    d, n, origin = _frame(flow)
    path = path[:int((ROAD_HALF+TURN_HALF)/POINT_INTERVAL)]
    xy = path[:, :2] + ego_lr*path[:, 2:4]
    along, left = (xy-origin) @ d, (xy-origin) @ n
    angle = jnp.clip(jnp.arctan2(along, RADIUS-left), 0., jnp.pi/2)
    station = jnp.where(flow < 3, RADIUS*angle, along)
    projected = junction_pose(flow, station, jnp.zeros_like(station))[:, :2]
    index = jnp.argmin(jnp.sum((xy-projected)**2, axis=1))
    t = (POINT_INTERVAL*index - (x0+ROAD_HALF))/v0
    return station[index] - speed*(t+offset)


def _entry(y0, x):
    """Quintic lateral offset with zero slope and curvature at both endpoints."""
    shift, d1, d2 = rules.shift(x/ENTRY_RUN)
    dy = -LANE_Y-y0
    y = y0 + dy*shift
    slope = dy*d1/ENTRY_RUN
    second = dy*d2/ENTRY_RUN**2
    cosine = jax.lax.rsqrt(1.+slope*slope)
    return y, cosine, slope*cosine, second*cosine**3


def _entry_y(kind):
    return jnp.where(kind == CYCLE, -3.1, -2.52)


def generate(key, routes, cap, ego_lr, scene_index=None, *, turn_crossings=False):
    """One primary encounter and one traffic stream. All shapes are static."""
    fixed = scene_index is not None
    keys = jr.split(key, 5)
    u = jr.uniform(keys[0], (9,))
    if fixed:
        scene = jnp.asarray(scene_index, jnp.int32)
        count = jnp.minimum(cap, jnp.array([0, 3, 2, 8, 4])[scene])
    else:
        scene = jr.randint(keys[1], (), 0, len(SCENES))
        minimum = jnp.where(scene == NORMAL, 0, jnp.where(scene == PARKED, 2, 1))
        count = jr.randint(keys[2], (), jnp.minimum(minimum, cap), cap+1)
    scene = jnp.where(count == 0, NORMAL, scene)
    route = jnp.where(scene == LEFT, MANEUVER_LEFT, MANEUVER_STRAIGHT)
    if not fixed:
        # A left turn with opposing traffic belongs to S4.
        ordinary = jr.randint(keys[3], (), jnp.where(count > 1, MANEUVER_RIGHT, MANEUVER_LEFT),
                              MANEUVER_STRAIGHT+1)
        route = jnp.where(scene == NORMAL, ordinary, route)

    # Five equally likely S2 encounters. Folded keys preserve all other
    # encounters and the original deterministic demos for a given seed.
    if turn_crossings and not fixed:
        variant = jr.randint(jr.fold_in(key, 79), (), 0, 5)
        turn = jnp.where(variant % 2 == 1, MANEUVER_LEFT, MANEUVER_RIGHT)
        route = jnp.where((scene == CROSSING) & (variant > 0), turn, route)
        after_turn = (scene == CROSSING) & (variant >= 3)

    # The reference starts at the west boundary. The ego state uses rear-axle xy.
    x0, v0 = -46. + 4*u[0], 4. + 2*u[1]
    bypass = jnp.int32(rules.NONE)
    if not fixed:
        # Leave a full braking interval before a possible wait at the curb.
        extra = jr.uniform(jr.fold_in(key, 78), (5,))
        passing = (scene == PARKED) & (count >= 2) & (extra[0] < .75)
        bypass = jnp.where(passing, rules.APPROACH, rules.NONE)
        count = jnp.where(passing, jnp.minimum(count, 5), count)
        x0 = jnp.where(passing, -49.+u[0], x0)
    ego = jnp.array([[x0, -LANE_Y, 1., 0., v0, 0.]])
    slot = jnp.arange(CAPACITY)
    valid = slot < count
    kind = jr.randint(keys[4], (CAPACITY,), COMPACT, CAR+1)
    crossing_kind = WALKER if fixed else jnp.where(u[2] < .6, WALKER, CYCLE)
    entering = CYCLE if fixed else jnp.where(u[2] < .5, CYCLE, kind[0])
    primary = jnp.where(scene == MERGE, entering,
                        jnp.where(scene == CROSSING, crossing_kind, kind[0]))
    kind = kind.at[0].set(primary)
    offset = 2*u[3] - 1.
    speed = 4. + 2*u[4]
    left_path = routes[MANEUVER_LEFT]

    # Start the vulnerable road user on the south verge. The opposing stream
    # reaches the crossing only after this actor has cleared both lanes.
    cross_x = -25. + 2*u[5]
    cross_v = jnp.where(primary == WALKER, 1.1 + .6*u[6], 2.8 + 1.2*u[6])
    start_y = -5.
    arrival = (cross_x-x0-ego_lr)/v0
    to_lane = -LANE_Y-start_y
    if turn_crossings and not fixed:
        # Cross from the ego's right verge to its left on the outgoing
        # north/south arm. Use the same reference stationing as the ego.
        sign = jnp.where(route == MANEUVER_LEFT, 1., -1.)
        station = jnp.argmin(jnp.abs(routes[route, :, 1] + sign*cross_x))
        exit_time = (POINT_INTERVAL*station - (x0+ROAD_HALF) - ego_lr) / v0
        arrival = jnp.where(after_turn, exit_time, arrival)
        to_lane = jnp.where(after_turn, 5. - AUX_LANE_WIDTH/2, to_lane)
    delay = jnp.maximum(0., arrival + offset - to_lane/cross_v)
    cleared = delay + 10./cross_v + 1.
    if not fixed:
        # A cyclist starting from rest spends up to another second accelerating.
        # Reserve both ramps plus vehicle nose clearance before opposing traffic.
        ramp_up = cross_v/(2*rules.ACCEL)
        delay = jnp.maximum(0., delay - ramp_up)
        cleared = delay + 10./cross_v + ramp_up + cross_v/(2*rules.BRAKE) + 1.
    first_x = -7. + 16*u[7]
    if fixed:
        cross_idx = jnp.argmin(jnp.abs(left_path[:, 1] - LANE_Y))
        arrival = (POINT_INTERVAL*cross_idx - (x0 + ROAD_HALF) - ego_lr)/v0
        left_x = left_path[cross_idx, 0] + speed*(arrival + offset)
        first_x = jnp.where(scene == LEFT, left_x, first_x)
    first_x = jnp.where(scene == CROSSING, cross_x + cleared*speed, first_x)
    first_x = jnp.where(scene == PARKED, -28. + speed*((-28.-x0)/v0 + offset), first_x)
    has_primary = (scene != LEFT) & (scene != NORMAL)
    x = first_x + (slot-has_primary.astype(jnp.int32))*(10. + 5*u[8])
    ones, zeros = jnp.ones_like(x), jnp.zeros_like(x)
    obs = jnp.stack([x, LANE_Y*ones, -ones, zeros, speed*ones, zeros], axis=1)

    lead = jnp.array([x0+15., -LANE_Y, 1., 0., .85*v0, 0.])
    cross = jnp.array([cross_x, start_y, 0., 1., jnp.where(delay > 0., 0., cross_v), 0.])
    if turn_crossings and not fixed:
        exit_pose = jnp.array([5.*sign, -sign*cross_x, -sign, 0.])
        cross = cross.at[:4].set(jnp.where(after_turn, exit_pose, cross[:4]))
    flow, progress = jnp.int32(-1), zeros
    if fixed:
        entry = jnp.array([x0+9., -3.1, jnp.cos(.10), jnp.sin(.10), 2.+u[6], 0.])
    else:
        entry = jnp.array([x0+12., _entry_y(primary), 1., 0.,
                           jnp.where(primary == CYCLE, 2.+u[6], .5), 0.])
        selected = jr.randint(jr.fold_in(key, 77), (), 0, len(FLOWS))
        flow = jnp.where(scene == LEFT, selected, jnp.where(scene == MERGE, ENTRY, -1))
        first = _arrival(selected, left_path, x0, v0, ego_lr, offset, speed)
        station = first - slot*(10.+5*u[8])
        progress = jnp.where(scene == LEFT, station, zeros)
        obs = jnp.where(scene == LEFT, junction_pose(selected, station, speed*ones), obs)
    parked = jnp.array([-28., -2.6, 1., 0., 0., 0.])
    obs = obs.at[0].set(jnp.stack([lead, cross, entry, obs[0], parked])[scene])
    cruise = obs[:, 4].at[0].set(jnp.where(scene == CROSSING, cross_v, obs[0, 4]))
    cruise = cruise.at[0].set(jnp.where((flow == ENTRY) & (primary <= CAR), .8*v0, cruise[0]))
    if not fixed:
        # In some normal scenes a rear car follows the ego. Its initial
        # distance permits braking even if the ego immediately stops.
        following = (scene == NORMAL) & (count >= 2) & (extra[0] < .5)
        rear = jnp.array([x0-13., -LANE_Y, 1., 0., v0, 0.])
        obs = obs.at[1].set(jnp.where(following, rear, obs[1]))
        cruise = cruise.at[1].set(jnp.where(following, v0+1., cruise[1]))

        # S5 retains parked-only cases. Otherwise use one active passer
        # plus zero to three cars approaching in the opposing lane.
        px = -17.+extra[1]
        bike = extra[2] < .45
        kind = kind.at[1].set(jnp.where(passing & bike, CYCLE, kind[1]))
        pv = jnp.where(bike, 2.2, 3.) + .6*extra[3]
        pass_x = x0+12.
        delay_stream = jnp.where(extra[4] < .75, 4.+2.*u[7], 22.+u[7])
        stream_x = jnp.maximum(px+4., pass_x + speed*delay_stream) + (slot-2)*(10.+5*u[8])
        traffic = obs.at[:, 0].set(stream_x).at[0, 0].set(px)
        traffic = traffic.at[1].set(jnp.array([pass_x, -LANE_Y, 1., 0., pv, 0.]))
        obs = jnp.where(passing, traffic, obs)
        cruise = jnp.where(passing, traffic[:, 4], cruise)
    delays = zeros.at[0].set(jnp.where(scene == CROSSING, delay, 0.))
    distance = jnp.where(scene == CROSSING, 10., jnp.where((scene == MERGE) & fixed,
                         (3.1-LANE_Y)/jnp.sin(.10), THROUGH_DISTANCE))
    remaining = jnp.full_like(x, THROUGH_DISTANCE).at[0].set(distance)
    # Empty slots never participate in perception, traffic or scoring.
    return TrafficState(ego, jnp.zeros((2, 6)), jnp.where(valid[:, None], obs, 0.),
                        jnp.where(valid, kind, 0), valid, jnp.where(valid, cruise, 0.),
                        jnp.where(valid, delays, 0.), jnp.where(valid, remaining, 0.),
                        scene, route, flow, jnp.where(valid, progress, 0.), bypass,
                        jnp.zeros((1, CAPACITY, 3)))


def advance(state, dt, sizes, ego_size, ego_lr):
    """Integrate speed and advance each centre on its path."""
    obs = state.obstacle
    heading = obs[:, 2:4]
    limit = rules.follow(state, sizes, ego_size, ego_lr)
    target = jnp.where(state.kind <= CAR, jnp.minimum(state.cruise, limit), state.cruise)
    phase, target, height = rules.bypass_decision(state, sizes, target, LANE_Y)
    target = jnp.minimum(target, rules.stopping_speed(state.remaining, obs[:, 4], dt))
    moving = state.valid & (state.delay <= 0.) & (state.remaining > 0.)
    speed = jnp.where(moving, obs[:, 4]+jnp.clip(target-obs[:, 4], -rules.BRAKE*dt, rules.ACCEL*dt), 0.)
    ds = jnp.minimum(.5*(obs[:, 4]+speed)*dt, state.remaining)
    remaining = jnp.maximum(0., state.remaining-ds)
    xy = obs[:, :2]+ds[:, None]*heading
    # Rounding at the crossing endpoint can make snapping to zero exceed
    # the brake limit. Only carry the residual required by that limit.
    reported = jnp.where(remaining > 0., speed, jnp.maximum(obs[:, 4]-rules.BRAKE*dt, 0.))
    updated = obs.at[:, :2].set(xy).at[:, 4].set(reported)
    turning = (state.flow >= 0) & (state.flow < 3)
    progress = state.progress + ds
    updated = jnp.where(turning, junction_pose(state.flow, progress, speed), updated)

    # For the S3 quintic, progress is horizontal displacement. Integrate dx/ds
    # at the midpoint, then evaluate the heading and signed yaw rate at the endpoint.
    y0 = _entry_y(state.kind[0])
    mid = state.progress[0] + .5*ds[0]*heading[0, 0]
    dx = ds[0]*_entry(y0, mid)[1]
    run = state.progress[0]+dx
    y, c, h, k = _entry(y0, run)
    entry = jnp.array([obs[0, 0]+dx, y, c, h, speed[0], speed[0]*k])
    updated = updated.at[0].set(jnp.where(state.flow == ENTRY, entry, updated[0]))
    progress = progress.at[0].set(jnp.where(state.flow == ENTRY, run, progress[0]))
    passer = rules.bypass_pose(obs, ds[1], speed[1], height, LANE_Y)
    updated = updated.at[1].set(jnp.where(phase == rules.PASS, passer, updated[1]))
    return state._replace(bypass=phase, obstacle=jnp.where(state.valid[:, None], updated, 0.),
                          progress=progress, delay=jnp.maximum(0., state.delay-dt), remaining=remaining)
