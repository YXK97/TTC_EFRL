"""Local traffic speed and overtaking rules. All distances refer to box centres."""
import jax
import jax.numpy as jnp

NONE, APPROACH, WAIT, PASS, CLEAR = range(5)
PHASES = ("", "Approach", "Yield", "Pass", "Clear")
BRAKE = 3.0
ACCEL = 2.0
RUN = 10.0
PLATEAU = 4.5
EXTENT = RUN + PLATEAU


def stopping_speed(distance, speed, dt):
    """Largest next speed leaving a full braking distance after this step."""
    # .5*(v + v_next)*dt + v_next**2/(2*b) <= distance
    half = .5*BRAKE*dt
    return jnp.sqrt(half**2 + 2*BRAKE*jnp.maximum(distance-.5*speed*dt, 0.)) - half


def following_speed(gap, lead_speed):
    """One second headway and a braking-distance bound, in m and m/s."""
    room = jnp.maximum(0., gap-1.5)
    safe = jnp.sqrt(lead_speed**2 + 2*BRAKE*room)
    # Avoid creeping indefinitely towards a stopped leader.
    return jnp.where((lead_speed < .05) & (room < .2), 0., jnp.minimum(room, safe))


def follow(state, sizes, ego_size, ego_lr):
    """Compare all forward, same-direction footprints, including the moving ego."""
    obs, ego = state.obstacle, state.agent[0]
    centers = jnp.vstack((obs[:, :2], ego[:2]+ego_lr*ego[2:4]))
    half = .5*jnp.vstack((sizes, ego_size))
    heading = obs[:, 2:4]
    diff = centers[None] - obs[:, None, :2]
    ahead = jnp.sum(diff*heading[:, None], -1)
    lateral = jnp.abs(diff[..., 0]*heading[:, None, 1] - diff[..., 1]*heading[:, None, 0])
    directions = jnp.vstack((heading, ego[2:4]))
    c = heading @ directions.T
    s = jnp.abs(heading[:, :1]*directions[:, 1] - heading[:, 1:2]*directions[:, 0])
    overlap = lateral < half[:-1, 1:2] + c*half[:, 1] + s*half[:, 0] + .15
    leader = jnp.append(state.valid, True)[None] & (c > .8) & (ahead > 0.) & overlap
    gap = ahead - half[:-1, :1] - c*half[:, 0] - s*half[:, 1]
    # A turning platoon shares the same arc-length coordinate. Its next car
    # can be outside the tangent strip, especially at the turn entrance.
    turning = (state.flow >= 0) & (state.flow < 3)
    ds = state.progress[None, :] - state.progress[:, None]
    same_path = turning & state.valid[None] & (ds > 0.)
    leader = leader.at[:, :-1].set(jnp.where(turning, same_path, leader[:, :-1]))
    arc_gap = ds - .5*(sizes[:, None, 0]+sizes[None, :, 0]) - .25
    gap = gap.at[:, :-1].set(jnp.where(turning, arc_gap, gap[:, :-1]))
    # The bypass controller handles the parked car explicitly, even while
    # the passer is steering and temporarily sees it to its side.
    leader = leader.at[1, 0].set(leader[1, 0] & (state.bypass == NONE))
    speed = jnp.append(obs[:, 4], ego[4])
    projected = jnp.maximum(0., speed[None]*jnp.where(jnp.pad(same_path, ((0, 0), (0, 1))), 1., c))
    limits = following_speed(gap, projected)
    return jnp.min(jnp.where(leader, limits, jnp.inf), axis=1)


def shift(t):
    """Unit quintic shift with derivatives w.r.t. normalized distance."""
    t = jnp.clip(t, 0., 1.)
    return (t**3*(10.-15.*t+6.*t*t), 30.*t**2*(1.-t)**2, 60.*t*(1.-t)*(1.-2*t))


def bypass_decision(state, sizes, target, lane_y):
    """Slot 1 may go around slot 0 once a complete return is predicted clear."""
    obs = state.obstacle
    px, py = obs[0, :2]
    x = obs[1, 0]
    phase = state.bypass
    # Leave half a metre at the parked vehicle. Check lateral space against
    # actual oncoming widths before requiring a longitudinal traffic gap.
    side = py + .5*(sizes[0, 1]+sizes[1, 1]) + .55
    lateral = obs[:, 1]-side < .5*(sizes[1, 1]+sizes[:, 1])+.45
    approaching = state.valid & (obs[:, 2] < -.9) & lateral
    rear_clear = x - .5*sizes[1, 0] - 1.
    ahead = obs[:, 0]+.5*sizes[:, 0] > rear_clear
    speed = jnp.maximum(.1, state.cruise[1])
    # Conservatively include acceleration from rest and a one-second buffer.
    duration = (px+EXTENT-x)/speed + speed/(2*ACCEL) + 1.
    first = obs[:, 0] - .5*sizes[:, 0] - duration*state.cruise
    blocked = jnp.any(approaching & ahead & (first < px+EXTENT+.5*sizes[1, 0]))
    distance = px-EXTENT-x
    committed = (phase == PASS) | (phase == CLEAR)
    phase = jnp.where(committed, jnp.where(x >= px+EXTENT, CLEAR, PASS),
                      jnp.where(blocked, WAIT, PASS))
    phase = jnp.where(state.bypass == NONE, NONE, phase)
    # Brake before the start of the shift, retaining space to turn after a stop.
    stop = jnp.sqrt(2*BRAKE*jnp.maximum(0., distance-.25))
    target = target.at[1].set(jnp.where(phase == WAIT, jnp.minimum(target[1], stop), target[1]))
    return phase, target, side+lane_y


def bypass_pose(obs, ds, speed, height, lane_y):
    """Quintic shift, straight clearance interval and symmetric return."""
    def path(x):
        rel = x-obs[0, 0]
        u, du, ddu = shift((EXTENT-jnp.abs(rel))/RUN)
        slope = -jnp.sign(rel)*height*du/RUN
        c = jax.lax.rsqrt(1.+slope**2)
        return -lane_y+height*u, c, slope*c, height*ddu*c**3/RUN**2

    x = obs[1, 0]
    mid = x+.5*ds*obs[1, 2]
    new_x = x+ds*path(mid)[1]
    y, c, s, k = path(new_x)
    return jnp.array([new_x, y, c, s, speed, speed*k])
