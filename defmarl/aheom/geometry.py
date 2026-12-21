"""Fourth-order AHEOM in the obstacle frame.

Coordinates are geometric centres, in metres. The last axis of a pair is
[X, Y, cos(relative yaw), sin(relative yaw), Tp * obstacle speed].
An optional sixth entry is Tp * L_omega * yaw_rate, positive to the left.
Five-entry pairs retain the fixed-heading implementation.
"""
from typing import NamedTuple

import jax.numpy as jnp


# At each physical corner (±L/2, ±W/2), both fourth powers must equal 1/2.
# Convert full box dimensions to nominal semi-axes before adding motion.
BOX_TO_AXIS = 0.5 * 2**0.25


class Shape(NamedTuple):
    """Semi-axes in metres. Defaults circumscribe the AHEOMCross rectangles."""
    a: float = 2.625 * BOX_TO_AXIS
    b: float = 1.647 * BOX_TO_AXIS
    length: float = 4.0 * BOX_TO_AXIS
    width: float = 2.0 * BOX_TO_AXIS
    k: float = 2.0
    reg: float = 1e-6
    floor: float = 1e-3


def local_pair(ego, obstacle, ego_lr, obst_lr, horizon):
    """Convert rear-axle states to centre coordinates exactly once."""
    def heading(state):
        h = state[..., 2:4]
        return h / jnp.maximum(jnp.linalg.norm(h, axis=-1, keepdims=True), 1e-8)

    he, ho = heading(ego), heading(obstacle)
    delta = ego[..., :2] - obstacle[..., :2] + ego_lr * he - obst_lr * ho
    lateral = jnp.stack((-ho[..., 1], ho[..., 0]), axis=-1)
    return jnp.stack((
        (delta * ho).sum(-1), (delta * lateral).sum(-1),
        (he * ho).sum(-1), (he * lateral).sum(-1),
        jnp.broadcast_to(horizon * obstacle[..., 4], delta.shape[:-1]),
    ), axis=-1)


def axis(x, extension, shape, base=None):
    """Normalized coordinate and two derivatives, Eqs. (13)-(17) on either axis."""
    t = jnp.tanh(shape.k * x)
    a = (shape.length if base is None else base) + 0.5 * (jnp.abs(extension) + extension * t)
    da = 0.5 * extension * shape.k * (1 - t*t)
    u = x / a
    du = (1 - u * da) / a
    ddu = (2 * shape.k * t * da * u - 2 * du * da) / a
    return u, du, ddu


def boundary(x, y, extension, shape, lateral=None):
    """F=0 on the envelope, with its gradient and diagonal Hessian."""
    u, du, ddu = axis(x, extension, shape)
    if lateral is None:
        v, dv, ddv = y/shape.width, 1/shape.width, 0.
    else:
        v, dv, ddv = axis(y, lateral, shape, shape.width)
    return (u**4 + v**4 - 1, 4*u**3*du, 4*v**3*dv,
            12*(u*du)**2 + 4*u**3*ddu, 12*(v*dv)**2 + 4*v**3*ddv)


def pair_boundary(pair, x, y, shape):
    return boundary(x, y, pair[..., 4], shape, pair[..., 5] if pair.shape[-1] == 6 else None)


def obstacle_motion(pair, gradient, speed, yaw_rate):
    """Eq. (33) at fixed speed and yaw rate, relative to the moving obstacle frame."""
    gx, gy, gt = jnp.moveaxis(gradient, -1, 0)
    return -speed*gx + yaw_rate*(pair[..., 1]*gx - pair[..., 0]*gy - gt)


def gauge(pair, x, y, shape):
    """Unregularized ego scale r(p), gradient and rank-one Hessian."""
    X, Y, c, s = jnp.moveaxis(pair[..., :4], -1, 0)
    u = (c*(x-X) + s*(y-Y)) / shape.a
    v = (c*(y-Y) - s*(x-X)) / shape.b
    r = jnp.sqrt(jnp.sqrt(jnp.maximum(u**4 + v**4, 1e-24)))
    u, v = u/r, v/r
    gx, gy = c*u**3/shape.a - s*v**3/shape.b, s*u**3/shape.a + c*v**3/shape.b
    qx, qy = c*v/shape.a + s*u/shape.b, s*v/shape.a - c*u/shape.b
    h = 3 * (u*v)**2 / r
    return r, gx, gy, h*qx*qx, h*qx*qy, h*qy*qy


def objective(pair, x, y, shape):
    dx, dy = x - pair[..., 0]/2, y - pair[..., 1]/2
    return gauge(pair, x, y, shape)[0] + shape.reg * (dx*dx + dy*dy)


def multiplier(pair, x, y, shape):
    """Nonnegative least-squares multiplier for a given boundary point."""
    _, gx, gy, *_ = gauge(pair, x, y, shape)
    _, nx, ny, *_ = pair_boundary(pair, x, y, shape)
    gx += shape.reg * (2*x - pair[..., 0])
    gy += shape.reg * (2*y - pair[..., 1])
    return jnp.maximum(0., -(gx*nx + gy*ny) / jnp.maximum(nx*nx + ny*ny, 1e-15))
