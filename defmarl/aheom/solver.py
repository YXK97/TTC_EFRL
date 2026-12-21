"""Batched, pose-differentiable AHEOM scaling for WestEnter (q=4).

On the contact branch eliminate alpha from (26). Solve stationarity of
J = r + reg * |p - ego_center/2|² and F(p) = 0 in obstacle coordinates.
The output is r, not J. Only pose sensitivities enter the nominal ISSf
model (speed and yaw rate are frozen during each differentiation).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .geometry import Shape, axis, pair_boundary, gauge
from .seeds import bracket_contact, initial


class Solution(NamedTuple):
    alpha: jax.Array
    gradient: jax.Array  # d alpha / d (X, Y, relative heading)
    cache: jax.Array
    active: jax.Array
    floor: jax.Array
    warm: jax.Array
    extra: jax.Array
    fallback: jax.Array
    failed: jax.Array
    residual: jax.Array
    tangent_step: jax.Array


def _system(pair, z, shape):
    x, y, mu = z
    _, gx, gy, xx, xy, yy = gauge(pair, x, y, shape)
    f, nx, ny, fx, fy = pair_boundary(pair, x, y, shape)
    a = gx + shape.reg*(2*x-pair[..., 0]) + mu*nx
    b = gy + shape.reg*(2*y-pair[..., 1]) + mu*ny
    return a, b, f, nx, ny, xx+2*shape.reg+mu*fx, xy, yy+2*shape.reg+mu*fy


def _check(pair, z, shape):
    a, b, f, nx, ny, xx, xy, yy = _system(pair, z, shape)
    curvature = xx*ny**2 - 2*xy*nx*ny + yy*nx**2
    residual = jnp.sqrt(a*a+b*b+f*f)
    tangent = jnp.abs(ny*a-nx*b)*jnp.sqrt(nx*nx+ny*ny)/jnp.maximum(curvature, 1e-15)
    valid = (residual <= 1e-5) & (curvature > 0) & (tangent <= 1e-4) & (z[2] >= 0)
    return valid, residual, tangent, curvature


def _step(pair, z, shape):
    # Solve the bordered 3x3 system in normal and tangent coordinates.
    x, y, mu = z
    a, b, f, nx, ny, xx, xy, yy = _system(pair, z, shape)
    nn = jnp.maximum(nx*nx + ny*ny, 1e-15)
    u, v = -f*nx/nn, -f*ny/nn
    curvature = xx*ny**2 - 2*xy*nx*ny + yy*nx**2
    tau = (ny*(a+xx*u+xy*v) - nx*(b+xy*u+yy*v))/jnp.maximum(curvature, 1e-12)
    dx, dy = u-tau*ny, v+tau*nx
    dm = -(nx*(a+xx*dx+xy*dy) + ny*(b+xy*dx+yy*dy))/nn

    # Bound the spatial correction near the floor and on flat end faces.
    radius = .55*jnp.maximum(gauge(pair, x, y, shape)[0], 1e-5)
    limit = jnp.maximum(jnp.abs(dx)/shape.length, jnp.abs(dy)/(.55*shape.width))
    limit = jnp.maximum(limit, jnp.maximum(jnp.abs(dx), jnp.abs(dy))/radius)
    scale = 1/jnp.maximum(1., limit)
    best, result = a*a+b*b+f*f, z
    for damping in (1., .25, .0625, .015625):
        t = scale * damping
        trial = x+t*dx, y+t*dy, jnp.maximum(mu+t*dm, 0.)
        ra, rb, rf = _system(pair, trial, shape)[:3]
        score = ra*ra+rb*rb+rf*rf
        take = score < best
        result = tuple(jnp.where(take, new, old) for new, old in zip(trial, result))
        best = jnp.where(take, score, best)
    return result


def _sensitivity(pair, z, shape):
    """Adjoint of the contact KKT system (30), including moving p_ref."""
    x, y, mu = z
    X, Y = pair[..., 0], pair[..., 1]
    r, gx, gy, hxx, hxy, hyy = gauge(pair, x, y, shape)
    _, nx, ny, fx, fy = pair_boundary(pair, x, y, shape)
    xx, yy = hxx+2*shape.reg+mu*fx, hyy+2*shape.reg+mu*fy
    curvature = xx*ny**2 - 2*hxy*nx*ny + yy*nx**2
    # The primal part w of K^T [w,eta] = [grad r,0] is tangent.
    # Use stationarity to avoid cancellation in T^T grad r.
    tau = shape.reg*(ny*(2*x-X) - nx*(2*y-Y))/jnp.maximum(curvature, 1e-15)
    wx, wy = -tau*ny, tau*nx
    ax = -gx + (hxx+shape.reg)*wx + hxy*wy
    ay = -gy + (hyy+shape.reg)*wy + hxy*wx
    angle = (gx*(y-Y) - gy*(x-X)
             - wx*(-gy + hxx*(y-Y) - hxy*(x-X))
             - wy*(gx + hxy*(y-Y) - hyy*(x-X)))
    return r, jnp.stack((ax, ay, angle), axis=-1)


def _when_any(mask, function, value):
    # Under rollout's outer vmap a batched lax.cond may evaluate both arms.
    # A bounded while loop instead stops when no environment needs work.
    def body(state):
        return jnp.array(False), function(state[1])
    return lax.while_loop(lambda state: state[0], body, (jnp.any(mask), value))[1]


def solve(pair, cache=None, active=True, shape=Shape(), stages=(6, 6)):
    """Solve one or many [...,5] straight or [...,6] turning pairs. Empty history is [...,3] zeros.

    Inactive pairs have zero diagnostic values. A failed contact must be
    penalized by the caller, never interpreted as a physical collision.
    """
    pair = jnp.asarray(pair)
    pair = lax.stop_gradient(pair.astype(jnp.result_type(pair, jnp.float32)))
    if pair.shape[-1] not in (5, 6):
        raise ValueError("AHEOM requires 5 or 6 pair coordinates")
    if cache is None:
        cache = jnp.zeros_like(pair[..., :3])
    active = jnp.broadcast_to(jnp.asarray(active, dtype=bool), pair.shape[:-1])
    inside = pair_boundary(pair, pair[..., 0], pair[..., 1], shape)[0] <= 0
    contact = active & ~inside
    # Keep both sides of masked vector operations numerically well-defined.
    dummy = jnp.array([4., 2., 1., 0., 0., 0.], pair.dtype)[:pair.shape[-1]]
    work = jnp.where(contact[..., None], pair, dummy)
    z, warm = initial(work, cache, shape)

    def run(z, count):
        return lax.fori_loop(0, count, lambda _, p: _step(work, p, shape), z)

    z = run(z, stages[0])
    extra = contact & ~_check(work, z, shape)[0]
    z = _when_any(extra, lambda p: run(p, stages[1]), z)
    fallback = contact & ~_check(work, z, shape)[0]

    def retry(old):
        fresh = run(bracket_contact(work, shape), 3)
        return tuple(jnp.where(fallback, y, x) for x, y in zip(old, fresh))

    z = _when_any(fallback, retry, z)
    good, residual, tangent, curvature = _check(work, z, shape)
    r, grad = _sensitivity(work, z, shape)
    # Near the centre, subtracting float32 positions loses relative precision
    # in grad r. Only after boundary search, require a tight feasibility and
    # positional test and allow small stationarity roundoff. At the floor a
    # feasible witness alone suffices to establish geometric overlap.
    feasible = jnp.abs(pair_boundary(work, z[0], z[1], shape)[0]) <= 1e-6
    near = (r < .1) & (residual <= 1e-4) & (tangent <= 1e-5) & (curvature > 0)
    good |= fallback & feasible & (near | (r <= shape.floor))
    good &= jnp.isfinite(r) & jnp.all(jnp.isfinite(grad), axis=-1)
    failed = contact & ~good
    floor = active & (inside | (good & (r <= shape.floor)))
    valid = contact & good & ~floor
    alpha = jnp.where(valid, r, jnp.where(floor, shape.floor, 0.))
    gradient = jnp.where(valid[..., None], grad, 0.)
    u = axis(z[0], work[..., 4], shape)[0]
    v = axis(z[1], work[..., 5], shape, shape.width)[0] if pair.shape[-1] == 6 else z[1]
    history = jnp.stack((u, v, jnp.ones_like(u)), axis=-1)
    return Solution(alpha, gradient, jnp.where(valid[..., None], history, 0.),
                    active, floor, warm & contact, extra, fallback, failed,
                    jnp.where(contact, residual, 0.), jnp.where(contact, tangent, 0.))


def pose_scale(pose, extension, shape=Shape(), lateral=None):
    """JAX differentiable scale for relative poses [...,3], fixed extension."""
    angle = pose[..., 2]
    pair = jnp.stack((pose[..., 0], pose[..., 1], jnp.cos(angle), jnp.sin(angle),
                      jnp.broadcast_to(extension, angle.shape)), axis=-1)
    if lateral is not None:
        pair = jnp.concatenate((pair, jnp.broadcast_to(lateral, angle.shape)[..., None]), -1)
    result = solve(pair, shape=shape)
    # Attach the implicit first derivative without differentiating iterations.
    delta = pose - lax.stop_gradient(pose)
    scale = result.alpha + jnp.sum(delta*result.gradient, axis=-1)
    return jnp.where(result.failed, jnp.nan, scale)
