"""Feasible contact guesses and a separate 1-D boundary search."""
import jax.numpy as jnp
from jax import lax

from .geometry import axis, pair_boundary, gauge, multiplier, objective


def _fourth_root(x):
    return jnp.sqrt(jnp.sqrt(jnp.maximum(x, 0.)))


def _invert(u, ext, shape, base=None):
    # Invert x = u*a(x). Start at the long end or at zero on the short
    # side, where the sigmoid changes most rapidly.
    base = shape.length if base is None else base
    x = jnp.where(u * ext >= 0, u * (base + jnp.abs(ext)), 0.)
    # Unroll these scalar updates. Otherwise the fallback bisection runs a
    # nested device loop on every angular subdivision.
    for _ in range(7):
        t = jnp.tanh(shape.k*x)
        a = base + 0.5*(jnp.abs(ext) + ext*t)
        da = 0.5 * ext * shape.k * (1 - t*t)
        x = x - (x - u*a) / (1 - u*da)
    return x


def initial(pair, cache, shape):
    X, Y, _, _, ext = jnp.moveaxis(pair[..., :5], -1, 0)
    lateral_ext = pair[..., 5] if pair.shape[-1] == 6 else None

    def ray(t):
        return pair_boundary(pair, t*X, t*Y, shape)[0]

    def bisect(_, interval):
        lo, hi = interval
        mid = (lo + hi)/2
        inside = ray(mid) < 0
        return jnp.where(inside, mid, lo), jnp.where(inside, hi, mid)

    lo, hi = lax.fori_loop(0, 14, bisect, (jnp.zeros_like(X), jnp.ones_like(X)))
    t = lo - (hi-lo)*ray(lo)/jnp.maximum(ray(hi)-ray(lo), 1e-12)
    x, y = t*X, t*Y

    def side(x, sign):
        v = jnp.copysign(_fourth_root(1 - axis(x, ext, shape)[0]**4), sign)
        if lateral_ext is None:
            return shape.width*v
        return _invert(v, lateral_ext, shape, shape.width)

    def choose(x, y, x1, y1):
        take = objective(pair, x1, y1, shape) < objective(pair, x, y, shape)
        return jnp.where(take, x1, x), jnp.where(take, y1, y)

    sign = jnp.copysign(1., X)
    end = _invert(sign, ext, shape)
    xp = jnp.where(jnp.abs(axis(X, ext, shape)[0]) < 1, X, end)
    x, y = choose(x, y, xp, side(X, Y))

    # Support point of a locally frozen q=4 ellipse, projected back to F=0.
    _, gx, gy, *_ = gauge(pair, x, y, shape)
    front = shape.length + jnp.maximum(ext, 0.)
    back = shape.length + jnp.maximum(-ext, 0.)
    ax = jnp.where(gx > 0, -back, front)
    width = shape.width
    if lateral_ext is not None:
        width += jnp.maximum(jnp.where(gy > 0, -lateral_ext, lateral_ext), 0.)
    wx, wy = jnp.cbrt(jnp.abs(gx*ax)), jnp.cbrt(-gy * width)
    xp = ax * wx / jnp.maximum(_fourth_root(wx**4 + wy**4), 1e-8)
    xp = jnp.where(jnp.abs(axis(xp, ext, shape)[0]) > 1, end, xp)
    x, y = choose(x, y, xp, side(xp, wy))

    for fraction in (0.4, 0.65, 0.85):
        xp = fraction * jnp.where(ext >= 0, front, -back)
        yp = side(xp, 1.)
        x, y = choose(x, y, xp, yp)
        x, y = choose(x, y, xp, -yp if lateral_ext is None else side(xp, -1.))

    # On a flat end face, a zero lateral seed can have nearly zero tangent
    # curvature. Solve a local cubic stationarity model before Newton.
    m = multiplier(pair, x, y, shape)
    _, _, gy, _, _, hyy = gauge(pair, x, 0., shape)
    b0 = shape.width if lateral_ext is None else shape.width + .5*jnp.abs(lateral_ext)
    a = jnp.maximum(4*m/b0**4, 1e-8)
    b, c = hyy + 2*shape.reg, gy - shape.reg*Y
    lateral = jnp.cbrt(-c/a)
    for _ in range(3):
        lateral = (2*a*lateral**3 - c)/(3*a*lateral**2 + b)
    y = jnp.where((jnp.abs(y) < .04) & (jnp.abs(lateral) < .05), lateral, y)

    # Turning pairs store both normalized coordinates for remapping after
    # a change of speed or yaw rate. Legacy pairs store physical y.
    u, yw, valid = jnp.moveaxis(lax.stop_gradient(cache), -1, 0)
    xw = _invert(u, ext, shape)
    if lateral_ext is not None:
        yw = _invert(yw, lateral_ext, shape, shape.width)
    usable = (valid > 0) & (jnp.abs(pair_boundary(pair, xw, yw, shape)[0]) < 1e-5)
    warm = usable & (objective(pair, xw, yw, shape) < objective(pair, x, y, shape))
    return (jnp.where(warm, xw, x), jnp.where(warm, yw, y),
            jnp.where(warm, multiplier(pair, xw, yw, shape), m)), warm


def bracket_contact(pair, shape):
    """Restart independently from a coarse boundary minimum.

    Bisect the sign of the tangential objective derivative, avoiding the
    subtraction of nearly identical objective values on flat faces. The
    final KKT and curvature checks still apply to this candidate.
    """
    def point(angle, params):
        u, v = jnp.cos(angle), jnp.sin(angle)
        scale = _fourth_root(u**4 + v**4)
        y = (_invert(v/scale, params[..., 5], shape, shape.width)
             if params.shape[-1] == 6 else shape.width*v/scale)
        return _invert(u/scale, params[..., 4], shape), y

    spacing = 2*jnp.pi/32
    grid = jnp.arange(32, dtype=pair.dtype) * spacing
    x, y = point(grid, pair[..., None, :])
    scores = objective(pair[..., None, :], x, y, shape)
    center = jnp.argmin(scores, axis=-1).astype(pair.dtype) * spacing

    def bisect(_, limits):
        lo, hi = limits
        mid = (lo + hi)/2
        x, y = point(mid, pair)
        _, gx, gy, *_ = gauge(pair, x, y, shape)
        _, nx, ny, *_ = pair_boundary(pair, x, y, shape)
        gx += shape.reg * (2*x - pair[..., 0])
        gy += shape.reg * (2*y - pair[..., 1])
        left = nx*gy - ny*gx >= 0
        return jnp.where(left, lo, mid), jnp.where(left, mid, hi)

    lo, hi = lax.fori_loop(0, 22, bisect, (center-spacing, center+spacing))
    x, y = point((lo+hi)/2, pair)
    return x, y, multiplier(pair, x, y, shape)
