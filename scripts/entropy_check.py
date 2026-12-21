"""Compare keyed Monte Carlo and Gauss-Hermite tanh-normal entropy and gradients.

Run with python -m scripts.entropy_check. Timings include backward, not compilation.
"""
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad_vec

from defmarl.algo.module.distribution import TanhTransformedDistribution, tfd


def reference(mu, sigma):
    """Float64 integration of entropy, dH/dmu and dH/dsigma."""
    def integrand(eps):
        x = mu + sigma * eps
        slope = -2 * np.tanh(x)
        correction = 2 * (np.log(2.) - np.logaddexp(x, -x))
        return np.stack([correction, slope, slope * eps]) * np.exp(-eps**2 / 2) / np.sqrt(2*np.pi)

    values, _ = quad_vec(integrand, -12., 12., epsabs=1e-11, epsrel=1e-11)
    values[0] += np.log(sigma) + .5 * np.log(2*np.pi*np.e)
    values[2] += 1 / sigma
    return values


def estimator(method):
    if method.startswith('GH'):
        nodes, weights = np.polynomial.hermite.hermgauss(int(method[2:]))
        nodes, weights = np.sqrt(2.) * nodes, weights / np.sqrt(np.pi)

    def entropy(mu, sigma, key):
        d = TanhTransformedDistribution(tfd.Normal(mu, sigma))
        if method == 'policy':
            return d.entropy(seed=key)
        if method.startswith('MC'):
            samples = d.distribution.sample(int(method[2:]), seed=key)
            jac = d.bijector.forward_log_det_jacobian(samples, event_ndims=0)
            return d.distribution.entropy() + jac.mean()
        samples = mu + sigma * jnp.asarray(nodes, mu.dtype)
        jac = d.bijector.forward_log_det_jacobian(samples, event_ndims=0)
        return d.distribution.entropy() + jnp.dot(jac, jnp.asarray(weights, mu.dtype))

    grad = jax.value_and_grad(entropy, argnums=(0, 1))

    @jax.jit
    def evaluate(mu, sigma, key):
        h, (dm, ds) = jax.vmap(grad)(mu, sigma, jax.random.split(key, mu.size))
        return jnp.stack([h, dm, ds])
    return evaluate


def check():
    print(jax.devices())
    mu, sigma = np.meshgrid([-4., -2., -.7, -.1, 0., .3, 1., 3., 5.],
                            [.05, .25, .5, .85, 1., 1.5, 2., 3., 5., 10., 90.])
    mu, sigma = mu.ravel(), sigma.ravel()
    target = reference(mu, sigma)
    repeats = 512
    x, y = [jnp.asarray(np.tile(v, repeats), jnp.float32) for v in (mu, sigma)]
    keys = jax.random.split(jax.random.PRNGKey(20261218), 101)
    print('method   RMS(H, dmu, dsigma) for sigma <= 2   stress RMS (sigma > 2)    median us / 8192')
    for method in ('MC1', 'MC4', 'GH8', 'GH16', 'GH32', 'GH64', 'policy'):
        f = estimator(method)
        result = np.asarray(f(x, y, keys[0])).reshape(3, repeats, -1)
        assert np.isfinite(result).all()
        err = result - target[:, None, :]
        rms = [np.sqrt((err[:, :, mask]**2).mean(axis=(1, 2))) for mask in (sigma <= 2, sigma > 2)]
        a, b = x[:8192], y[:8192]
        trials = list(keys)
        f(a, b, trials[0]).block_until_ready()
        times = []
        for k in trials[1:]:
            start = perf_counter()
            f(a, b, k).block_until_ready()
            times.append(1e6 * (perf_counter() - start))
        print(method, *rms, round(np.median(times), 1), flush=True)
        if method == 'policy':
            assert np.max(result[0]) < np.log(2.) + 1e-5
            np.testing.assert_array_less(rms[0], [1e-4, 3e-4, 3e-4])
            for agents in (1, 4):
                normal = tfd.Normal(jnp.zeros((agents, 2)), jnp.full((agents, 2), .5))
                dist = tfd.Independent(TanhTransformedDistribution(normal), reinterpreted_batch_ndims=1)
                expected = 2 * reference(np.array([0.]), np.array([.5]))[0, 0]
                np.testing.assert_allclose(dist.entropy(seed=keys[0]), np.full(agents, expected), atol=1e-5)

    # Averages over independent samples are much less noisy than pointwise MC.
    # Compare gradients of shared location/scale shifts over the same batches.
    ids = np.random.default_rng(17).choice(np.flatnonzero(sigma <= 2), (64, 4096))
    x, y = [jnp.asarray(v[ids.ravel()], jnp.float32) for v in (mu, sigma)]
    expected = target[:, ids].mean(axis=-1)
    print('RMS of 64 minibatch means, 4096 independent draws per minibatch')
    for method in ('MC1', 'MC4', 'policy'):
        values = np.asarray(estimator(method)(x, y, keys[1])).reshape(3, *ids.shape)
        print(method, np.sqrt(np.mean((values.mean(axis=-1) - expected)**2, axis=1)))


if __name__ == '__main__':
    check()
