import tensorflow_probability.substrates.jax as tfp
import jax.numpy as jnp
import numpy as np

tfd = tfp.distributions
tfb = tfp.bijectors

# Convert the exp(-x**2) Hermite rule to a standard-normal expectation.
_nodes, _weights = np.polynomial.hermite.hermgauss(32)
_NORMAL_NODES = np.sqrt(2.) * _nodes
_NORMAL_WEIGHTS = _weights / np.sqrt(np.pi)


class TanhTransformedDistribution(tfd.TransformedDistribution):

    def __init__(self, distribution: tfd.Distribution, threshold: float = 0.999, validate_args: bool = False):
        super().__init__(distribution=distribution, bijector=tfb.Tanh(), validate_args=validate_args)
        self._threshold = threshold
        self.inverse_threshold = self.bijector.inverse(threshold)

        inverse_threshold = self.bijector.inverse(threshold)
        # average(pdf) = p / epsilon
        # So log(average(pdf)) = log(p) - log(epsilon)
        log_epsilon = np.log(1.0 - threshold)

        self._log_prob_left = self.distribution.log_cdf(-inverse_threshold) - log_epsilon
        self._log_prob_right = self.distribution.log_survival_function(inverse_threshold) - log_epsilon

    def log_prob(self, value, name='log_prob', **kwargs):
        # Without this clip there would be NaNs in the inner tf.where and that
        # causes issues for some reasons.
        value = jnp.clip(value, -self._threshold, self._threshold)
        # The inverse image of {threshold} is the interval [atanh(threshold), inf]
        # which has a probability of "log_prob_right" under the given distribution.
        return jnp.where(
            value <= -self._threshold,
            self._log_prob_left,
            jnp.where(value >= self._threshold, self._log_prob_right, super().log_prob(value)),
        )

    def entropy(self, name='entropy', **kwargs):
        """Differentiable marginal entropy for a tanh-transformed Normal.

        Integrate over the last (quadrature) axis only. Independent sums the
        action dimensions afterwards. TFP uses a stable log-Jacobian even
        when the floating-point tanh has already rounded to +/-1.
        """
        normal = self.distribution
        nodes = jnp.asarray(_NORMAL_NODES, normal.dtype)
        weights = jnp.asarray(_NORMAL_WEIGHTS, normal.dtype)
        x = normal.loc[..., None] + normal.scale[..., None] * nodes
        correction = self.bijector.forward_log_det_jacobian(x, event_ndims=0)
        return normal.entropy() + jnp.sum(correction * weights, axis=-1)

    def _mode(self) -> jnp.ndarray:
        return self.bijector.forward(self.distribution.mode())

    @classmethod
    def _parameter_properties(cls, dtype, num_classes=None):
        td_properties = super()._parameter_properties(dtype, num_classes=num_classes)
        del td_properties["bijector"]
        return td_properties

    @property
    def experimental_is_sharded(self):
        raise NotImplementedError

    def _sample_n(self, n, seed=None, **kwargs):
        pass

    def _variance(self, **kwargs):
        pass

    @classmethod
    def _maximum_likelihood_parameters(cls, value):
        pass
