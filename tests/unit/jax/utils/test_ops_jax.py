import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorflow_probability.substrates import jax as tfp_jax

import probflow as pf
from probflow.utils import ops
from probflow.utils.jax_variable import JaxVariable


def close(value, expected, tol=1e-3):
    """Check a scalar or array against an expected value."""
    assert np.allclose(np.asarray(value), np.asarray(expected), atol=tol)


def test_kl_divergence():
    """Tests KL divergence for JAX distributions."""
    dist = tfp_jax.distributions.Normal(0.0, 1.0)
    close(ops.kl_divergence(dist, dist), 0.0)
    first = tfp_jax.distributions.Normal(0.0, 1.0)
    second = tfp_jax.distributions.Normal(1.0, 1.0)
    third = tfp_jax.distributions.Normal(2.0, 1.0)
    assert float(ops.kl_divergence(first, second)) > 0
    assert float(ops.kl_divergence(first, second)) < float(
        ops.kl_divergence(first, third)
    )
    dist = pf.Normal(0.0, 1.0)
    close(ops.kl_divergence(dist, dist), 0.0)


def test_wishart_kl_divergence():
    def kl(df_p, scale_p, df_q, scale_q):
        p = tfp_jax.distributions.WishartTriL(df_p, scale_p)
        q = tfp_jax.distributions.WishartTriL(df_q, scale_q)
        return ops.kl_divergence(p, q)

    args = (
        jnp.array(6.0),
        jnp.array([[2.0, 0.0], [1.0, 1.0]]),
        jnp.array(4.0),
        jnp.array([[1.0, 0.0], [0.2, 1.5]]),
    )
    np.testing.assert_allclose(jax.jit(kl)(*args), kl(*args), rtol=1e-5)
    gradients = jax.grad(kl, argnums=(0, 1, 2, 3))(*args)
    step = 1e-3
    for arg_index, gradient in enumerate(gradients):
        for index in np.ndindex(gradient.shape):
            perturbation = jnp.zeros_like(args[arg_index]).at[index].set(step)
            plus = list(args)
            minus = list(args)
            plus[arg_index] = args[arg_index] + perturbation
            minus[arg_index] = args[arg_index] - perturbation
            numerical = (kl(*plus) - kl(*minus)) / (2 * step)
            np.testing.assert_allclose(
                gradient[index], numerical, rtol=2e-2, atol=2e-3
            )


def test_shape_helpers():
    """Tests squeeze, expand_dims, and shape."""
    value = jnp.ones((3, 2, 1))
    assert ops.squeeze(value).shape == (3, 2)
    assert ops.expand_dims(jnp.ones(3), 1).shape == (3, 1)
    assert ops.expand_dims(jnp.ones(3), 0).shape == (1, 3)
    assert ops.expand_dims(value, None).shape == value.shape
    assert ops.shape(jnp.ones((5, 4, 3))) == [5, 4, 3]


def test_creation_and_random_helpers():
    """Tests tensor creation and random helpers."""
    for function, expected in [(ops.ones, 1.0), (ops.zeros, 0.0)]:
        value = function([5, 4, 3])
        assert value.shape == (5, 4, 3)
        close(value, expected)
    assert ops.full([2, 3], 4.0).shape == (2, 3)
    assert ops.eye(4).shape == (4, 4)
    assert ops.randn([5, 4]).shape == (5, 4)
    rademacher = np.asarray(ops.rand_rademacher([5, 4]))
    assert np.all(np.isin(rademacher, [-1, 1]))


def test_reductions():
    """Tests sum, product, mean, and standard deviation."""
    value = jnp.ones((5, 4, 3))
    assert ops.sum(value).shape == (5, 4)
    close(ops.sum(value), 3.0)
    close(ops.sum(value, axis=None), 60.0)
    assert ops.prod(value, axis=1).shape == (5, 3)
    close(ops.prod(jnp.array([1.1, 2.0, 3.3])), 7.26)
    close(ops.mean(jnp.array([0.9, 1.9, 2.1, 3.1])), 2.0)
    close(ops.std(jnp.array([1.0, 2.0, 3.0])), np.std([1.0, 2.0, 3.0]))


def test_elementwise_helpers():
    """Tests elementwise mathematical and activation helpers."""
    values = jnp.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    close(ops.round(jnp.array([-0.9, 0.00001, 1.0, 3.14])), [-1, 0, 1, 3])
    close(ops.abs(values), [2, 1, 0, 1, 2])
    close(ops.square(values), [4, 1, 0, 1, 4])
    close(ops.sqrt(jnp.array([0.0, 1.0, 4.0])), [0, 1, 2])
    close(ops.exp(values), np.exp(np.asarray(values)))
    close(ops.relu(values), [0, 0, 0, 1, 2])
    close(ops.softplus(values), np.log1p(np.exp(np.asarray(values))))
    close(ops.sigmoid(values), 1 / (1 + np.exp(-np.asarray(values))))


def test_indexing_and_concatenation():
    """Tests gather and concatenation."""
    values = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    gathered = ops.gather(values, jnp.array([0, 1, 2, 1, 0]))
    assert gathered.shape == (5, 2)
    close(gathered, [[1, 2], [3, 4], [5, 6], [3, 4], [1, 2]])
    gathered = ops.gather(values, jnp.array([1, 0, 1, 0]), axis=1)
    assert gathered.shape == (3, 4)
    close(gathered, [[2, 1, 2, 1], [4, 3, 4, 3], [6, 5, 6, 5]])
    first = jnp.ones((2, 3, 5))
    second = jnp.zeros((2, 3, 5))
    assert ops.cat([first, second], axis=0).shape == (4, 3, 5)
    assert ops.cat([first, second], axis=1).shape == (2, 6, 5)
    assert ops.cat([first, second], axis=2).shape == (2, 3, 10)


def test_probability_transforms_and_variables():
    """Tests probability transforms and trainable variable creation."""
    values = jnp.zeros((2, 3, 5))
    transformed = ops.additive_logistic_transform(values)
    assert transformed.shape == (2, 3, 6)
    close(ops.sum(transformed, axis=-1), 1.0)
    inserted = ops.insert_col_of(values, 1.0)
    assert inserted.shape == (2, 3, 6)
    close(inserted[:, :, 0], 1.0)
    variable = ops.new_variable(jnp.ones(3))
    assert isinstance(variable, JaxVariable)
    assert variable.shape == (3,)
    close(variable, [1, 1, 1])


def test_matrix_helpers():
    """Tests transpose, reshape, copy, and Cholesky transforms."""
    value = jnp.arange(6.0).reshape((2, 3))
    assert ops.transpose(value).shape == (3, 2)
    assert ops.reshape(value, [3, 2]).shape == (3, 2)
    copied = ops.copy_tensor(value)
    close(copied, value)
    covariance = ops.log_cholesky_transform(jnp.array([0.0, 0.0, 0.0]))
    assert covariance.shape == (2, 2)
    close(covariance, jnp.eye(2))

    values = jnp.array([0.1, 0.2, 0.3])
    factor = ops.log_cholesky_transform(values, output_tril=True)
    covariance = ops.log_cholesky_transform(values)
    assert factor.shape == (2, 2)
    close(jnp.triu(factor, k=1), jnp.zeros((2, 2)))
    assert jnp.all(jnp.diag(factor) > 0)
    close(covariance, factor @ factor.T)


def test_correlation_cholesky_transform():
    """Tests the correlation Cholesky transform."""
    values = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)
    factor = ops.correlation_cholesky_transform(values, output_tril=True)
    correlation = ops.correlation_cholesky_transform(values)

    expected_factor = jnp.array(
        [
            [1.0, 0.0, 0.0],
            [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
            [2.0 / np.sqrt(14.0), 3.0 / np.sqrt(14.0), 1.0 / np.sqrt(14.0)],
        ],
        dtype=jnp.float64,
    )
    assert factor.shape == (3, 3)
    close(factor, expected_factor)
    close(jnp.triu(factor, k=1), jnp.zeros((3, 3)))
    close(correlation, factor @ factor.T)
    close(jnp.diag(correlation), jnp.ones(3, dtype=jnp.float64))


def test_correlation_cholesky_transform_batched():
    """Tests batched correlation Cholesky transforms."""
    values = jnp.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    factor = ops.correlation_cholesky_transform(values, output_tril=True)
    correlation = ops.correlation_cholesky_transform(values)

    assert factor.shape == (2, 3, 3)
    assert correlation.shape == (2, 3, 3)
    close(factor[0], jnp.eye(3))
    close(correlation[0], jnp.eye(3))
    close(correlation, jnp.swapaxes(correlation, -1, -2))
    close(jnp.diagonal(correlation, axis1=-2, axis2=-1), jnp.ones((2, 3)))


def test_correlation_cholesky_transform_zero_values():
    """Zero unconstrained values produce identity matrices."""
    factor = ops.correlation_cholesky_transform(jnp.zeros(3), output_tril=True)
    correlation = ops.correlation_cholesky_transform(jnp.zeros(3))

    close(factor, jnp.eye(3))
    close(correlation, jnp.eye(3))


@pytest.mark.parametrize("length", [2, 4, 5, 7])
def test_correlation_cholesky_transform_invalid_length(length):
    """Rejects vector lengths that cannot describe a correlation matrix."""
    with pytest.raises(ValueError, match="not compatible"):
        ops.correlation_cholesky_transform(jnp.zeros(length))


def test_correlation_cholesky_transform_gradients():
    """The JAX transform supports reverse-mode gradients."""
    values = jnp.array([0.2, -0.4, 0.7], dtype=jnp.float64)
    gradient = jax.grad(
        lambda x: jnp.sum(ops.correlation_cholesky_transform(x))
    )(values)

    assert gradient.shape == values.shape
    assert jnp.all(jnp.isfinite(gradient))
