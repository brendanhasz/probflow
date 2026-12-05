import numpy as np
import pytest
import tensorflow as tf
import tensorflow_probability as tfp

import probflow as pf
from probflow.utils import ops
from probflow.utils.casting import to_numpy


def test_kl_divergence():
    """Tests kl_divergence."""
    # Divergence between a distribution and itself should be 0
    dist = tfp.distributions.Normal(0, 1)
    assert to_numpy(ops.kl_divergence(dist, dist)) == 0.0

    # Divergence between two different distributions should be >0
    d1 = tfp.distributions.Normal(0, 1)
    d2 = tfp.distributions.Normal(1, 1)
    assert to_numpy(ops.kl_divergence(d1, d2)) > 0.0

    # Divergence between more different distributions should be larger
    d1 = tfp.distributions.Normal(0, 1)
    d2 = tfp.distributions.Normal(1, 1)
    d3 = tfp.distributions.Normal(2, 1)
    assert to_numpy(ops.kl_divergence(d1, d2)) < to_numpy(
        ops.kl_divergence(d1, d3)
    )

    # Should auto-convert probflow distibutions
    dist = pf.Normal(0, 1)
    assert to_numpy(ops.kl_divergence(dist, dist)) == 0.0


def test_wishart_kl_divergence():
    """Tests kl_divergence for Wishart distributions in tensorflow."""

    def kl(df_p, scale_p, df_q, scale_q):
        p = tfp.distributions.WishartTriL(df_p, scale_p)
        q = tfp.distributions.WishartTriL(df_q, scale_q)
        return ops.kl_divergence(p, q)

    inputs = [
        tf.constant(6.0, dtype=tf.float64),
        tf.constant([[2.0, 0.0], [1.0, 1.0]], dtype=tf.float64),
        tf.constant(4.0, dtype=tf.float64),
        tf.constant([[1.0, 0.0], [0.2, 1.5]], dtype=tf.float64),
    ]
    theoretical, numerical = tf.test.compute_gradient(kl, inputs)
    for actual, expected in zip(theoretical, numerical):
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_wishart_kl_divergence_tf_function():
    @tf.function(
        input_signature=[
            tf.TensorSpec([None, None], tf.float32),
            tf.TensorSpec([None, None], tf.float32),
        ]
    )
    def kl(scale_p, scale_q):
        p = tfp.distributions.WishartTriL(6.0, scale_p)
        q = tfp.distributions.WishartTriL(4.0, scale_q)
        return ops.kl_divergence(p, q)

    actual = kl([[2.0, 0.0], [1.0, 1.0]], tf.eye(2))
    expected = 97 / 6 - 6 * np.log(2) - np.log(3) - 2 * np.euler_gamma
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5)


def test_squeeze():
    """Tests squeeze."""
    x = tf.random.normal([3, 2, 1])
    xo = ops.squeeze(x)
    assert isinstance(xo, tf.Tensor)
    assert xo.ndim == 2
    assert xo.shape[0] == 3
    assert xo.shape[1] == 2

    x = tf.random.normal([3, 2])
    xo = ops.squeeze(x)
    assert isinstance(xo, tf.Tensor)
    assert xo.ndim == 2
    assert xo.shape[0] == 3
    assert xo.shape[1] == 2


def test_ones():
    """Tests ones."""
    # Scalar
    ones = ops.ones([1])
    assert isinstance(ones, tf.Tensor)
    assert ones.ndim == 1
    assert ones.shape[0] == 1
    assert to_numpy(ones) == 1.0

    # 1D
    ones = ops.ones([5])
    assert isinstance(ones, tf.Tensor)
    assert ones.ndim == 1
    assert ones.shape[0] == 5
    assert all(to_numpy(ones) == 1.0)

    # 2D
    ones = ops.ones([5, 4])
    assert isinstance(ones, tf.Tensor)
    assert ones.ndim == 2
    assert ones.shape[0] == 5
    assert ones.shape[1] == 4
    assert np.all(to_numpy(ones) == 1.0)

    # 3D
    ones = ops.ones([5, 4, 3])
    assert isinstance(ones, tf.Tensor)
    assert ones.ndim == 3
    assert ones.shape[0] == 5
    assert ones.shape[1] == 4
    assert ones.shape[2] == 3
    assert np.all(to_numpy(ones) == 1.0)


def test_zeros():
    """Tests zeros."""
    # Scalar
    zeros = ops.zeros([1])
    assert isinstance(zeros, tf.Tensor)
    assert zeros.ndim == 1
    assert zeros.shape[0] == 1
    assert to_numpy(zeros) == 0.0

    # 1D
    zeros = ops.zeros([5])
    assert isinstance(zeros, tf.Tensor)
    assert zeros.ndim == 1
    assert zeros.shape[0] == 5
    assert all(to_numpy(zeros) == 0.0)

    # 2D
    zeros = ops.zeros([5, 4])
    assert isinstance(zeros, tf.Tensor)
    assert zeros.ndim == 2
    assert zeros.shape[0] == 5
    assert zeros.shape[1] == 4
    assert np.all(to_numpy(zeros) == 0.0)

    # 3D
    zeros = ops.zeros([5, 4, 3])
    assert isinstance(zeros, tf.Tensor)
    assert zeros.ndim == 3
    assert zeros.shape[0] == 5
    assert zeros.shape[1] == 4
    assert zeros.shape[2] == 3
    assert np.all(to_numpy(zeros) == 0.0)


def test_full():
    """Tests full."""
    # Scalar
    twos = ops.full([1], 2.0)
    assert isinstance(twos, tf.Tensor)
    assert twos.ndim == 1
    assert twos.shape[0] == 1
    assert to_numpy(twos) == 2.0

    # 1D
    twos = ops.full([5], 2)
    assert isinstance(twos, tf.Tensor)
    assert twos.ndim == 1
    assert twos.shape[0] == 5
    assert all(to_numpy(twos) == 2.0)

    # 2D
    twos = ops.full([5, 4], 2.0)
    assert isinstance(twos, tf.Tensor)
    assert twos.ndim == 2
    assert twos.shape[0] == 5
    assert twos.shape[1] == 4
    assert np.all(to_numpy(twos) == 2.0)

    # 3D
    twos = ops.full([5, 4, 3], 2)
    assert isinstance(twos, tf.Tensor)
    assert twos.ndim == 3
    assert twos.shape[0] == 5
    assert twos.shape[1] == 4
    assert twos.shape[2] == 3
    assert np.all(to_numpy(twos) == 2.0)


def test_randn():
    """Tests randn."""
    # Scalar
    x = ops.randn([1])
    assert isinstance(x, tf.Tensor)
    assert x.ndim == 1
    assert x.shape[0] == 1
    assert to_numpy(x) > -15
    assert to_numpy(x) < 15

    # 1D
    x = ops.randn([5])
    assert isinstance(x, tf.Tensor)
    assert x.ndim == 1
    assert x.shape[0] == 5
    assert np.unique(to_numpy(x)).shape[0] == 5

    # 2D
    x = ops.randn([5, 4])
    assert isinstance(x, tf.Tensor)
    assert x.ndim == 2
    assert x.shape[0] == 5
    assert x.shape[1] == 4
    assert np.unique(to_numpy(x)).shape[0] == 5 * 4

    # 3D
    x = ops.randn([5, 4, 3])
    assert isinstance(x, tf.Tensor)
    assert x.ndim == 3
    assert x.shape[0] == 5
    assert x.shape[1] == 4
    assert x.shape[2] == 3
    assert np.unique(to_numpy(x)).shape[0] == 5 * 4 * 3


def test_rand_rademacher():
    """Tests rand_rademacher."""
    # Scalar
    x = ops.rand_rademacher([1])
    assert isinstance(x, tf.Tensor)
    assert x.ndim == 1
    assert x.shape[0] == 1
    assert to_numpy(x) == -1 or to_numpy(x) == 1

    # 1D
    x = ops.rand_rademacher([5])
    assert isinstance(x, tf.Tensor)
    assert x.ndim == 1
    assert x.shape[0] == 5
    assert np.all((to_numpy(x) == -1) | (to_numpy(x) == 1))

    # 2D
    x = ops.rand_rademacher([5, 4])
    assert isinstance(x, tf.Tensor)
    assert x.ndim == 2
    assert x.shape[0] == 5
    assert x.shape[1] == 4
    assert np.all((to_numpy(x) == -1) | (to_numpy(x) == 1))

    # 3D
    x = ops.rand_rademacher([5, 4, 3])
    assert isinstance(x, tf.Tensor)
    assert x.ndim == 3
    assert x.shape[0] == 5
    assert x.shape[1] == 4
    assert x.shape[2] == 3
    assert np.all((to_numpy(x) == -1) | (to_numpy(x) == 1))


def test_shape():
    """Tests shape."""
    # Scalar
    x = ops.shape(tf.random.normal([1]))
    assert isinstance(x, list)
    assert x[0] == 1

    # 1D
    x = ops.shape(tf.random.normal([5]))
    assert isinstance(x, list)
    assert x[0] == 5

    # 2D
    x = ops.shape(tf.random.normal([5, 4]))
    assert isinstance(x, list)
    assert x[0] == 5
    assert x[1] == 4

    # 3D
    x = ops.shape(tf.random.normal([5, 4, 3]))
    assert isinstance(x, list)
    assert x[0] == 5
    assert x[1] == 4
    assert x[2] == 3


def test_eye():
    """Tests eye."""
    # Scalar
    eye = ops.eye(4)
    assert isinstance(eye, tf.Tensor)
    assert eye.ndim == 2
    assert eye.shape[0] == 4
    assert eye.shape[1] == 4
    assert to_numpy(eye)[0, 0] == 1.0
    assert to_numpy(eye)[0, 1] == 0.0


def test_sum():
    """Tests sum."""
    # Should sum along the last dimension by default
    ones = tf.ones([5, 4, 3])
    val = ops.sum(ones)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert np.all(to_numpy(val) == 3.0)

    # But can change that w/ the axis kwarg
    ones = tf.ones([5, 4, 3])
    val = ops.sum(ones, axis=1)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 3
    assert np.all(to_numpy(val) == 4.0)

    # Should sum along all dimensions w/ axis=None
    ones = tf.ones([5, 4, 3])
    val = ops.sum(ones, axis=None)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 0
    assert to_numpy(val) == 60

    # Actually test values
    val = ops.sum(tf.constant([1.1, 2.0, 3.3]))
    assert np.isclose(to_numpy(val), 6.4)


def test_prod():
    """Tests prod."""
    # Should prod along the last dimension by default
    ones = tf.ones([5, 4, 3])
    val = ops.prod(ones)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert np.all(to_numpy(val) == 1.0)

    # But can change that w/ the axis kwarg
    ones = tf.ones([5, 4, 3])
    val = ops.prod(ones, axis=1)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 3
    assert np.all(to_numpy(val) == 1.0)

    # Actually test values
    val = ops.prod(tf.constant([1.1, 2.0, 3.3]))
    assert np.isclose(to_numpy(val), 7.26)


def test_mean():
    """Tests mean."""
    # Should mean along the last dimension by default
    ones = tf.ones([5, 4, 3])
    val = ops.mean(ones)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert np.all(to_numpy(val) == 1.0)

    # But can change that w/ the axis kwarg
    ones = tf.ones([5, 4, 3])
    val = ops.mean(ones, axis=1)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 3
    assert np.all(to_numpy(val) == 1.0)

    # Actually test values
    val = ops.mean(tf.constant([0.9, 1.9, 2.1, 3.1]))
    assert np.isclose(to_numpy(val), 2.0)


def test_std():
    """Tests std."""
    # Should std along the last dimension by default
    ones = tf.ones([5, 4, 3])
    val = ops.std(ones)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert np.all(to_numpy(val) == 0.0)

    # But can change that w/ the axis kwarg
    ones = tf.ones([5, 4, 3])
    val = ops.std(ones, axis=1)
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 3
    assert np.all(to_numpy(val) == 0.0)

    # Actually test values
    val = ops.std(tf.constant([0.9, 1.9, 2.1, 3.1]))
    assert np.isclose(to_numpy(val), 0.781024968)
    val = ops.std(tf.constant([1.0, 2.0, 3.0]))
    assert np.isclose(to_numpy(val), 0.816496581)


def _test_elementwise(fn, inputs, outputs):
    """Test elementwise function."""
    # Should be elementwise
    val = fn(tf.random.normal([5, 4, 3]))
    assert isinstance(val, tf.Tensor)
    assert val.ndim == 3
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert val.shape[2] == 3

    # Actually test values
    val = fn(tf.constant(inputs))
    for i in range(len(outputs)):
        assert np.isclose(to_numpy(val)[i], outputs[i])


def test_round():
    """Tests round."""
    _test_elementwise(
        ops.round, [-0.9, 0.00001, 1.0, 3.14], [-1.0, 0.0, 1.0, 3.0]
    )


def test_abs():
    """Tests abs."""
    _test_elementwise(ops.abs, [-1.0, 0.0, 1.0], [1.0, 0.0, 1.0])


def test_square():
    """Tests square."""
    _test_elementwise(
        ops.square, [-2.0, -1.0, 0.0, 1.0, 3.0], [4.0, 1.0, 0.0, 1.0, 9.0]
    )


def test_sqrt():
    """Tests sqrt."""
    _test_elementwise(ops.sqrt, [0.0, 1.0, 4.0, 100.0], [0.0, 1.0, 2.0, 10.0])


def test_exp():
    """Tests exp."""
    _test_elementwise(
        ops.exp, [-1.0, 0.0, 1.0, 4.0], [np.exp(-1.0), 1.0, np.e, np.exp(4.0)]
    )


def test_relu():
    """Tests relu."""
    _test_elementwise(
        ops.relu, [-1.0, -0.1, 0.0, 0.1, 1.0], [0.0, 0.0, 0.0, 0.1, 1.0]
    )


def test_softplus():
    """Tests softplus."""
    sp = lambda x: np.log(1.0 + np.exp(x))
    _test_elementwise(
        ops.softplus,
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        [sp(e) for e in [-2.0, -1.0, 0.0, 1.0, 2.0]],
    )


def test_sigmoid():
    """Tests sigmoid."""
    sm = lambda x: 1.0 / (1.0 + np.exp(-x))
    _test_elementwise(
        ops.sigmoid,
        [-5.0, -1.0, 0.0, 1.0, 5.0],
        [sm(e) for e in [-5.0, -1.0, 0.0, 1.0, 5.0]],
    )


def test_gather():
    """Tests gather."""
    # Should lookup along 1st axis by default
    vals = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    inds = tf.constant([0, 1, 2, 1, 0], dtype=tf.int32)
    output = ops.gather(vals, inds)
    assert output.ndim == 2
    assert output.shape[0] == 5
    assert output.shape[1] == 2
    assert to_numpy(output)[0, 0] == 1.0
    assert to_numpy(output)[0, 1] == 2.0
    assert to_numpy(output)[1, 0] == 3.0
    assert to_numpy(output)[1, 1] == 4.0
    assert to_numpy(output)[2, 0] == 5.0
    assert to_numpy(output)[2, 1] == 6.0
    assert to_numpy(output)[3, 0] == 3.0
    assert to_numpy(output)[3, 1] == 4.0
    assert to_numpy(output)[4, 0] == 1.0
    assert to_numpy(output)[4, 1] == 2.0

    # But can set axis
    inds = tf.constant([1, 0, 1, 0])
    output = ops.gather(vals, inds, axis=1)
    assert output.ndim == 2
    assert output.shape[0] == 3
    assert output.shape[1] == 4
    assert to_numpy(output)[0, 0] == 2.0
    assert to_numpy(output)[1, 0] == 4.0
    assert to_numpy(output)[2, 0] == 6.0
    assert to_numpy(output)[0, 1] == 1.0
    assert to_numpy(output)[1, 1] == 3.0
    assert to_numpy(output)[2, 1] == 5.0
    assert to_numpy(output)[0, 2] == 2.0
    assert to_numpy(output)[1, 2] == 4.0
    assert to_numpy(output)[2, 2] == 6.0
    assert to_numpy(output)[0, 3] == 1.0
    assert to_numpy(output)[1, 3] == 3.0
    assert to_numpy(output)[2, 3] == 5.0


def test_log_cholesky_transform_output_tril():
    """Tests the lower-triangular output of the log-Cholesky transform."""
    values = tf.constant([0.1, 0.2, 0.3])
    factor = ops.log_cholesky_transform(values, output_tril=True)
    covariance = ops.log_cholesky_transform(values)

    factor_array = to_numpy(factor)
    assert factor.shape == (2, 2)
    assert np.allclose(factor_array, np.tril(factor_array))
    assert np.all(np.diag(factor_array) > 0)
    assert np.allclose(to_numpy(covariance), factor_array @ factor_array.T)


def test_correlation_cholesky_transform():
    """Tests the correlation Cholesky transform."""
    values = tf.constant([1.0, 2.0, 3.0], dtype=tf.float64)
    factor = ops.correlation_cholesky_transform(values, output_tril=True)
    correlation = ops.correlation_cholesky_transform(values)

    expected_factor = tf.constant(
        [
            [1.0, 0.0, 0.0],
            [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
            [2.0 / np.sqrt(14.0), 3.0 / np.sqrt(14.0), 1.0 / np.sqrt(14.0)],
        ],
        dtype=tf.float64,
    )
    assert factor.shape == (3, 3)
    assert np.allclose(to_numpy(factor), to_numpy(expected_factor))
    assert np.allclose(to_numpy(factor), np.tril(to_numpy(factor)))
    assert np.allclose(
        to_numpy(correlation), to_numpy(factor @ tf.transpose(factor))
    )
    assert np.allclose(
        tf.linalg.diag_part(correlation).numpy(),
        np.ones(3),
    )


def test_correlation_cholesky_transform_batched():
    """Tests batched correlation Cholesky transforms."""
    values = tf.constant([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    factor = ops.correlation_cholesky_transform(values, output_tril=True)
    correlation = ops.correlation_cholesky_transform(values)

    assert factor.shape == (2, 3, 3)
    assert correlation.shape == (2, 3, 3)
    assert np.allclose(to_numpy(factor[0]), np.eye(3))
    assert np.allclose(to_numpy(correlation[0]), np.eye(3))
    assert np.allclose(
        to_numpy(correlation),
        to_numpy(tf.linalg.matrix_transpose(correlation)),
    )
    assert np.allclose(
        tf.linalg.diag_part(correlation).numpy(),
        np.ones((2, 3)),
    )


def test_correlation_cholesky_transform_zero_values():
    """Zero unconstrained values produce identity matrices."""
    factor = ops.correlation_cholesky_transform(tf.zeros(3), output_tril=True)
    correlation = ops.correlation_cholesky_transform(tf.zeros(3))

    assert np.allclose(to_numpy(factor), np.eye(3))
    assert np.allclose(to_numpy(correlation), np.eye(3))


@pytest.mark.parametrize("length", [2, 4, 5, 7])
def test_correlation_cholesky_transform_invalid_length(length):
    """Rejects vector lengths that cannot describe a correlation matrix."""
    with pytest.raises(ValueError, match="not compatible"):
        ops.correlation_cholesky_transform(tf.zeros(length))


def test_correlation_cholesky_transform_gradients():
    """The TensorFlow transform supports reverse-mode gradients."""
    values = tf.Variable([0.2, -0.4, 0.7], dtype=tf.float64)

    with tf.GradientTape() as tape:
        correlation = ops.correlation_cholesky_transform(values)
        loss = tf.reduce_sum(correlation)

    gradient = tape.gradient(loss, values)

    assert gradient.shape == values.shape
    assert np.all(np.isfinite(gradient.numpy()))
