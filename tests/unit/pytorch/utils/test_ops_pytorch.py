import numpy as np
import pytest
import torch

import probflow as pf
from probflow.utils import ops


def is_close(a, b, tol=1e-3):
    """Check whether a value is close."""
    return np.abs(a - b) < tol


def test_kl_divergence():
    """Tests kl_divergence."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    # Divergence between a distribution and itself should be 0
    dist = torch.distributions.normal.Normal(0, 1)
    assert ops.kl_divergence(dist, dist).numpy() == 0.0

    # Divergence between two different distributions should be >0
    d1 = torch.distributions.normal.Normal(0, 1)
    d2 = torch.distributions.normal.Normal(1, 1)
    assert ops.kl_divergence(d1, d2).numpy() > 0.0

    # Divergence between more different distributions should be larger
    d1 = torch.distributions.normal.Normal(0, 1)
    d2 = torch.distributions.normal.Normal(1, 1)
    d3 = torch.distributions.normal.Normal(2, 1)
    assert (
        ops.kl_divergence(d1, d2).numpy() < ops.kl_divergence(d1, d3).numpy()
    )

    # Should auto-convert probflow distibutions
    dist = pf.Normal(0, 1)
    assert ops.kl_divergence(dist, dist).numpy() == 0.0


def test_wishart_kl_gradients():
    """Analytic gradients agree with finite differences for both distributions."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    def kl(df_p, scale_p, df_q, scale_q):
        p = torch.distributions.Wishart(
            df_p, scale_tril=scale_p, validate_args=False
        )
        q = torch.distributions.Wishart(
            df_q, scale_tril=scale_q, validate_args=False
        )
        return ops.kl_divergence(p, q)

    inputs = [
        torch.tensor(6.0, dtype=torch.float64, requires_grad=True),
        torch.tensor(
            [[2.0, 0.0], [1.0, 1.0]], dtype=torch.float64, requires_grad=True
        ),
        torch.tensor(4.0, dtype=torch.float64, requires_grad=True),
        torch.tensor(
            [[1.0, 0.0], [0.2, 1.5]], dtype=torch.float64, requires_grad=True
        ),
    ]
    assert torch.autograd.gradcheck(kl, inputs)


def test_squeeze():
    """Tests squeeze."""
    x = torch.randn([3, 2, 1])
    xo = ops.squeeze(x)
    assert isinstance(xo, torch.Tensor)
    assert xo.ndim == 2
    assert xo.shape[0] == 3
    assert xo.shape[1] == 2

    x = torch.randn([3, 2])
    xo = ops.squeeze(x)
    assert isinstance(xo, torch.Tensor)
    assert xo.ndim == 2
    assert xo.shape[0] == 3
    assert xo.shape[1] == 2


def test_expand_dims():
    """Tests expand_dims."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    val = torch.randn(3)
    val = ops.expand_dims(val, 1)
    assert val.ndim == 2
    assert val.shape[0] == 3
    assert val.shape[1] == 1

    val = torch.randn(3)
    val = ops.expand_dims(val, 0)
    assert val.ndim == 2
    assert val.shape[0] == 1
    assert val.shape[1] == 3


def test_ones():
    """Tests ones."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    # Scalar
    ones = ops.ones([1])
    assert isinstance(ones, torch.Tensor)
    assert ones.ndim == 1
    assert ones.shape[0] == 1
    assert ones.numpy() == 1.0

    # 1D
    ones = ops.ones([5])
    assert isinstance(ones, torch.Tensor)
    assert ones.ndim == 1
    assert ones.shape[0] == 5
    assert all(ones.numpy() == 1.0)

    # 2D
    ones = ops.ones([5, 4])
    assert isinstance(ones, torch.Tensor)
    assert ones.ndim == 2
    assert ones.shape[0] == 5
    assert ones.shape[1] == 4
    assert np.all(ones.numpy() == 1.0)

    # 3D
    ones = ops.ones([5, 4, 3])
    assert isinstance(ones, torch.Tensor)
    assert ones.ndim == 3
    assert ones.shape[0] == 5
    assert ones.shape[1] == 4
    assert ones.shape[2] == 3
    assert np.all(ones.numpy() == 1.0)


def test_zeros():
    """Tests zeros."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    # Scalar
    zeros = ops.zeros([1])
    assert isinstance(zeros, torch.Tensor)
    assert zeros.ndim == 1
    assert zeros.shape[0] == 1
    assert zeros.numpy() == 0.0

    # 1D
    zeros = ops.zeros([5])
    assert isinstance(zeros, torch.Tensor)
    assert zeros.ndim == 1
    assert zeros.shape[0] == 5
    assert all(zeros.numpy() == 0.0)

    # 2D
    zeros = ops.zeros([5, 4])
    assert isinstance(zeros, torch.Tensor)
    assert zeros.ndim == 2
    assert zeros.shape[0] == 5
    assert zeros.shape[1] == 4
    assert np.all(zeros.numpy() == 0.0)

    # 3D
    zeros = ops.zeros([5, 4, 3])
    assert isinstance(zeros, torch.Tensor)
    assert zeros.ndim == 3
    assert zeros.shape[0] == 5
    assert zeros.shape[1] == 4
    assert zeros.shape[2] == 3
    assert np.all(zeros.numpy() == 0.0)


def test_randn():
    """Tests randn."""
    # Scalar
    x = ops.randn([1])
    assert isinstance(x, torch.Tensor)
    assert x.ndim == 1
    assert x.shape[0] == 1
    assert x.detach().numpy() > -15
    assert x.detach().numpy() < 15

    # 1D
    x = ops.randn([5])
    assert isinstance(x, torch.Tensor)
    assert x.ndim == 1
    assert x.shape[0] == 5
    assert np.unique(x.detach().numpy()).shape[0] == 5

    # 2D
    x = ops.randn([5, 4])
    assert isinstance(x, torch.Tensor)
    assert x.ndim == 2
    assert x.shape[0] == 5
    assert x.shape[1] == 4
    assert np.unique(x.detach().numpy()).shape[0] == 5 * 4

    # 3D
    x = ops.randn([5, 4, 3])
    assert isinstance(x, torch.Tensor)
    assert x.ndim == 3
    assert x.shape[0] == 5
    assert x.shape[1] == 4
    assert x.shape[2] == 3
    assert np.unique(x.detach().numpy()).shape[0] == 5 * 4 * 3


def test_rand_rademacher():
    """Tests rand_rademacher."""
    # Scalar
    x = ops.rand_rademacher([1])
    assert isinstance(x, torch.Tensor)
    assert x.ndim == 1
    assert x.shape[0] == 1
    assert x.detach().numpy() == -1 or x.detach().numpy() == 1

    # 1D
    x = ops.rand_rademacher([5])
    assert isinstance(x, torch.Tensor)
    assert x.ndim == 1
    assert x.shape[0] == 5
    assert np.all((x.detach().numpy() == -1) | (x.detach().numpy() == 1))

    # 2D
    x = ops.rand_rademacher([5, 4])
    assert isinstance(x, torch.Tensor)
    assert x.ndim == 2
    assert x.shape[0] == 5
    assert x.shape[1] == 4
    assert np.all((x.detach().numpy() == -1) | (x.detach().numpy() == 1))

    # 3D
    x = ops.rand_rademacher([5, 4, 3])
    assert isinstance(x, torch.Tensor)
    assert x.ndim == 3
    assert x.shape[0] == 5
    assert x.shape[1] == 4
    assert x.shape[2] == 3
    assert np.all((x.detach().numpy() == -1) | (x.detach().numpy() == 1))


def test_shape():
    """Tests shape."""
    # Scalar
    x = ops.shape(torch.randn([1]))
    assert isinstance(x, list)
    assert x[0] == 1

    # 1D
    x = ops.shape(torch.randn([5]))
    assert isinstance(x, list)
    assert x[0] == 5

    # 2D
    x = ops.shape(torch.randn([5, 4]))
    assert isinstance(x, list)
    assert x[0] == 5
    assert x[1] == 4

    # 3D
    x = ops.shape(torch.randn([5, 4, 3]))
    assert isinstance(x, list)
    assert x[0] == 5
    assert x[1] == 4
    assert x[2] == 3


def test_eye():
    """Tests eye."""
    # Scalar
    eye = ops.eye(4)
    assert isinstance(eye, torch.Tensor)
    assert eye.ndim == 2
    assert eye.shape[0] == 4
    assert eye.shape[1] == 4
    assert eye.numpy()[0, 0] == 1.0
    assert eye.numpy()[0, 1] == 0.0


def test_sum():
    """Tests sum."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    # Should sum along the last dimension by default
    ones = torch.ones([5, 4, 3])
    val = ops.sum(ones)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert np.all(val.numpy() == 3.0)

    # But can change that w/ the axis kwarg
    ones = torch.ones([5, 4, 3])
    val = ops.sum(ones, axis=1)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 3
    assert np.all(val.numpy() == 4.0)

    # Should sum along all dimensions w/ axis=None
    ones = torch.ones([5, 4, 3])
    val = ops.sum(ones, axis=None)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 0
    assert val.numpy() == 60

    # Actually test values
    val = ops.sum(torch.Tensor([1.1, 2.0, 3.3]))
    assert is_close(val.numpy(), 6.4)


def test_prod():
    """Tests prod."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    # Should prod along the last dimension by default
    ones = torch.ones([5, 4, 3])
    val = ops.prod(ones)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert np.all(val.numpy() == 1.0)

    # But can change that w/ the axis kwarg
    ones = torch.ones([5, 4, 3])
    val = ops.prod(ones, axis=1)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 3
    assert np.all(val.numpy() == 1.0)

    # Actually test values
    val = ops.prod(torch.Tensor([1.1, 2.0, 3.3]))
    assert is_close(val.numpy(), 7.26)


def test_mean():
    """Tests mean."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    # Should mean along the last dimension by default
    ones = torch.ones([5, 4, 3])
    val = ops.mean(ones)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert np.all(val.numpy() == 1.0)

    # But can change that w/ the axis kwarg
    ones = torch.ones([5, 4, 3])
    val = ops.mean(ones, axis=1)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 3
    assert np.all(val.numpy() == 1.0)

    # Actually test values
    val = ops.mean(torch.Tensor([0.9, 1.9, 2.1, 3.1]))
    assert is_close(val.numpy(), 2.0)


def test_std():
    """Tests std."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    # Should std along the last dimension by default
    ones = torch.ones([5, 4, 3])
    val = ops.std(ones)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert np.all(val.numpy() == 0.0)

    # But can change that w/ the axis kwarg
    ones = torch.ones([5, 4, 3])
    val = ops.std(ones, axis=1)
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 2
    assert val.shape[0] == 5
    assert val.shape[1] == 3
    assert np.all(val.numpy() == 0.0)

    # Actually test values
    val = ops.std(torch.Tensor([0.9, 1.9, 2.1, 3.1]))
    assert is_close(val.numpy(), np.std([0.9, 1.9, 2.1, 3.1], ddof=1))
    val = ops.std(torch.Tensor([1.0, 2.0, 3.0]))
    assert is_close(val.numpy(), np.std([1.0, 2.0, 3.0], ddof=1))


def _test_elementwise(fn, inputs, outputs):
    """Test elementwise function."""
    # Should be elementwise
    val = fn(torch.randn([5, 4, 3]))
    assert isinstance(val, torch.Tensor)
    assert val.ndim == 3
    assert val.shape[0] == 5
    assert val.shape[1] == 4
    assert val.shape[2] == 3

    # Actually test values
    val = fn(torch.Tensor(inputs))
    for i in range(len(outputs)):
        assert is_close(val.numpy()[i], outputs[i])


def test_round():
    """Tests round."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    _test_elementwise(
        ops.round, [-0.9, 0.00001, 1.0, 3.14], [-1.0, 0.0, 1.0, 3.0]
    )


def test_abs():
    """Tests abs."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    _test_elementwise(ops.abs, [-1.0, 0.0, 1.0], [1.0, 0.0, 1.0])


def test_square():
    """Tests square."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    _test_elementwise(
        ops.square, [-2.0, -1.0, 0.0, 1.0, 3.0], [4.0, 1.0, 0.0, 1.0, 9.0]
    )


def test_sqrt():
    """Tests sqrt."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    _test_elementwise(ops.sqrt, [0.0, 1.0, 4.0, 100.0], [0.0, 1.0, 2.0, 10.0])


def test_exp():
    """Tests exp."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    _test_elementwise(
        ops.exp, [-1.0, 0.0, 1.0, 4.0], [np.exp(-1.0), 1.0, np.e, np.exp(4.0)]
    )


def test_relu():
    """Tests relu."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    _test_elementwise(
        ops.relu, [-1.0, -0.1, 0.0, 0.1, 1.0], [0.0, 0.0, 0.0, 0.1, 1.0]
    )


def test_softplus():
    """Tests softplus."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    sp = lambda x: np.log(1.0 + np.exp(x))
    _test_elementwise(
        ops.softplus,
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        [sp(e) for e in [-2.0, -1.0, 0.0, 1.0, 2.0]],
    )


def test_sigmoid():
    """Tests sigmoid."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    sm = lambda x: 1.0 / (1.0 + np.exp(-x))
    _test_elementwise(
        ops.sigmoid,
        [-5.0, -1.0, 0.0, 1.0, 5.0],
        [sm(e) for e in [-5.0, -1.0, 0.0, 1.0, 5.0]],
    )


def test_gather():
    """Tests gather."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    # Should lookup along 1st axis by default
    vals = torch.Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    inds = torch.LongTensor([0, 1, 2, 1, 0])
    output = ops.gather(vals, inds)
    assert output.ndim == 2
    assert output.shape[0] == 5
    assert output.shape[1] == 2
    assert output.numpy()[0, 0] == 1.0
    assert output.numpy()[0, 1] == 2.0
    assert output.numpy()[1, 0] == 3.0
    assert output.numpy()[1, 1] == 4.0
    assert output.numpy()[2, 0] == 5.0
    assert output.numpy()[2, 1] == 6.0
    assert output.numpy()[3, 0] == 3.0
    assert output.numpy()[3, 1] == 4.0
    assert output.numpy()[4, 0] == 1.0
    assert output.numpy()[4, 1] == 2.0

    # But can set axis
    inds = torch.LongTensor([1, 0, 1, 0])
    output = ops.gather(vals, inds, axis=1)
    assert output.ndim == 2
    assert output.shape[0] == 3
    assert output.shape[1] == 4
    assert output.numpy()[0, 0] == 2.0
    assert output.numpy()[1, 0] == 4.0
    assert output.numpy()[2, 0] == 6.0
    assert output.numpy()[0, 1] == 1.0
    assert output.numpy()[1, 1] == 3.0
    assert output.numpy()[2, 1] == 5.0
    assert output.numpy()[0, 2] == 2.0
    assert output.numpy()[1, 2] == 4.0
    assert output.numpy()[2, 2] == 6.0
    assert output.numpy()[0, 3] == 1.0
    assert output.numpy()[1, 3] == 3.0
    assert output.numpy()[2, 3] == 5.0


def test_cat():
    """Tests cat."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    a = torch.randn([2, 3, 5])
    b = torch.randn([2, 3, 5])
    val = ops.cat([a, b])
    assert val.ndim == 3
    assert val.shape[0] == 4
    assert val.shape[1] == 3
    assert val.shape[2] == 5
    val = ops.cat([a, b], axis=1)
    assert val.ndim == 3
    assert val.shape[0] == 2
    assert val.shape[1] == 6
    assert val.shape[2] == 5
    val = ops.cat([a, b], axis=2)
    assert val.ndim == 3
    assert val.shape[0] == 2
    assert val.shape[1] == 3
    assert val.shape[2] == 10


def test_additive_logistic_transform():
    """Tests additive_logistic_transform."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    a = torch.randn([2, 3, 5])
    val = ops.additive_logistic_transform(a)
    assert val.ndim == 3
    assert val.shape[0] == 2
    assert val.shape[1] == 3
    assert val.shape[2] == 6


def test_insert_col_of():
    """Tests add_col_of."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    a = torch.randn([2, 3, 5])
    val = ops.insert_col_of(a, 1)
    assert val.ndim == 3
    assert val.shape[0] == 2
    assert val.shape[1] == 3
    assert val.shape[2] == 6
    assert (val[:, :, 0] == 1).all()


def test_log_cholesky_transform_output_tril():
    """Tests the lower-triangular output of the log-Cholesky transform."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)
    values = torch.tensor([0.1, 0.2, 0.3])
    factor = ops.log_cholesky_transform(values, output_tril=True)
    covariance = ops.log_cholesky_transform(values)

    assert factor.shape == (2, 2)
    assert torch.allclose(factor, torch.tril(factor))
    assert torch.all(torch.diagonal(factor) > 0)
    assert torch.allclose(covariance, factor @ factor.T)


def test_correlation_cholesky_transform():
    """Tests the correlation Cholesky transform."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    factor = ops.correlation_cholesky_transform(values, output_tril=True)
    correlation = ops.correlation_cholesky_transform(values)

    expected_factor = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
            [2.0 / np.sqrt(14.0), 3.0 / np.sqrt(14.0), 1.0 / np.sqrt(14.0)],
        ],
        dtype=torch.float64,
    )
    assert factor.shape == (3, 3)
    assert torch.allclose(factor, expected_factor)
    assert torch.allclose(factor, torch.tril(factor))
    assert torch.allclose(correlation, factor @ factor.T)
    assert torch.allclose(
        torch.diagonal(correlation), torch.ones(3, dtype=torch.float64)
    )


def test_correlation_cholesky_transform_batched():
    """Tests batched correlation Cholesky transforms."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    values = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    factor = ops.correlation_cholesky_transform(values, output_tril=True)
    correlation = ops.correlation_cholesky_transform(values)

    assert factor.shape == (2, 3, 3)
    assert correlation.shape == (2, 3, 3)
    assert torch.allclose(factor[0], torch.eye(3))
    assert torch.allclose(correlation[0], torch.eye(3))
    assert torch.allclose(correlation, correlation.transpose(-1, -2))
    assert torch.allclose(
        torch.diagonal(correlation, dim1=-2, dim2=-1),
        torch.ones(2, 3),
    )


def test_correlation_cholesky_transform_zero_values():
    """Zero unconstrained values produce identity matrices."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    factor = ops.correlation_cholesky_transform(
        torch.zeros(3), output_tril=True
    )
    correlation = ops.correlation_cholesky_transform(torch.zeros(3))

    assert torch.allclose(factor, torch.eye(3))
    assert torch.allclose(correlation, torch.eye(3))


@pytest.mark.parametrize("length", [2, 4, 5, 7])
def test_correlation_cholesky_transform_invalid_length(length):
    """Rejects vector lengths that cannot describe a correlation matrix."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    with pytest.raises(ValueError, match="not compatible"):
        ops.correlation_cholesky_transform(torch.zeros(length))


def test_correlation_cholesky_transform_gradients():
    """The PyTorch transform supports reverse-mode gradients."""
    pf.set_backend(pf.ProbflowBackend.PYTORCH)

    values = torch.tensor(
        [0.2, -0.4, 0.7], dtype=torch.float64, requires_grad=True
    )
    correlation = ops.correlation_cholesky_transform(values)
    correlation.sum().backward()

    assert values.grad is not None
    assert torch.all(torch.isfinite(values.grad))
