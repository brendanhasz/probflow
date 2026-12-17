import numpy as np
import pytest

from probflow.distributions import Normal
from probflow.parameters import CorrelationMatrixParameter
from probflow.utils.casting import to_default_dtype, to_numpy
from probflow.utils.validation import is_backend_tensor


def _is_symmetric_pd(samples):
    samples = np.asarray(samples)
    symmetric = (samples + np.swapaxes(samples, -1, -2)) / 2
    assert np.allclose(samples, np.swapaxes(samples, -1, -2), atol=1e-4)
    eigvals = np.linalg.eigvalsh(symmetric)
    return bool(np.all(eigvals > 0))


def test_CorrelationMatrixParameter_samples():
    """Tests correlation matrix parameter sample shapes."""
    d = 4
    param = CorrelationMatrixParameter(d)

    mean1 = param.posterior_mean()
    mean2 = param.posterior_mean()
    assert mean1.shape[-2:] == (d, d)
    assert np.all(mean1 == mean2)

    sample1 = param.posterior_sample()
    sample2 = param.posterior_sample()
    assert sample1.shape[-2:] == (d, d)
    assert not np.allclose(sample1, sample2)

    samples = param.posterior_sample(10)
    assert samples.ndim == 3
    assert samples.shape[0] == 10
    assert samples.shape[-2:] == (d, d)

    prior_sample = param.prior_sample()
    assert prior_sample.ndim == 2
    assert prior_sample.shape == (d, d)
    prior_samples = param.prior_sample(n=7)
    assert prior_samples.ndim == 3
    assert prior_samples.shape == (7, d, d)


def test_CorrelationMatrixParameter_batched_shape():
    """Parameter arrays return a correlation matrix at each batch position."""
    d = 3
    param = CorrelationMatrixParameter(d, batch_shape=[5, 2])

    assert list(param.untransformed_variables["loc"].shape) == [5, 2, 3]
    assert list(param.untransformed_variables["scale"].shape) == [5, 2, 3]

    mean = param.posterior_mean()
    assert mean.shape == (5, 2, d, d)

    sample = param.posterior_sample()
    assert sample.shape == (5, 2, d, d)

    samples = param.posterior_sample(10)
    assert samples.shape == (10, 5, 2, d, d)

    prior_sample = param.prior_sample()
    assert prior_sample.shape == (5, 2, d, d)

    prior_samples = param.prior_sample(n=7)
    assert prior_samples.shape == (7, 5, 2, d, d)


def test_CorrelationMatrixParameter_default_and_custom_priors():
    """A custom prior is respected instead of the default Normal prior."""
    d = 3
    k = d * (d - 1) // 2

    param = CorrelationMatrixParameter(d)
    assert isinstance(param.prior, Normal)

    custom = Normal(
        to_default_dtype(np.zeros(k)),
        to_default_dtype(np.ones(k)),
    )
    param = CorrelationMatrixParameter(d, prior=custom)
    assert param.prior is custom
    assert param.prior_sample().shape == (d, d)


def test_CorrelationMatrixParameter_kl_loss():
    """Correlation parameter KL loss is finite and scalar."""
    param = CorrelationMatrixParameter(3)
    loss = param.kl_loss()
    assert is_backend_tensor(loss)
    assert loss.ndim == 0
    assert np.isfinite(to_numpy(loss))
    assert to_numpy(loss) >= 0

    param.bayesian_update()
    np.testing.assert_allclose(to_numpy(param.kl_loss()), 0, atol=1e-5)


def test_CorrelationMatrixParameter_samples_are_correlation_matrices():
    """Posterior, mean, and prior samples are symmetric correlation matrices."""
    d = 3
    param = CorrelationMatrixParameter(d)
    samples = np.asarray(param.posterior_sample(100))

    assert _is_symmetric_pd(samples)
    diags = np.diagonal(samples, axis1=-2, axis2=-1)
    assert diags.shape[-1] == d
    assert np.allclose(diags, 1.0, atol=1e-4)

    mean = np.asarray(param.posterior_mean())
    assert _is_symmetric_pd(mean)
    assert np.allclose(
        np.diagonal(mean, axis1=-2, axis2=-1),
        np.ones(d),
        atol=1e-4,
    )

    prior_samples = np.asarray(param.prior_sample(50))
    assert _is_symmetric_pd(prior_samples)
    assert np.allclose(
        np.diagonal(prior_samples, axis1=-2, axis2=-1),
        np.ones(d),
        atol=1e-4,
    )


@pytest.mark.parametrize("d", [1, 0, -1])
def test_CorrelationMatrixParameter_invalid_dimension(d):
    """Dimensions smaller than two are rejected."""
    with pytest.raises(ValueError, match="d must be >1"):
        CorrelationMatrixParameter(d)


def test_CorrelationMatrixParameter_invalid_dimension_type():
    """The correlation dimension must be an integer."""
    with pytest.raises(TypeError, match="d must be an integer"):
        CorrelationMatrixParameter(3.0)
