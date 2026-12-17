"""Correlation matrix parameter."""

from collections.abc import Callable

import probflow.utils.ops as O
from probflow.distributions import Normal
from probflow.parameters.parameter import Parameter
from probflow.utils.base import BaseDistribution
from probflow.utils.initializers import scale_xavier, xavier


class CorrelationMatrixParameter(Parameter):
    r"""Correlation matrix parameter.

    This is a convenience class for creating a :math:`d \times d` correlation
    matrix parameter :math:`\mathbf{R}` .

    First a vector :math:`\mathbf{r}` of :math:`k` unconstrained parameters
    are created, where :math:`k = \frac{d(d-1)}{2}`.  These parameters use a
    Normal variational posterior and by default all have a Normal prior:

    .. math::
        \mathbf{r}_i \sim \text{Normal}(\mu=0, \sigma=1), \quad i = 1, \dots, k

    Then this vector is packed into the strictly lower triangular of a
    :math:`d \times d` matrix :math:`\mathbf{L}_{raw}`.  That matrix is added to
    an identity matrix and normalized to have unit norm, resulting in the matrix
    :math:`\mathbf{L}`.

    .. math::
        \mathbf{L} = \frac{
            \mathbf{L}_{raw} + \mathbf{I}
        }{
            \|\mathbf{L}_{raw} + \mathbf{I}\|
        }

    which is the Cholesky factor of the :math:`d \times d` correlation matrix
    :math:`\mathbf{R}`:

    .. math::
        \mathbf{R} = \mathbf{L} \mathbf{L}^\top


    Parameters
    ----------
    d : int > 2
        Dimension of the correlation matrix (number of rows/columns).
    batch_shape : int | list[int]
        Shape of independent correlation matrix parameter batches.
        Default = ``[]`` (i.e. just a single correlation matrix)
    posterior : |Distribution| class
        Probability distribution class to use to approximate the posterior.
        Default = :class:`.Normal`
    prior : |Distribution| object
        Prior probability distribution function which has been instantiated
        with parameters.
        Default = :class:`.Normal` ``(0, 1)``
    transform : callable
        Transform to apply to the untransformed parameter samples.
        Default is to the .
    initializer : Dict[str, callable]
        Initializer functions to use for each variable of the variational
        posterior distribution.  Keys correspond to variable names (arguments
        to the distribution), and values contain functions to initialize those
        variables given ``shape`` as the single argument.
    var_transform : Dict[str, callable]
        Transform to apply to each variable of the variational posterior.
    name : str
        Name of the parameter(s).
        Default = ``'CorrelationMatrixParameter'``


    Examples
    --------
    See the multivariate section of the
    :doc:`Bayesian Correlation </examples/correlation>` example.
    """

    def __init__(
        self,
        d: int = 2,
        batch_shape: int | list[int] | tuple[int, ...] = [],
        posterior: type[BaseDistribution] = Normal,
        prior: BaseDistribution | None = None,
        transform: Callable | None = O.correlation_cholesky_transform,
        initializer: dict[str, Callable] = {
            "loc": xavier,
            "scale": scale_xavier,
        },
        var_transform: dict[str, Callable | None] = {
            "loc": None,
            "scale": O.softplus,
        },
        name: str = "CorrelationMatrixParameter",
    ):

        # Check type of d
        if not isinstance(d, int):
            raise TypeError("d must be an integer")
        if d < 2:
            raise ValueError("d must be >1")

        # Make batch shape a list
        if isinstance(batch_shape, int):
            batch_shape = [batch_shape]
        else:
            batch_shape = list(batch_shape)

        # Check values
        if any(e < 1 for e in batch_shape):
            raise ValueError("all shapes must be >0")

        # Create shape of underlying variable array
        n_unconstrained = d * (d - 1) // 2
        variable_shape = batch_shape + [n_unconstrained]

        # Default prior is Normal(0, 1), match shape so prior sampling works
        if prior is None:
            prior = Normal(
                O.zeros(variable_shape),
                O.ones(variable_shape),
            )

        # Initialize the parameter
        super().__init__(
            shape=variable_shape,
            posterior=posterior,
            prior=prior,
            transform=transform,
            initializer=initializer,
            var_transform=var_transform,
            name=name,
        )
