"""A parameter with a Wishart posterior + prior."""

from collections.abc import Callable
from typing import Any

import probflow.utils.ops as O
from probflow.distributions import Wishart
from probflow.parameters.parameter import Parameter
from probflow.utils.base import BaseDistribution
from probflow.utils.initializers import xavier


class WishartParameter(Parameter):
    r"""A parameter with a Wishart posterior + prior.

    Uses the Cholesky decomposition lower triangular matrix of the scale
    matrix for parameterization.  To have the parameter samples be full
    covariance matrices, set ``output_tril=False``.

    TODO: math, explanations of different defn's via last 3 kwargs


    Parameters
    ----------
    d : int
        Number of dimensions
    prior : |Distribution| object
        Prior probability distribution function which has been instantiated
        with parameters.
        Default = :class:`.Wishart` ``(d*d, I(d, d))``
    batch_shape : int or list[int]
        Shape of independent Wishart parameter batches.
        Default = ``[]``
    output_tril : bool
        If False (default), the parameter samples will be full covariance matrices.
        If True, the parameter samples will be lower triangular matrices.
    name : str
        Name of the parameter(s).
        Default = ``'WishartParameter'``

    Examples
    --------
    TODO
    """

    def __init__(
        self,
        d: int,
        prior: BaseDistribution | None = None,
        output_tril: bool = False,
        batch_shape: int | list[int] | tuple[int, ...] = [],
        name: str = "WishartParameter",
    ):

        # Make batch shape a list
        if isinstance(batch_shape, int):
            batch_shape = [batch_shape]
        else:
            batch_shape = list(batch_shape)

        # Prior
        if prior is None:
            prior = Wishart(O.full(batch_shape, d * d), O.eye(d))

        # Transform
        if output_tril:
            transform = lambda x: O.cholesky(x)
        else:
            transform = None

        # Initializer and variable transforms
        initializer = {
            "df": lambda x: O.zeros(batch_shape),
            "scale_tril": lambda x: xavier(
                batch_shape + [int(d * (d + 1) / 2)]
            ),
        }
        var_transform: dict[str, Callable[..., Any] | None] = {
            "df": lambda x: d + O.exp(x),
            "scale_tril": lambda x: O.log_cholesky_transform(
                x, output_tril=True
            ),
        }

        super().__init__(
            shape=batch_shape,
            posterior=Wishart,
            prior=prior,
            transform=transform,
            initializer=initializer,
            var_transform=var_transform,
            name=name,
        )
