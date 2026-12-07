"""Set the learning rate as a function of the current epoch."""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np

from .callback import Callback


class LearningRateScheduler(Callback):
    """Set the learning rate as a function of the current epoch.

    Parameters
    ----------
    fn : callable
        Function which takes the current epoch as an argument and returns a
        learning rate.
    verbose : bool
        Whether to print the learning rate each epoch (if True) or not (if
        False).  Default = False


    Examples
    --------
    See the user guide section on :ref:`user-guide-lr-scheduler`.
    training`.

    """

    def __init__(self, fn: Callable[[int], float], verbose: bool = False):

        # Check type
        if not callable(fn):
            raise TypeError("fn must be a callable")
        if not isinstance(fn(1), float):
            raise TypeError("fn must return a float given an epoch number")

        # Store function
        self.fn: Callable[[int], float] = fn
        self.verbose: bool = verbose
        self.current_epoch: int = 0
        self.current_lr: float = 0.0
        self.epochs: list[int] = []
        self.learning_rate: list[float] = []

    def on_epoch_start(self) -> None:
        """Set the learning rate at the start of each epoch."""
        self.current_epoch += 1
        self.current_lr = self.fn(self.current_epoch)
        self.model.set_learning_rate(self.current_lr)
        self.epochs += [self.current_epoch]
        self.learning_rate += [self.current_lr]
        if self.verbose:
            print(
                f"Epoch {self.current_epoch} - learning rate {self.current_lr}"
            )

    def plot(self, **kwargs) -> None:
        """Plot the learning rate as a function of epoch.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments are passed to matplotlib.pyplot.plot
        """
        plt.plot(self.epochs, self.learning_rate, **kwargs)
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")

    def plot_expected_lr_schedule(self, epochs: int, **kwargs) -> None:
        """Plot the expected learning rate schedule for a given number of epochs.

        Parameters
        ----------
        epochs : int
            Number of epochs to plot the learning rate for.
        **kwargs
            Additional keyword arguments are passed to matplotlib.pyplot.plot
        """
        expected_lr = [self.fn(epoch) for epoch in range(1, epochs + 1)]
        plt.plot(range(1, epochs + 1), expected_lr, **kwargs)
        plt.xlabel("Epoch")
        plt.ylabel("Expected Learning Rate")


class LearningRateAnnealer(LearningRateScheduler):
    """Decay the learning rate across epochs.

    Parameters
    ----------
    epochs : int
        Total number of epochs over which to decay the learning rate.
    lr_start : float
        Initial learning rate at the start of training.
    lr_end : float, optional
        Final learning rate at the end of training.  Default = 0.0
    verbose : bool
        Whether to print the learning rate each epoch (if True) or not (if
        False).  Default = False
    """

    def __init__(
        self,
        epochs: int,
        lr_start: float,
        lr_end: float = 0.0,
        verbose: bool = False,
    ):

        # Check type
        if not isinstance(epochs, int):
            raise TypeError("epochs must be an int")
        if not isinstance(lr_start, float):
            raise TypeError("lr_start must be a float")
        if not isinstance(lr_end, float):
            raise TypeError("lr_end must be a float")

        # Linear decay from lr_start to lr_end over the given number of epochs
        fn = lambda epoch: (
            (epochs - epoch) / epochs * (lr_start - lr_end) + lr_end
        )
        super().__init__(fn=fn, verbose=verbose)


class LearningRateCyclicalAnnealer(LearningRateScheduler):
    """Cycle the learning rate across epochs.

    Parameters
    ----------
    epochs : int
        Total number of epochs over which to cycle the learning rate.
    lr_max : float
        Maximum learning rate during the cycle.
    lr_min : float, optional
        Minimum learning rate during the cycle.  Default = 0.0
    n_cycles : float, optional
        Number of cycles to complete over the given number of epochs.  Default = 5
    decay : bool, optional
        Whether to apply linear decay to the cyclical learning rate.  Default = True
    warm_restarts : bool, optional
        Whether to use warm restarts for the cyclical learning rate.  Default = True
    verbose : bool
        Whether to print the learning rate each epoch (if True) or not (if
        False).  Default = False
    """

    def __init__(
        self,
        epochs: int,
        lr_max: float,
        lr_min: float = 0.0,
        n_cycles: float = 5,
        decay: bool = True,
        warm_restarts: bool = True,
        verbose: bool = False,
    ):

        # Check input types
        if not isinstance(epochs, int):
            raise TypeError("epochs must be an int")
        if not isinstance(lr_max, float):
            raise TypeError("lr_max must be a float")
        if not isinstance(lr_min, float):
            raise TypeError("lr_min must be a float")
        if not isinstance(n_cycles, (int, float)):
            raise TypeError("n_cycles must be an int or float")
        if not isinstance(decay, bool):
            raise TypeError("decay must be a bool")
        if not isinstance(warm_restarts, bool):
            raise TypeError("warm_restarts must be a bool")
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be a bool")

        # Cyclical learning rate, optionally with warm restarts and linear decay
        cyclic_fn_cold_restarts = lambda epoch: (
            0.5
            * (1 + np.cos(2 * np.pi * epoch / epochs * n_cycles))
            * (lr_max - lr_min)
            + lr_min
        )
        cyclic_fn_warm_restarts = lambda epoch: (
            0.5
            * (1 + np.cos(2 * np.pi * epoch / epochs * n_cycles / 2 % np.pi))
            * (lr_max - lr_min)
            + lr_min
        )
        cyclic_fn = (
            cyclic_fn_warm_restarts
            if warm_restarts
            else cyclic_fn_cold_restarts
        )
        decayed_cyclic_fn = lambda epoch: (
            cyclic_fn(epoch) * (epochs - epoch) / epochs
        )
        final_fn = decayed_cyclic_fn if decay else cyclic_fn
        super().__init__(fn=final_fn, verbose=verbose)
