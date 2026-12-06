"""Set the learning rate as a function of the current epoch."""

from collections.abc import Callable

import matplotlib.pyplot as plt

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

    def __init__(self, epochs: int, lr_start: float, lr_end: float = 0.0, verbose: bool = False):

        # Check type
        if not isinstance(epochs, int):
            raise TypeError("epochs must be an int")
        if not isinstance(lr_start, float):
            raise TypeError("lr_start must be a float")
        if not isinstance(lr_end, float):
            raise TypeError("lr_end must be a float")

        # Linear decay from lr_start to lr_end over the given number of epochs
        fn = lambda epoch: (epochs - epoch) / epochs * (lr_start - lr_end) + lr_end
        super().__init__(fn=fn, verbose=verbose)