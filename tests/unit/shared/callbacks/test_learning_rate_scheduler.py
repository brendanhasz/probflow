import matplotlib.pyplot as plt
import pytest
from get_model_and_data import get_model_and_data

from probflow.callbacks import LearningRateAnnealer, LearningRateScheduler


def test_LearningRateScheduler(plot):
    # Get a model and data
    """Test LearningRateScheduler."""
    my_model, x, y = get_model_and_data()

    # Test LearningRateScheduler
    lrs = LearningRateScheduler(lambda x: 1e-2 / x, verbose=True)
    my_model.fit(x, y, batch_size=5, epochs=10, callbacks=[lrs])
    assert isinstance(lrs.current_epoch, int)
    assert lrs.current_epoch == 10
    assert isinstance(lrs.current_lr, float)
    assert lrs.current_lr == 1e-3
    assert isinstance(lrs.epochs, list)
    assert len(lrs.epochs) == 10
    assert isinstance(lrs.learning_rate, list)
    assert len(lrs.learning_rate) == 10
    assert my_model._learning_rate == 1e-3
    lrs.plot()
    if plot:
        plt.show()

    # should error w/ invalid args
    with pytest.raises(TypeError):
        lrs = LearningRateScheduler("lala")
    with pytest.raises(TypeError):
        lrs = LearningRateScheduler(lambda x: "lala")


def test_LearningRateAnnealer():
    """Test LearningRateAnnealer."""
    my_model, x, y = get_model_and_data()

    annealer = LearningRateAnnealer(epochs=10, lr_start=0.1, lr_end=0.01)
    my_model.fit(x, y, batch_size=5, epochs=10, callbacks=[annealer])

    expected = [0.091, 0.082, 0.073, 0.064, 0.055,
                0.046, 0.037, 0.028, 0.019, 0.01]
    assert annealer.epochs == list(range(1, 11))
    assert annealer.learning_rate == pytest.approx(expected)
    assert annealer.current_lr == pytest.approx(0.01)
    assert my_model._learning_rate == pytest.approx(0.01)
