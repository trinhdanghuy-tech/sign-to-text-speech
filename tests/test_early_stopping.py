"""Kiểm thử cơ chế Early Stopping."""

import pytest

from sign_to_speech.training.early_stopping import EarlyStopping


def test_initial_state():
    stopper = EarlyStopping()

    assert stopper.best_score is None
    assert stopper.best_epoch is None
    assert stopper.counter == 0
    assert not stopper.should_stop


def test_first_score():
    stopper = EarlyStopping()

    assert stopper.update(5.0, 1)
    assert stopper.best_score == 5.0
    assert stopper.best_epoch == 1


def test_improvement():
    stopper = EarlyStopping()

    stopper.update(5.0, 1)
    stopper.update(4.0, 2)

    assert stopper.best_score == 4.0
    assert stopper.best_epoch == 2
    assert stopper.counter == 0


def test_no_improvement():
    stopper = EarlyStopping()

    stopper.update(5.0, 1)
    stopper.update(5.5, 2)

    assert stopper.counter == 1
    assert stopper.best_epoch == 1


def test_patience():
    stopper = EarlyStopping(patience=3)

    stopper.update(5.0, 1)
    stopper.update(5.1, 2)
    stopper.update(5.2, 3)

    assert not stopper.should_stop

    stopper.update(5.3, 4)

    assert stopper.should_stop
    assert stopper.counter == 3


def test_counter_reset():
    stopper = EarlyStopping(patience=3)

    stopper.update(5.0, 1)
    stopper.update(5.1, 2)
    stopper.update(5.2, 3)
    stopper.update(4.5, 4)

    assert stopper.counter == 0
    assert not stopper.should_stop


def test_min_delta():
    stopper = EarlyStopping(min_delta=0.1)

    stopper.update(5.0, 1)

    improved = stopper.update(4.95, 2)

    assert not improved
    assert stopper.counter == 1


def test_max_mode():
    stopper = EarlyStopping(mode="max")

    stopper.update(10.0, 1)
    stopper.update(20.0, 2)

    assert stopper.best_score == 20.0
    assert stopper.best_epoch == 2


def test_disabled():
    stopper = EarlyStopping(
        patience=1,
        enabled=False,
    )

    stopper.update(5.0, 1)
    stopper.update(6.0, 2)

    assert not stopper.should_stop


def test_state_restoration():
    original = EarlyStopping()

    original.update(5.0, 1)
    original.update(6.0, 2)

    restored = EarlyStopping()

    restored.load_state_dict(original.state_dict())

    assert restored.state_dict() == original.state_dict()


def test_incompatible_state():
    original = EarlyStopping(patience=5)
    restored = EarlyStopping(patience=3)

    with pytest.raises(ValueError):
        restored.load_state_dict(original.state_dict())


def test_from_config():
    config = {
        "patience": 5,
        "min_delta": 0.0001,
        "mode": "min",
        "enabled": True,
    }

    stopper = EarlyStopping.from_config(config)

    assert stopper.patience == 5
    assert stopper.mode == "min"
    assert stopper.enabled


@pytest.mark.parametrize("patience", [0, -1, True, 1.5])
def test_invalid_patience(patience):
    with pytest.raises(ValueError):
        EarlyStopping(patience=patience)


@pytest.mark.parametrize(
    "score",
    [float("nan"), float("inf"), float("-inf")],
)
def test_invalid_score(score):
    stopper = EarlyStopping()

    with pytest.raises(ValueError):
        stopper.update(score, 1)


@pytest.mark.parametrize("epoch", [0, -1, True])
def test_invalid_epoch(epoch):
    stopper = EarlyStopping()

    with pytest.raises(ValueError):
        stopper.update(1.0, epoch)


def test_invalid_mode():
    with pytest.raises(ValueError):
        EarlyStopping(mode="invalid")


def test_invalid_min_delta():
    with pytest.raises(ValueError):
        EarlyStopping(min_delta=-0.1)
