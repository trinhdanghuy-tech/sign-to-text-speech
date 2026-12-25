"""Kiểm thử lưu và khôi phục checkpoint."""

import random

import numpy as np
import pytest
import torch
from torch import nn

from sign_to_speech.training.checkpoint import (
    CHECKPOINT_VERSION,
    CheckpointManager,
    atomic_save,
    build_checkpoint,
    capture_rng_state,
    restore_checkpoint,
    restore_rng_state,
)
from sign_to_speech.training.early_stopping import (
    EarlyStopping,
)


@pytest.fixture
def manager(tmp_path):
    return CheckpointManager(
        tmp_path / "checkpoints",
        keep_last_n=2,
    )


@pytest.fixture
def components():

    model = nn.Linear(8, 4)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=2,
        gamma=0.5,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=False,
    )

    stopper = EarlyStopping()

    generator = torch.Generator().manual_seed(42)

    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "early_stopping": stopper,
        "generator": generator,
    }


def create_state(components, epoch=1):

    return build_checkpoint(
        **components,
        epoch=epoch,
        global_step=epoch * 10,
        config={"seed": 42},
        metrics={"loss": 1.5},
        history=[{"epoch": epoch}],
        tokenizer_sha256="test-hash",
    )


def test_directory_creation(manager):
    assert manager.directory.is_dir()


def test_best_path(manager):
    assert manager.best_path.name == "best.pt"


def test_last_path(manager):
    assert manager.last_path.name == "last.pt"


def test_atomic_save(tmp_path):

    path = tmp_path / "test.pt"

    atomic_save(
        {"value": 123},
        path,
    )

    assert path.is_file()

    saved = torch.load(
        path,
        weights_only=True,
    )

    assert saved["value"] == 123
    assert not list(tmp_path.glob("*.tmp"))


def test_checkpoint_structure(components):

    state = create_state(components)

    required_keys = {
        "version",
        "epoch",
        "global_step",
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "early_stopping",
        "config",
        "metrics",
        "history",
        "tokenizer_sha256",
        "rng_state",
        "generator_state",
    }

    assert required_keys.issubset(state)
    assert state["version"] == CHECKPOINT_VERSION


def test_save_best(manager, components):

    state = create_state(components)

    manager.save(
        state,
        is_best=True,
    )

    assert manager.best_path.is_file()
    assert manager.last_path.is_file()


def test_save_without_best(manager, components):

    state = create_state(components)

    manager.save(
        state,
        is_best=False,
    )

    assert not manager.best_path.exists()
    assert manager.last_path.exists()


def test_best_checkpoint_preserved(manager, components):

    manager.save(
        create_state(components, 1),
        is_best=True,
    )

    manager.save(
        create_state(components, 2),
        is_best=False,
    )

    best = manager.load(manager.best_path)
    last = manager.load(manager.last_path)

    assert best["epoch"] == 1
    assert last["epoch"] == 2


def test_checkpoint_retention(manager, components):

    for epoch in range(1, 6):
        manager.save(
            create_state(components, epoch),
        )

    files = sorted(path.name for path in manager.directory.glob("epoch_*.pt"))

    assert files == [
        "epoch_004.pt",
        "epoch_005.pt",
    ]


def test_disable_periodic(manager, components):

    manager.save(
        create_state(components),
        save_periodic=False,
    )

    assert not list(manager.directory.glob("epoch_*.pt"))


def test_load_checkpoint(manager, components):

    state = create_state(components)

    manager.save(state)

    loaded = manager.load(manager.last_path)

    assert loaded["epoch"] == 1
    assert loaded["global_step"] == 10
    assert loaded["tokenizer_sha256"] == "test-hash"


def test_restore_model(manager, components):

    model = components["model"]

    original_weights = model.weight.detach().clone()

    manager.save(create_state(components))

    with torch.no_grad():
        model.weight.zero_()

    state = manager.load(manager.last_path)

    info = restore_checkpoint(
        state=state,
        **components,
        tokenizer_sha256="test-hash",
    )

    torch.testing.assert_close(
        model.weight,
        original_weights,
    )

    assert info["start_epoch"] == 2
    assert info["global_step"] == 10


def test_tokenizer_mismatch(components):

    state = create_state(components)

    with pytest.raises(ValueError):
        restore_checkpoint(
            state=state,
            **components,
            tokenizer_sha256="wrong-hash",
        )


def test_missing_generator(components):

    state = create_state(components)

    components["generator"] = None

    with pytest.raises(ValueError):
        restore_checkpoint(
            state=state,
            **components,
            tokenizer_sha256="test-hash",
        )


def test_rng_restoration():

    original = capture_rng_state()

    try:
        state = capture_rng_state()

        expected_python = random.random()
        expected_numpy = np.random.random()
        expected_torch = torch.rand(10)

        restore_rng_state(state)

        assert random.random() == expected_python
        assert np.random.random() == expected_numpy

        torch.testing.assert_close(
            torch.rand(10),
            expected_torch,
        )

    finally:
        restore_rng_state(original)


def test_missing_checkpoint(tmp_path):

    with pytest.raises(FileNotFoundError):
        CheckpointManager.load(tmp_path / "missing.pt")


def test_invalid_version(tmp_path):

    path = tmp_path / "invalid.pt"

    torch.save(
        {"version": 999},
        path,
    )

    with pytest.raises(ValueError):
        CheckpointManager.load(path)


def test_invalid_format(tmp_path):

    path = tmp_path / "invalid.pt"

    torch.save([1, 2, 3], path)

    with pytest.raises(ValueError):
        CheckpointManager.load(path)


@pytest.mark.parametrize("keep_last_n", [0, -1, True])
def test_invalid_retention(tmp_path, keep_last_n):

    with pytest.raises(ValueError):
        CheckpointManager(
            tmp_path,
            keep_last_n=keep_last_n,
        )


def test_invalid_epoch(manager):

    with pytest.raises(ValueError):
        manager.save({"epoch": 0})
