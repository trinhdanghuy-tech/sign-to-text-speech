"""Kiểm thử Device, AMP, Optimizer và Scheduler."""

import pytest
import torch
from torch import nn

from sign_to_speech.training.config import (
    load_training_config,
)
from sign_to_speech.training.device import (
    resolve_device,
    resolve_runtime,
)
from sign_to_speech.training.optimization import (
    build_optimizer,
    build_scheduler,
    calculate_training_steps,
)


@pytest.fixture
def config():
    return load_training_config()


@pytest.fixture
def model():
    return nn.Sequential(
        nn.Linear(16, 32),
        nn.LayerNorm(32),
        nn.Linear(32, 8),
    )


def test_cpu_device():
    assert resolve_device("cpu").type == "cpu"


def test_auto_device():
    expected = "cuda" if torch.cuda.is_available() else "cpu"

    assert resolve_device("auto").type == expected


def test_invalid_device():
    with pytest.raises(ValueError):
        resolve_device("invalid")


def test_cuda_unavailable(monkeypatch):

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError):
        resolve_device("cuda")


def test_cpu_runtime(config):

    config["experiment"]["device"] = "cpu"

    runtime = resolve_runtime(config)

    assert runtime.precision == "fp32"
    assert not runtime.mixed_precision
    assert not runtime.scaler_enabled
    assert runtime.amp_dtype is None


def test_disabled_amp(config):

    config["training"]["mixed_precision"] = False

    runtime = resolve_runtime(config)

    assert runtime.precision == "fp32"


def test_cpu_autocast(config):

    config["experiment"]["device"] = "cpu"

    runtime = resolve_runtime(config)

    with runtime.autocast():
        x = torch.ones(2, 4)
        y = x @ x.T

    assert y.dtype == torch.float32


def test_invalid_cpu_precision(config):

    config["experiment"]["device"] = "cpu"
    config["training"]["precision"] = "fp16"

    with pytest.raises(ValueError):
        resolve_runtime(config)


def test_training_steps():

    steps = calculate_training_steps(
        num_batches=948,
        accumulation_steps=2,
        max_epochs=30,
        warmup_ratio=0.1,
    )

    assert steps.optimizer_steps_per_epoch == 474
    assert steps.total_steps == 14220
    assert steps.warmup_steps == 1422


def test_remaining_accumulation_steps():

    steps = calculate_training_steps(
        num_batches=5,
        accumulation_steps=2,
        max_epochs=1,
        warmup_ratio=0.0,
    )

    assert steps.optimizer_steps_per_epoch == 3


@pytest.mark.parametrize(
    "num_batches,accumulation,epochs,ratio",
    [
        (0, 2, 30, 0.1),
        (948, 0, 30, 0.1),
        (948, 2, 0, 0.1),
        (948, 2, 30, -0.1),
        (948, 2, 30, 1.5),
    ],
)
def test_invalid_training_steps(
    num_batches,
    accumulation,
    epochs,
    ratio,
):

    with pytest.raises(ValueError):
        calculate_training_steps(
            num_batches,
            accumulation,
            epochs,
            ratio,
        )


def test_optimizer_type(model, config):

    optimizer = build_optimizer(
        model,
        config["optimizer"],
    )

    assert isinstance(
        optimizer,
        torch.optim.AdamW,
    )


def test_optimizer_parameter_groups(model, config):

    optimizer = build_optimizer(
        model,
        config["optimizer"],
    )

    assert len(optimizer.param_groups) == 2

    assert optimizer.param_groups[0]["weight_decay"] == 0.01
    assert optimizer.param_groups[1]["weight_decay"] == 0.0

    for parameter in optimizer.param_groups[0]["params"]:
        assert parameter.ndim >= 2

    for parameter in optimizer.param_groups[1]["params"]:
        assert parameter.ndim < 2


def test_frozen_parameters(model, config):

    model[0].weight.requires_grad_(False)

    optimizer = build_optimizer(
        model,
        config["optimizer"],
    )

    optimizer_ids = {
        id(parameter) for group in optimizer.param_groups for parameter in group["params"]
    }

    assert id(model[0].weight) not in optimizer_ids


def test_no_duplicate_parameters(model, config):

    optimizer = build_optimizer(
        model,
        config["optimizer"],
    )

    ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]

    assert len(ids) == len(set(ids))


def test_all_parameters_frozen(model, config):

    model.requires_grad_(False)

    with pytest.raises(ValueError):
        build_optimizer(
            model,
            config["optimizer"],
        )


def test_optimizer_weight_update(model, config):

    optimizer = build_optimizer(
        model,
        config["optimizer"],
    )

    original = model[0].weight.detach().clone()

    x = torch.randn(4, 16)

    loss = model(x).square().mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert not torch.equal(
        original,
        model[0].weight,
    )


def test_warmup_cosine_scheduler(model):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.1,
    )

    scheduler = build_scheduler(
        optimizer,
        total_steps=5,
        warmup_steps=2,
        min_learning_rate=0.01,
    )

    learning_rates = []

    for _ in range(5):
        learning_rates.append(optimizer.param_groups[0]["lr"])

        optimizer.step()
        scheduler.step()

    assert learning_rates == pytest.approx([0.05, 0.1, 0.0775, 0.0325, 0.01])


def test_cosine_without_warmup(model):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.1,
    )

    scheduler = build_scheduler(
        optimizer,
        total_steps=3,
        warmup_steps=0,
        min_learning_rate=0.01,
    )

    learning_rates = []

    for _ in range(3):
        learning_rates.append(optimizer.param_groups[0]["lr"])

        optimizer.step()
        scheduler.step()

    assert learning_rates == pytest.approx([0.1, 0.055, 0.01])


@pytest.mark.parametrize(
    "total_steps,warmup_steps,min_lr",
    [
        (0, 0, 0.01),
        (10, -1, 0.01),
        (10, 11, 0.01),
        (10, 2, -0.01),
        (10, 2, 0.2),
    ],
)
def test_invalid_scheduler(
    model,
    total_steps,
    warmup_steps,
    min_lr,
):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.1,
    )

    with pytest.raises(ValueError):
        build_scheduler(
            optimizer,
            total_steps,
            warmup_steps,
            min_lr,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_runtime(config, model):

    config["experiment"]["device"] = "cuda"

    runtime = resolve_runtime(config)

    model = model.to(runtime.device)

    x = torch.randn(
        4,
        16,
        device=runtime.device,
    )

    with runtime.autocast():
        output = model(x)
        loss = output.float().square().mean()

    assert output.dtype == runtime.amp_dtype

    scaler = runtime.create_grad_scaler()

    scaler.scale(loss).backward()

    assert output.is_cuda
    assert torch.isfinite(output).all()
    assert model[0].weight.grad is not None
