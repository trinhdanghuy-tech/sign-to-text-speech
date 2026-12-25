"""Optimizer và Learning Rate Scheduler."""

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


@dataclass(frozen=True)
class TrainingSteps:
    """Số bước cập nhật optimizer dự kiến."""

    batches_per_epoch: int
    optimizer_steps_per_epoch: int
    total_steps: int
    warmup_steps: int


def calculate_training_steps(
    num_batches: int,
    accumulation_steps: int,
    max_epochs: int,
    warmup_ratio: float,
) -> TrainingSteps:
    """Tính số bước cập nhật dựa trên DataLoader."""

    if (
        min(
            num_batches,
            accumulation_steps,
            max_epochs,
        )
        <= 0
    ):
        raise ValueError("Training step values must be positive.")

    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError("Invalid warmup ratio.")

    optimizer_steps = math.ceil(num_batches / accumulation_steps)

    total_steps = optimizer_steps * max_epochs

    warmup_steps = int(total_steps * warmup_ratio)

    return TrainingSteps(
        batches_per_epoch=num_batches,
        optimizer_steps_per_epoch=optimizer_steps,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
    )


def build_optimizer(
    model: nn.Module,
    config: dict[str, Any],
) -> AdamW:
    """Khởi tạo AdamW với các nhóm tham số."""

    if config["name"] != "adamw":
        raise ValueError("Unsupported optimizer.")

    decay_parameters = []
    no_decay_parameters = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if parameter.ndim < 2 or name.endswith(".bias"):
            no_decay_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)

    parameter_groups = []

    if decay_parameters:
        parameter_groups.append(
            {
                "params": decay_parameters,
                "weight_decay": config["weight_decay"],
            }
        )

    if no_decay_parameters:
        parameter_groups.append(
            {
                "params": no_decay_parameters,
                "weight_decay": 0.0,
            }
        )

    if not parameter_groups:
        raise ValueError("Model has no trainable parameters.")

    return AdamW(
        parameter_groups,
        lr=config["learning_rate"],
        betas=tuple(config["betas"]),
        eps=config["eps"],
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_learning_rate: float,
) -> LambdaLR:
    """Linear warmup kết hợp cosine decay."""

    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")

    if not 0 <= warmup_steps <= total_steps:
        raise ValueError("Invalid warmup steps.")

    def create_lr_lambda(base_lr: float):

        if base_lr <= 0:
            raise ValueError("Base learning rate must be positive.")

        if not 0 <= min_learning_rate <= base_lr:
            raise ValueError("Invalid minimum learning rate.")

        min_ratio = min_learning_rate / base_lr

        def lr_lambda(step: int) -> float:

            step = min(
                max(step, 0),
                total_steps - 1,
            )

            # Linear warmup
            if warmup_steps > 0 and step < warmup_steps:
                return (step + 1) / warmup_steps

            # Cosine decay
            if warmup_steps == 0:
                progress = step / max(
                    total_steps - 1,
                    1,
                )
            else:
                progress = (step - warmup_steps + 1) / max(
                    total_steps - warmup_steps,
                    1,
                )

            progress = min(
                max(progress, 0.0),
                1.0,
            )

            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

            return min_ratio + (1.0 - min_ratio) * cosine

        return lr_lambda

    lr_functions = [create_lr_lambda(group["lr"]) for group in optimizer.param_groups]

    return LambdaLR(
        optimizer,
        lr_lambda=lr_functions,
    )
