"""Quản lý và kiểm tra cấu hình huấn luyện mô hình."""

import math
from pathlib import Path
from typing import Any

from sign_to_speech.utils.config import PROJECT_ROOT, load_yaml

DEFAULT_TRAINING_CONFIG = PROJECT_ROOT / "configs" / "training" / "sign_to_text.yaml"

REQUIRED_SECTIONS = (
    "experiment",
    "data",
    "model",
    "training",
    "optimizer",
    "scheduler",
    "loss",
    "validation",
    "early_stopping",
    "checkpoint",
    "logging",
)


def _validate_integer(
    name: str,
    value: Any,
    minimum: int = 1,
) -> None:
    """Kiểm tra giá trị số nguyên."""

    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _validate_number(
    name: str,
    value: Any,
    minimum: float = 0.0,
    maximum: float | None = None,
    *,
    strict_minimum: bool = False,
) -> None:
    """Kiểm tra giá trị số thực hữu hạn."""

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")

    if strict_minimum and value <= minimum:
        raise ValueError(f"{name} must be > {minimum}.")

    if not strict_minimum and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}.")


def validate_training_config(
    config: dict[str, Any],
) -> None:
    """Kiểm tra cấu hình trước khi huấn luyện."""

    for section in REQUIRED_SECTIONS:
        if section not in config:
            raise ValueError(f"Missing configuration section: {section}")

        if not isinstance(config[section], dict):
            raise ValueError(f"Configuration section must be a dictionary: {section}")

    experiment = config["experiment"]
    data = config["data"]
    training = config["training"]
    optimizer = config["optimizer"]
    scheduler = config["scheduler"]
    loss = config["loss"]
    validation = config["validation"]
    early_stopping = config["early_stopping"]
    checkpoint = config["checkpoint"]
    logging_config = config["logging"]

    # Cấu hình thí nghiệm
    _validate_integer("seed", experiment["seed"], minimum=0)

    if experiment["device"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("Unsupported training device.")

    # Cấu hình DataLoader
    _validate_integer("batch_size", data["batch_size"])

    _validate_integer(
        "validation_batch_size",
        data["validation_batch_size"],
    )

    _validate_integer(
        "num_workers",
        data["num_workers"],
        minimum=0,
    )

    _validate_integer(
        "prefetch_factor",
        data["prefetch_factor"],
    )

    if data["num_workers"] == 0 and data["persistent_workers"]:
        raise ValueError("persistent_workers requires num_workers > 0.")

    if data["train_split"] != "train":
        raise ValueError("Training split must be train.")

    if data["validation_split"] != "val":
        raise ValueError("Validation split must be val.")

    # Cấu hình huấn luyện
    _validate_integer(
        "max_epochs",
        training["max_epochs"],
    )

    _validate_integer(
        "gradient_accumulation_steps",
        training["gradient_accumulation_steps"],
    )

    _validate_number(
        "gradient_clip_norm",
        training["gradient_clip_norm"],
        strict_minimum=True,
    )

    if training["precision"] not in {
        "auto",
        "fp32",
        "fp16",
        "bf16",
    }:
        raise ValueError("Unsupported training precision.")

    # Optimizer
    if optimizer["name"] != "adamw":
        raise ValueError("Unsupported optimizer.")

    _validate_number(
        "learning_rate",
        optimizer["learning_rate"],
        strict_minimum=True,
    )

    _validate_number(
        "weight_decay",
        optimizer["weight_decay"],
    )

    _validate_number(
        "eps",
        optimizer["eps"],
        strict_minimum=True,
    )

    betas = optimizer["betas"]

    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError("AdamW requires two beta values.")

    for beta in betas:
        _validate_number("beta", beta)

        if beta >= 1.0:
            raise ValueError("AdamW beta must be < 1.0.")

    # Learning rate scheduler
    if scheduler["name"] != "cosine":
        raise ValueError("Unsupported scheduler.")

    _validate_number(
        "warmup_ratio",
        scheduler["warmup_ratio"],
        maximum=1.0,
    )

    _validate_number(
        "min_learning_rate",
        scheduler["min_learning_rate"],
        maximum=optimizer["learning_rate"],
    )

    # Loss function
    if loss["name"] != "cross_entropy":
        raise ValueError("Unsupported loss function.")

    _validate_number(
        "label_smoothing",
        loss["label_smoothing"],
        maximum=1.0,
    )

    # Validation
    _validate_integer(
        "every_n_epochs",
        validation["every_n_epochs"],
    )

    _validate_integer(
        "generation_every_n_epochs",
        validation["generation_every_n_epochs"],
    )

    _validate_integer(
        "max_new_tokens",
        validation["max_new_tokens"],
    )

    if validation["generation_strategy"] != "greedy":
        raise ValueError("Unsupported generation strategy.")

    # Early stopping
    _validate_integer(
        "patience",
        early_stopping["patience"],
    )

    _validate_number(
        "min_delta",
        early_stopping["min_delta"],
    )

    # Checkpoint
    _validate_integer(
        "save_every_n_epochs",
        checkpoint["save_every_n_epochs"],
    )

    _validate_integer(
        "keep_last_n",
        checkpoint["keep_last_n"],
    )

    for section in (early_stopping, checkpoint):
        if section["monitor"] != "val_loss":
            raise ValueError("Unsupported monitoring metric.")

        if section["mode"] != "min":
            raise ValueError("val_loss requires min mode.")

    # Logging
    _validate_integer(
        "log_every_n_steps",
        logging_config["log_every_n_steps"],
    )


def load_training_config(
    config_path: str | Path = DEFAULT_TRAINING_CONFIG,
) -> dict[str, Any]:
    """Đọc và kiểm tra tệp cấu hình YAML."""

    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    config = load_yaml(path)

    validate_training_config(config)

    return config
