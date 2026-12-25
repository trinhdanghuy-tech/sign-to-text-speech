"""Kiểm thử cấu hình huấn luyện."""

import pytest

from sign_to_speech.training.config import (
    REQUIRED_SECTIONS,
    load_training_config,
    validate_training_config,
)


@pytest.fixture
def config():
    return load_training_config()


def test_load_training_config(config):
    assert isinstance(config, dict)


def test_required_sections(config):
    assert all(section in config for section in REQUIRED_SECTIONS)


def test_valid_configuration(config):
    validate_training_config(config)


@pytest.mark.parametrize("section", REQUIRED_SECTIONS)
def test_missing_section(config, section):
    del config[section]

    with pytest.raises(ValueError):
        validate_training_config(config)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("experiment", "seed", -1),
        ("experiment", "device", "invalid"),
        ("data", "batch_size", 0),
        ("data", "batch_size", True),
        ("data", "validation_batch_size", -1),
        ("data", "num_workers", -1),
        ("data", "prefetch_factor", 0),
        ("data", "train_split", "test"),
        ("data", "validation_split", "test"),
        ("training", "max_epochs", 0),
        ("training", "gradient_accumulation_steps", 0),
        ("training", "gradient_clip_norm", -1),
        ("training", "precision", "invalid"),
        ("optimizer", "name", "invalid"),
        ("optimizer", "learning_rate", -0.001),
        ("optimizer", "learning_rate", float("nan")),
        ("optimizer", "learning_rate", float("inf")),
        ("optimizer", "weight_decay", -1),
        ("optimizer", "eps", 0),
        ("optimizer", "betas", [0.9]),
        ("optimizer", "betas", [0.9, 1.0]),
        ("scheduler", "name", "invalid"),
        ("scheduler", "warmup_ratio", 1.5),
        ("scheduler", "warmup_ratio", -0.1),
        ("scheduler", "min_learning_rate", 1.0),
        ("loss", "name", "invalid"),
        ("loss", "label_smoothing", -0.1),
        ("loss", "label_smoothing", 1.5),
        ("validation", "every_n_epochs", 0),
        ("validation", "generation_every_n_epochs", 0),
        ("validation", "max_new_tokens", 0),
        ("validation", "generation_strategy", "invalid"),
        ("early_stopping", "patience", 0),
        ("early_stopping", "min_delta", -1),
        ("early_stopping", "mode", "max"),
        ("checkpoint", "keep_last_n", 0),
        ("checkpoint", "save_every_n_epochs", 0),
        ("checkpoint", "monitor", "invalid"),
        ("logging", "log_every_n_steps", 0),
    ],
)
def test_invalid_configuration(
    config,
    section,
    key,
    value,
):
    config[section][key] = value

    with pytest.raises(ValueError):
        validate_training_config(config)


def test_invalid_section_type(config):
    config["training"] = []

    with pytest.raises(ValueError):
        validate_training_config(config)


def test_invalid_persistent_workers(config):
    config["data"]["num_workers"] = 0
    config["data"]["persistent_workers"] = True

    with pytest.raises(ValueError):
        validate_training_config(config)


def test_zero_workers(config):
    config["data"]["num_workers"] = 0
    config["data"]["persistent_workers"] = False

    validate_training_config(config)


def test_effective_batch_size(config):
    effective_batch_size = (
        config["data"]["batch_size"] * config["training"]["gradient_accumulation_steps"]
    )

    assert effective_batch_size == 64


def test_load_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_training_config(tmp_path / "missing.yaml")
