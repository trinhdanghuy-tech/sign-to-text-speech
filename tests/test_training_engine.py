"""Kiểm thử cơ chế huấn luyện theo epoch."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from sign_to_speech.training.config import (
    load_training_config,
)
from sign_to_speech.training.device import TrainingRuntime
from sign_to_speech.training.engine import train_epoch, validate_epoch


class ToyModel(nn.Module):
    pad_id = 0

    def __init__(self):

        super().__init__()

        self.embedding = nn.Embedding(16, 8)
        self.projection = nn.Linear(8, 16)

    def forward(
        self,
        src_features,
        src_lengths,
        tgt_input_ids,
    ):

        logits = self.projection(self.embedding(tgt_input_ids))

        return SimpleNamespace(logits=logits)


def make_batch(token_ids, labels):

    ids = torch.tensor(
        token_ids,
        dtype=torch.long,
    )

    labels = torch.tensor(
        labels,
        dtype=torch.long,
    )

    batch_size = ids.shape[0]

    return {
        "src_features": torch.zeros(batch_size, 2, 1024),
        "src_lengths": torch.full(
            (batch_size,),
            2,
            dtype=torch.long,
        ),
        "tgt_input_ids": ids,
        "tgt_labels": labels,
        "sample_ids": [str(i) for i in range(batch_size)],
    }


def run_epoch(model, batches, accumulation):

    config = load_training_config()

    config["training"]["gradient_accumulation_steps"] = accumulation

    runtime = TrainingRuntime(
        device=torch.device("cpu"),
        precision="fp32",
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01,
    )

    return train_epoch(
        model=model,
        dataloader=batches,
        optimizer=optimizer,
        scheduler=None,
        scaler=runtime.create_grad_scaler(),
        runtime=runtime,
        config=config,
    )


def test_training_epoch():

    model = ToyModel()

    batch = make_batch(
        [[2, 4, 5]],
        [[4, 5, 3]],
    )

    metrics = run_epoch(
        model,
        [batch, batch],
        accumulation=2,
    )

    assert metrics["samples"] == 2
    assert metrics["batches"] == 2
    assert metrics["tokens"] == 6
    assert metrics["optimizer_steps"] == 1
    assert metrics["loss"] > 0


def test_remaining_accumulation_batch():

    model = ToyModel()

    batch = make_batch(
        [[2, 4, 5]],
        [[4, 5, 3]],
    )

    metrics = run_epoch(
        model,
        [batch, batch, batch],
        accumulation=2,
    )

    assert metrics["optimizer_steps"] == 2
    assert metrics["samples"] == 3


def test_token_weighted_accumulation():

    torch.manual_seed(42)

    model_a = ToyModel()
    model_b = deepcopy(model_a)

    batch_1 = make_batch(
        [[2, 4, 0]],
        [[4, 3, 0]],
    )

    batch_2 = make_batch(
        [[2, 5, 6]],
        [[5, 6, 3]],
    )

    combined = make_batch(
        [
            [2, 4, 0],
            [2, 5, 6],
        ],
        [
            [4, 3, 0],
            [5, 6, 3],
        ],
    )

    stats_a = run_epoch(
        model_a,
        [batch_1, batch_2],
        accumulation=2,
    )

    stats_b = run_epoch(
        model_b,
        [combined],
        accumulation=1,
    )

    assert stats_a["tokens"] == 5
    assert stats_b["tokens"] == 5

    assert stats_a["loss"] == pytest.approx(
        stats_b["loss"],
        abs=1e-6,
    )

    for p_a, p_b in zip(
        model_a.parameters(),
        model_b.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(
            p_a,
            p_b,
            atol=1e-6,
            rtol=1e-5,
        )


def test_empty_epoch():

    with pytest.raises(ValueError):
        run_epoch(
            ToyModel(),
            [],
            accumulation=2,
        )


def test_validation_without_generation():

    model = ToyModel()
    model.max_target_length = 128

    config = load_training_config()

    runtime = TrainingRuntime(
        device=torch.device("cpu"),
        precision="fp32",
    )

    batch = make_batch(
        [[2, 4, 5]],
        [[4, 5, 3]],
    )

    original_parameters = [parameter.detach().clone() for parameter in model.parameters()]

    metrics, predictions = validate_epoch(
        model=model,
        dataloader=[batch],
        tokenizer=Mock(),
        runtime=runtime,
        config=config,
        compute_generation=False,
    )

    assert metrics["samples"] == 1
    assert metrics["batches"] == 1
    assert metrics["tokens"] == 3
    assert metrics["loss"] > 0
    assert predictions == []

    assert not model.training

    for original, current in zip(
        original_parameters,
        model.parameters(),
        strict=True,
    ):
        assert current.grad is None

        torch.testing.assert_close(
            original,
            current,
        )


def test_validation_with_generation():

    model = ToyModel()
    model.max_target_length = 128
    model.eos_id = 3

    config = load_training_config()

    runtime = TrainingRuntime(
        device=torch.device("cpu"),
        precision="fp32",
    )

    batch = make_batch(
        [[2, 4, 5]],
        [[4, 5, 3]],
    )

    batch["translations"] = ["I want to drink some water."]

    tokenizer = Mock()

    tokenizer.decode.return_value = "I want to drink some water."

    generated = torch.tensor(
        [[4, 5, 3]],
        dtype=torch.long,
    )

    with patch(
        "sign_to_speech.training.engine.greedy_decode",
        return_value=generated,
    ) as mock_decode:
        metrics, predictions = validate_epoch(
            model=model,
            dataloader=[batch],
            tokenizer=tokenizer,
            runtime=runtime,
            config=config,
            compute_generation=True,
        )

    mock_decode.assert_called_once()

    assert metrics["bleu_4"] == pytest.approx(100.0)
    assert metrics["rouge_l"] == pytest.approx(100.0)
    assert metrics["exact_match"] == 100.0
    assert metrics["eos_rate"] == 100.0

    assert len(predictions) == 1
    assert predictions[0]["eos"] is True


def test_empty_validation_epoch():

    model = ToyModel()

    config = load_training_config()

    runtime = TrainingRuntime(
        device=torch.device("cpu"),
        precision="fp32",
    )

    with pytest.raises(ValueError):
        validate_epoch(
            model=model,
            dataloader=[],
            tokenizer=Mock(),
            runtime=runtime,
            config=config,
        )


def test_all_padding_training_group():

    model = ToyModel()

    batch = make_batch(
        [[2, 0, 0]],
        [[0, 0, 0]],
    )

    with pytest.raises(ValueError):
        run_epoch(
            model,
            [batch],
            accumulation=1,
        )


def test_validation_target_too_long():

    model = ToyModel()
    model.max_target_length = 2

    config = load_training_config()

    runtime = TrainingRuntime(
        device=torch.device("cpu"),
        precision="fp32",
    )

    batch = make_batch(
        [[2, 4, 5]],
        [[4, 5, 3]],
    )

    with pytest.raises(ValueError):
        validate_epoch(
            model=model,
            dataloader=[batch],
            tokenizer=Mock(),
            runtime=runtime,
            config=config,
        )
