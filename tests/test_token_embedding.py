"""Unit tests for token embedding."""

import pytest
import torch

from sign_to_speech.models.layers.token_embedding import TokenEmbedding
from sign_to_speech.utils.config import PROJECT_ROOT, load_yaml


def test_from_config():
    config = load_yaml(PROJECT_ROOT / "configs/model/text_decoder.yaml")

    model = TokenEmbedding.from_config(config)

    assert model.weight.shape == (4096, 256)
    assert model.weight is model.embedding.weight
    assert model.scale == 16
    assert "padding_idx=0" in repr(model)


@pytest.mark.parametrize("scale", [True, False])
def test_embedding(scale):
    model = TokenEmbedding(
        vocab_size=32,
        d_model=16,
        padding_idx=5,
        scale_embedding=scale,
    )

    ids = torch.tensor([[2, 2, 5]])

    assert not model.weight[5].any()

    with torch.no_grad():
        model.weight[5].fill_(100)

    output = model(ids)

    assert output.shape == (1, 3, 16)

    torch.testing.assert_close(
        output[0, 0],
        model.weight[2] * (4 if scale else 1),
    )

    torch.testing.assert_close(
        output[0, 0],
        output[0, 1],
    )

    assert not output[0, 2].any()

    output.sum().backward()

    assert not model.weight.grad[5].any()
    assert model.weight.grad[2].norm() > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": True},
        {"d_model": 1.5},
        {"padding_idx": False},
        {"scale_embedding": 1},
    ],
)
def test_invalid_type(kwargs):
    with pytest.raises(TypeError):
        TokenEmbedding(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 0},
        {"d_model": 0},
        {"padding_idx": -1},
        {"padding_idx": 4096},
    ],
)
def test_invalid_value(kwargs):
    with pytest.raises(ValueError):
        TokenEmbedding(**kwargs)


def test_invalid_input():
    model = TokenEmbedding(32, 16)

    with pytest.raises(ValueError):
        model(torch.tensor([2, 3]))

    with pytest.raises(TypeError):
        model(torch.tensor([[2.0]]))

    with pytest.raises(ValueError):
        model(torch.empty(1, 0, dtype=torch.long))

    with pytest.raises(IndexError):
        model(torch.tensor([[32]]))
