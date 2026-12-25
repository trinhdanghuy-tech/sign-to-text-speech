"""Kiểm thử causal attention mask."""

import pytest
import torch

from sign_to_speech.models.layers.attention_masks import create_causal_mask


@pytest.mark.parametrize("length", [1, 2, 5, 16, 128, 512])
def test_causal_mask_shape(length):
    mask = create_causal_mask(length)

    assert mask.shape == (length, length)
    assert mask.dtype == torch.bool


def test_causal_mask_values():
    mask = create_causal_mask(4)

    expected = torch.tensor(
        [
            [False, True, True, True],
            [False, False, True, True],
            [False, False, False, True],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )

    torch.testing.assert_close(mask, expected)


def test_diagonal_is_visible():
    mask = create_causal_mask(16)

    assert not mask.diagonal().any()


def test_future_tokens_are_masked():
    length = 16

    mask = create_causal_mask(length)

    for position in range(length):
        assert mask[position, position + 1 :].all()


def test_previous_tokens_are_visible():
    length = 16

    mask = create_causal_mask(length)

    for position in range(length):
        assert not mask[position, : position + 1].any()


def test_masked_position_count():
    length = 128

    mask = create_causal_mask(length)

    expected = length * (length - 1) // 2

    assert mask.sum().item() == expected


def test_cpu_device():
    mask = create_causal_mask(
        16,
        device="cpu",
    )

    assert mask.device.type == "cpu"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA không khả dụng",
)
def test_cuda_device():
    mask = create_causal_mask(
        16,
        device="cuda",
    )

    assert mask.is_cuda


@pytest.mark.parametrize("length", [0, -1, -128])
def test_invalid_length(length):
    with pytest.raises(ValueError):
        create_causal_mask(length)


@pytest.mark.parametrize(
    "length",
    [1.5, "128", None, True, False],
)
def test_invalid_length_type(length):
    with pytest.raises(TypeError):
        create_causal_mask(length)
