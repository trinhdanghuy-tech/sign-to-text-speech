"""Kiểm thử mã hóa vị trí hình sin và cos."""

import pytest
import torch

from sign_to_speech.models.layers.positional_encoding import (
    SinusoidalPositionalEncoding,
)


def test_no_trainable_parameters():
    model = SinusoidalPositionalEncoding()

    assert sum(p.numel() for p in model.parameters()) == 0
    assert len(list(model.buffers())) > 0


@pytest.mark.parametrize("d_model", [1, 15, 16, 63, 64, 256])
def test_output_shape(d_model):
    model = SinusoidalPositionalEncoding(
        d_model=d_model,
        max_length=128,
        dropout=0.0,
    )

    features = torch.zeros(2, 64, d_model)

    output = model(features)

    assert output.shape == features.shape
    assert output.dtype == features.dtype
    assert torch.isfinite(output).all()


def test_first_position():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        dropout=0.0,
    )

    features = torch.zeros(1, 10, 16)

    output = model(features)

    torch.testing.assert_close(
        output[0, 0, 0::2],
        torch.zeros(8),
    )

    torch.testing.assert_close(
        output[0, 0, 1::2],
        torch.ones(8),
    )


def test_different_positions():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        dropout=0.0,
    )

    output = model(torch.zeros(1, 10, 16))

    assert not torch.allclose(
        output[0, 0],
        output[0, 1],
    )


def test_identical_encoding_across_batch():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        dropout=0.0,
    )

    output = model(torch.zeros(3, 10, 16))

    torch.testing.assert_close(output[0], output[1])
    torch.testing.assert_close(output[1], output[2])


def test_additive_encoding():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        dropout=0.0,
    )

    features = torch.randn(2, 10, 16)

    encoding = model(torch.zeros_like(features))

    output = model(features)

    torch.testing.assert_close(
        output,
        features + encoding,
    )


def test_padding_mask():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        dropout=0.0,
    )

    features = torch.randn(2, 20, 16)

    mask = torch.zeros(2, 20, dtype=torch.bool)
    mask[0, 8:] = True

    output = model(features, mask)

    assert torch.count_nonzero(output[mask]) == 0


def test_maximum_length():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        max_length=128,
    )

    output = model(torch.randn(2, 128, 16))

    assert output.shape == (2, 128, 16)


def test_exceeding_maximum_length():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        max_length=128,
    )

    with pytest.raises(ValueError):
        model(torch.randn(2, 129, 16))


def test_backward():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        dropout=0.0,
    )

    features = torch.randn(
        2,
        10,
        16,
        requires_grad=True,
    )

    output = model(features)

    output.sum().backward()

    assert features.grad is not None

    torch.testing.assert_close(
        features.grad,
        torch.ones_like(features),
    )


def test_evaluation_deterministic():
    model = SinusoidalPositionalEncoding(
        d_model=16,
        dropout=0.5,
    )

    model.eval()

    features = torch.randn(2, 20, 16)

    with torch.no_grad():
        first = model(features)
        second = model(features)

    torch.testing.assert_close(first, second)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d_model": 0},
        {"max_length": 0},
        {"dropout": -0.1},
        {"dropout": 1.0},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SinusoidalPositionalEncoding(**kwargs)


def test_invalid_input_rank():
    model = SinusoidalPositionalEncoding()

    with pytest.raises(ValueError):
        model(torch.randn(10, 256))


def test_invalid_feature_dimension():
    model = SinusoidalPositionalEncoding()

    with pytest.raises(ValueError):
        model(torch.randn(2, 10, 128))


def test_invalid_mask_shape():
    model = SinusoidalPositionalEncoding()

    with pytest.raises(ValueError):
        model(
            torch.randn(2, 10, 256),
            torch.zeros(2, 9, dtype=torch.bool),
        )


def test_invalid_mask_dtype():
    model = SinusoidalPositionalEncoding()

    with pytest.raises(TypeError):
        model(
            torch.randn(2, 10, 256),
            torch.zeros(2, 10),
        )
