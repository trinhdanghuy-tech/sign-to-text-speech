"""Kiểm thử lớp chiếu đặc trưng I3D."""

import pytest
import torch
from torch import nn

from sign_to_speech.models.layers.feature_projection import FeatureProjection


def test_default_configuration():
    model = FeatureProjection()

    assert model.input_dim == 1024
    assert model.d_model == 256

    assert isinstance(model.projection, nn.Linear)
    assert isinstance(model.norm, nn.LayerNorm)
    assert isinstance(model.dropout, nn.Dropout)


def test_parameter_count():
    model = FeatureProjection()

    total = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    assert total == 262912


@pytest.mark.parametrize(
    ("batch_size", "sequence_length"),
    [
        (1, 1),
        (2, 17),
        (4, 90),
        (2, 512),
    ],
)
def test_output_shape(batch_size, sequence_length):
    model = FeatureProjection()

    features = torch.randn(
        batch_size,
        sequence_length,
        1024,
    )

    output = model(features)

    assert output.shape == (
        batch_size,
        sequence_length,
        256,
    )

    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()


def test_custom_dimensions():
    model = FeatureProjection(
        input_dim=128,
        d_model=64,
        dropout=0.0,
    )

    features = torch.randn(2, 20, 128)

    output = model(features)

    assert output.shape == (2, 20, 64)


def test_padding_mask():
    model = FeatureProjection(dropout=0.0)

    features = torch.randn(2, 10, 1024)

    mask = torch.zeros(2, 10, dtype=torch.bool)

    mask[0, 6:] = True
    mask[1, 8:] = True

    output = model(features, mask)

    assert torch.count_nonzero(output[mask]) == 0
    assert torch.count_nonzero(output[~mask]) > 0


def test_padding_gradient():
    model = FeatureProjection(dropout=0.0)

    features = torch.randn(
        2,
        10,
        1024,
        requires_grad=True,
    )

    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[0, 5:] = True

    output = model(features, mask)

    loss = output[..., 0].sum()
    loss.backward()

    assert features.grad is not None
    assert torch.count_nonzero(features.grad[mask]) == 0
    assert torch.count_nonzero(features.grad[~mask]) > 0


def test_backward():
    model = FeatureProjection()

    features = torch.randn(2, 16, 1024)

    output = model(features)

    loss = output[..., 0].mean()
    loss.backward()

    gradient = model.projection.weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.norm().item() > 0


def test_evaluation_deterministic():
    model = FeatureProjection(dropout=0.5)
    model.eval()

    features = torch.randn(2, 16, 1024)

    with torch.no_grad():
        first = model(features)
        second = model(features)

    torch.testing.assert_close(first, second)


def test_disable_bias_and_normalization():
    model = FeatureProjection(
        bias=False,
        layer_norm=False,
        dropout=0.0,
    )

    assert model.projection.bias is None

    features = torch.randn(2, 10, 1024)

    output = model(features)

    torch.testing.assert_close(
        output,
        model.projection(features),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dim": 0},
        {"input_dim": -1},
        {"d_model": 0},
        {"d_model": -1},
        {"dropout": -0.1},
        {"dropout": 1.0},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        FeatureProjection(**kwargs)


def test_invalid_input_rank():
    model = FeatureProjection()

    with pytest.raises(ValueError):
        model(torch.randn(10, 1024))


def test_invalid_feature_dimension():
    model = FeatureProjection()

    with pytest.raises(ValueError):
        model(torch.randn(2, 10, 512))


def test_invalid_mask_shape():
    model = FeatureProjection()

    features = torch.randn(2, 10, 1024)
    mask = torch.zeros(2, 9, dtype=torch.bool)

    with pytest.raises(ValueError):
        model(features, mask)


def test_invalid_mask_dtype():
    model = FeatureProjection()

    features = torch.randn(2, 10, 1024)
    mask = torch.zeros(2, 10, dtype=torch.float32)

    with pytest.raises(TypeError):
        model(features, mask)
