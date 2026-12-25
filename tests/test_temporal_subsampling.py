"""Kiểm thử giảm độ dài chuỗi đặc trưng theo thời gian."""

import pytest
import torch

from sign_to_speech.models.layers.temporal_subsampling import TemporalSubsampling


def test_parameter_count():
    model = TemporalSubsampling()

    total = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    assert total == 394752


@pytest.mark.parametrize(
    ("input_length", "expected_length"),
    [
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 1),
        (5, 2),
        (17, 5),
        (34, 9),
        (61, 16),
        (64, 16),
        (65, 17),
        (90, 23),
        (111, 28),
        (128, 32),
        (256, 64),
        (289, 73),
        (337, 85),
        (511, 128),
        (512, 128),
    ],
)
def test_output_lengths(input_length, expected_length):
    model = TemporalSubsampling(
        d_model=16,
        dropout=0.0,
    )

    features = torch.randn(1, input_length, 16)
    lengths = torch.tensor([input_length])

    output, output_lengths, mask = model(
        features,
        lengths,
    )

    assert output.shape == (1, expected_length, 16)
    assert output_lengths.item() == expected_length

    assert mask.shape == (1, expected_length)
    assert mask.dtype == torch.bool
    assert not mask.any()


def test_single_convolution_length():
    model = TemporalSubsampling(
        d_model=16,
        num_layers=1,
    )

    lengths = torch.tensor([1, 2, 3, 4, 5, 512])

    result = model.compute_output_lengths(lengths)

    expected = torch.tensor([1, 1, 2, 2, 3, 256])

    torch.testing.assert_close(result, expected)


def test_mixed_sequence_lengths():
    model = TemporalSubsampling(
        d_model=16,
        dropout=0.0,
    )

    features = torch.randn(8, 512, 16)

    lengths = torch.tensor([34, 512, 61, 512, 45, 104, 81, 59])

    expected = torch.tensor([9, 128, 16, 128, 12, 26, 21, 15])

    output, reduced_lengths, mask = model(
        features,
        lengths,
    )

    assert output.shape == (8, 128, 16)

    torch.testing.assert_close(
        reduced_lengths,
        expected,
    )

    torch.testing.assert_close(
        (~mask).sum(dim=1),
        expected,
    )


def test_padding_values_are_zero():
    model = TemporalSubsampling(
        d_model=16,
        dropout=0.0,
    )

    features = torch.randn(3, 64, 16)
    lengths = torch.tensor([17, 33, 64])

    output, _, mask = model(features, lengths)

    assert torch.count_nonzero(output[mask]) == 0


@pytest.mark.parametrize("length", [1, 2, 5, 6, 17, 30])
def test_padding_invariance(length):
    model = TemporalSubsampling(
        d_model=16,
        dropout=0.0,
    )

    model.eval()

    features = torch.randn(2, 32, 16)

    with torch.no_grad():
        single, single_lengths, _ = model(
            features[:1, :length],
            torch.tensor([length]),
        )

        batch, batch_lengths, _ = model(
            features,
            torch.tensor([length, 32]),
        )

    valid_length = single_lengths.item()

    assert batch_lengths[0].item() == valid_length

    torch.testing.assert_close(
        single[0],
        batch[0, :valid_length],
        atol=1e-5,
        rtol=1e-4,
    )


def test_backward():
    model = TemporalSubsampling(
        d_model=16,
        dropout=0.0,
    )

    features = torch.randn(
        2,
        64,
        16,
        requires_grad=True,
    )

    lengths = torch.tensor([32, 64])

    output, _, _ = model(features, lengths)

    loss = output.square().mean()
    loss.backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()

    for convolution in model.convolutions:
        gradient = convolution.weight.grad

        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.norm().item() > 0


def test_padding_gradient():
    model = TemporalSubsampling(
        d_model=16,
        dropout=0.0,
    )

    features = torch.randn(
        2,
        64,
        16,
        requires_grad=True,
    )

    lengths = torch.tensor([21, 64])

    output, _, _ = model(features, lengths)

    output.square().mean().backward()

    assert features.grad is not None
    assert torch.count_nonzero(features.grad[0, 21:]) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d_model": 0},
        {"num_layers": 0},
        {"kernel_size": 0},
        {"stride": 0},
        {"padding": -1},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"activation": "invalid"},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        TemporalSubsampling(**kwargs)


def test_invalid_input_rank():
    model = TemporalSubsampling()

    with pytest.raises(ValueError):
        model(
            torch.randn(10, 256),
            torch.tensor([10]),
        )


def test_invalid_feature_dimension():
    model = TemporalSubsampling()

    with pytest.raises(ValueError):
        model(
            torch.randn(2, 10, 128),
            torch.tensor([10, 10]),
        )


def test_invalid_length_rank():
    model = TemporalSubsampling()

    with pytest.raises(ValueError):
        model(
            torch.randn(2, 10, 256),
            torch.tensor([[10], [10]]),
        )


def test_invalid_length_batch():
    model = TemporalSubsampling()

    with pytest.raises(ValueError):
        model(
            torch.randn(2, 10, 256),
            torch.tensor([10]),
        )


def test_invalid_length_dtype():
    model = TemporalSubsampling()

    with pytest.raises(TypeError):
        model(
            torch.randn(2, 10, 256),
            torch.tensor([10.0, 10.0]),
        )


def test_sequence_too_short():
    model = TemporalSubsampling(
        d_model=16,
        kernel_size=5,
        padding=0,
    )

    features = torch.randn(2, 16, 16)
    lengths = torch.tensor([1, 16])

    with pytest.raises(ValueError):
        model(features, lengths)
