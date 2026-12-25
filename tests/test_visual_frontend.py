"""Kiểm thử tích hợp khối xử lý đặc trưng thị giác."""

import pytest
import torch

from sign_to_speech.models.layers.visual_frontend import VisualFrontend
from sign_to_speech.utils.config import PROJECT_ROOT, load_yaml


@pytest.fixture
def encoder_config():
    return load_yaml(PROJECT_ROOT / "configs" / "model" / "encoder.yaml")


@pytest.fixture
def frontend(encoder_config):
    model = VisualFrontend(encoder_config)
    model.eval()

    return model


def test_configuration(frontend):
    assert frontend.input_dim == 1024
    assert frontend.d_model == 256


def test_parameter_count(frontend):
    total = sum(parameter.numel() for parameter in frontend.parameters() if parameter.requires_grad)

    assert total == 657664


@pytest.mark.parametrize(
    ("input_length", "expected_length"),
    [
        (1, 1),
        (17, 5),
        (34, 9),
        (90, 23),
        (128, 32),
        (337, 85),
        (512, 128),
    ],
)
def test_frontend_output_shape(
    frontend,
    input_length,
    expected_length,
):
    features = torch.randn(2, input_length, 1024)

    lengths = torch.tensor([input_length, input_length])

    with torch.no_grad():
        output, reduced_lengths, mask = frontend(
            features,
            lengths,
        )

    assert output.shape == (2, expected_length, 256)
    assert reduced_lengths.tolist() == [expected_length] * 2
    assert mask.shape == (2, expected_length)

    assert output.dtype == torch.float32
    assert reduced_lengths.dtype == torch.long
    assert mask.dtype == torch.bool

    assert torch.isfinite(output).all()
    assert not mask.any()


def test_real_batch_lengths(frontend):
    features = torch.randn(8, 512, 1024)

    lengths = torch.tensor([34, 512, 61, 512, 45, 104, 81, 59])

    expected = torch.tensor([9, 128, 16, 128, 12, 26, 21, 15])

    with torch.no_grad():
        output, reduced_lengths, mask = frontend(
            features,
            lengths,
        )

    assert output.shape == (8, 128, 256)

    torch.testing.assert_close(
        reduced_lengths,
        expected,
    )

    torch.testing.assert_close(
        (~mask).sum(dim=1),
        expected,
    )

    assert torch.count_nonzero(output[mask]) == 0


def test_padding_invariance(frontend):
    features = torch.randn(2, 128, 1024)

    lengths = torch.tensor([34, 128])

    with torch.no_grad():
        single, single_lengths, _ = frontend(
            features[:1, :34],
            torch.tensor([34]),
        )

        batch, batch_lengths, _ = frontend(
            features,
            lengths,
        )

    assert single_lengths.item() == 9
    assert batch_lengths[0].item() == 9

    torch.testing.assert_close(
        single[0],
        batch[0, :9],
        atol=1e-5,
        rtol=1e-4,
    )


def test_padding_content_does_not_affect_output(frontend):
    features = torch.randn(2, 128, 1024)

    lengths = torch.tensor([34, 128])

    modified = features.clone()

    modified[0, 34:] = 1000.0

    with torch.no_grad():
        first, _, _ = frontend(features, lengths)
        second, _, _ = frontend(modified, lengths)

    torch.testing.assert_close(
        first,
        second,
        atol=1e-5,
        rtol=1e-4,
    )


def test_backward(frontend):
    frontend.train()

    features = torch.randn(
        2,
        64,
        1024,
        requires_grad=True,
    )

    lengths = torch.tensor([34, 64])

    output, _, mask = frontend(features, lengths)

    loss = output[~mask].square().mean()

    loss.backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()

    assert torch.count_nonzero(features.grad[0, 34:]) == 0

    for name, parameter in frontend.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name


def test_evaluation_deterministic(frontend):
    features = torch.randn(2, 64, 1024)
    lengths = torch.tensor([32, 64])

    with torch.no_grad():
        first, _, _ = frontend(features, lengths)
        second, _, _ = frontend(features, lengths)

    torch.testing.assert_close(first, second)


def test_state_dict_roundtrip(frontend, encoder_config):
    restored = VisualFrontend(encoder_config)

    restored.load_state_dict(frontend.state_dict())
    restored.eval()

    features = torch.randn(2, 64, 1024)
    lengths = torch.tensor([34, 64])

    with torch.no_grad():
        first, _, _ = frontend(features, lengths)
        second, _, _ = restored(features, lengths)

    torch.testing.assert_close(first, second)


def test_invalid_input_rank(frontend):
    with pytest.raises(ValueError):
        frontend(
            torch.randn(64, 1024),
            torch.tensor([64]),
        )


def test_invalid_positional_encoding(encoder_config):
    encoder_config["positional_encoding"]["type"] = "invalid"

    with pytest.raises(ValueError):
        VisualFrontend(encoder_config)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA không khả dụng",
)
def test_cuda_forward_backward(frontend):
    model = frontend.to("cuda")
    model.train()

    features = torch.randn(
        2,
        128,
        1024,
        device="cuda",
    )

    lengths = torch.tensor(
        [34, 128],
        device="cuda",
    )

    output, reduced_lengths, mask = model(
        features,
        lengths,
    )

    assert output.is_cuda
    assert reduced_lengths.is_cuda
    assert mask.is_cuda

    assert output.shape == (2, 32, 256)
    assert reduced_lengths.tolist() == [9, 32]

    loss = output[~mask].square().mean()

    loss.backward()

    gradient = model.feature_projection.projection.weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
