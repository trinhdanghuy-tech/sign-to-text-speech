"""Kiểm thử Transformer Encoder cho ngôn ngữ ký hiệu."""

import pytest
import torch
from torch import nn

from sign_to_speech.models.encoders.sign_encoder import SignEncoder
from sign_to_speech.utils.config import PROJECT_ROOT, load_yaml


@pytest.fixture
def encoder_config():
    return load_yaml(PROJECT_ROOT / "configs" / "model" / "encoder.yaml")


@pytest.fixture
def encoder(encoder_config):
    model = SignEncoder(encoder_config)
    model.eval()

    return model


@pytest.fixture
def strict_fp32():
    """Kiểm soát sai số số học và khôi phục cấu hình sau test."""

    previous_cudnn = torch.backends.cudnn.allow_tf32
    previous_matmul = torch.backends.cuda.matmul.allow_tf32

    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

        yield

    finally:
        torch.backends.cudnn.allow_tf32 = previous_cudnn
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul


def test_encoder_configuration(encoder):
    assert encoder.input_dim == 1024
    assert encoder.d_model == 256
    assert encoder.num_layers == 4
    assert encoder.nhead == 4


def test_encoder_architecture(encoder):
    assert isinstance(
        encoder.transformer,
        nn.TransformerEncoder,
    )

    assert len(encoder.transformer.layers) == 4

    assert isinstance(
        encoder.transformer.norm,
        nn.LayerNorm,
    )


def test_parameter_count(encoder):
    assert encoder.count_parameters() == 3817216

    assert encoder.count_parameters(trainable_only=False) == 3817216


def test_frozen_parameter_count(encoder):
    for parameter in encoder.frontend.parameters():
        parameter.requires_grad = False

    assert encoder.count_parameters() == 3159552

    assert encoder.count_parameters(trainable_only=False) == 3817216


def test_independent_attention_weights(encoder):
    layers = encoder.transformer.layers

    for index in range(len(layers) - 1):
        first = layers[index].self_attn.in_proj_weight

        second = layers[index + 1].self_attn.in_proj_weight

        assert not torch.equal(first, second)

        assert first.data_ptr() != second.data_ptr()


def test_independent_feedforward_weights(encoder):
    layers = encoder.transformer.layers

    for index in range(len(layers) - 1):
        first = layers[index].linear1.weight

        second = layers[index + 1].linear1.weight

        assert not torch.equal(first, second)


@pytest.mark.parametrize(
    ("input_length", "expected_length"),
    [
        (1, 1),
        (2, 1),
        (5, 2),
        (17, 5),
        (34, 9),
        (65, 17),
        (128, 32),
        (337, 85),
        (511, 128),
        (512, 128),
    ],
)
def test_encoder_output_shape(
    encoder,
    input_length,
    expected_length,
):
    features = torch.randn(
        2,
        input_length,
        1024,
    )

    lengths = torch.tensor([input_length, input_length])

    with torch.no_grad():
        memory, memory_lengths, mask = encoder(
            features,
            lengths,
        )

    assert memory.shape == (
        2,
        expected_length,
        256,
    )

    assert memory_lengths.tolist() == [
        expected_length,
        expected_length,
    ]

    assert mask.shape == (
        2,
        expected_length,
    )

    assert memory.dtype == torch.float32
    assert memory_lengths.dtype == torch.long
    assert mask.dtype == torch.bool

    assert torch.isfinite(memory).all()
    assert not mask.any()


def test_mixed_sequence_lengths(encoder):
    features = torch.randn(8, 512, 1024)

    lengths = torch.tensor([34, 512, 61, 512, 45, 104, 81, 59])

    expected = torch.tensor([9, 128, 16, 128, 12, 26, 21, 15])

    with torch.no_grad():
        memory, memory_lengths, mask = encoder(
            features,
            lengths,
        )

    assert memory.shape == (8, 128, 256)

    torch.testing.assert_close(
        memory_lengths,
        expected,
    )

    torch.testing.assert_close(
        (~mask).sum(dim=1),
        expected,
    )


def test_padding_output_is_zero(encoder):
    features = torch.randn(3, 128, 1024)

    lengths = torch.tensor([17, 65, 128])

    with torch.no_grad():
        memory, _, mask = encoder(
            features,
            lengths,
        )

    assert torch.count_nonzero(memory[mask]) == 0

    assert torch.count_nonzero(memory[~mask]) > 0


@pytest.mark.parametrize("length", [1, 5, 17, 34, 65])
def test_padding_invariance(encoder, length):
    features = torch.randn(2, 128, 1024)

    with torch.no_grad():
        standalone, single_lengths, _ = encoder(
            features[:1, :length],
            torch.tensor([length]),
        )

        batched, batch_lengths, _ = encoder(
            features,
            torch.tensor([length, 128]),
        )

    valid_length = single_lengths.item()

    assert batch_lengths[0].item() == valid_length

    torch.testing.assert_close(
        standalone[0],
        batched[0, :valid_length],
        atol=1e-4,
        rtol=1e-4,
    )


def test_padding_content_isolation(encoder):
    features = torch.randn(2, 128, 1024)

    lengths = torch.tensor([34, 128])

    modified = features.clone()

    modified[0, 34:] = 1000.0

    with torch.no_grad():
        original, _, _ = encoder(
            features,
            lengths,
        )

        changed, _, _ = encoder(
            modified,
            lengths,
        )

    torch.testing.assert_close(
        original,
        changed,
        atol=0,
        rtol=0,
    )


def test_batch_independence(encoder):
    features = torch.randn(2, 64, 1024)

    lengths = torch.tensor([64, 64])

    modified = features.clone()

    modified[1] = torch.randn_like(modified[1])

    with torch.no_grad():
        original, _, _ = encoder(
            features,
            lengths,
        )

        changed, _, _ = encoder(
            modified,
            lengths,
        )

    torch.testing.assert_close(
        original[0],
        changed[0],
    )


def test_evaluation_deterministic(encoder):
    features = torch.randn(2, 64, 1024)

    lengths = torch.tensor([34, 64])

    with torch.no_grad():
        first, _, _ = encoder(
            features,
            lengths,
        )

        second, _, _ = encoder(
            features,
            lengths,
        )

    torch.testing.assert_close(
        first,
        second,
    )


def test_training_dropout(encoder):
    encoder.train()

    features = torch.randn(2, 64, 1024)

    lengths = torch.tensor([34, 64])

    with torch.no_grad():
        first, _, _ = encoder(
            features,
            lengths,
        )

        second, _, _ = encoder(
            features,
            lengths,
        )

    assert not torch.equal(first, second)


def test_backward(encoder):
    encoder.train()

    features = torch.randn(
        2,
        64,
        1024,
        requires_grad=True,
    )

    lengths = torch.tensor([34, 64])

    memory, _, mask = encoder(
        features,
        lengths,
    )

    target = torch.randn_like(memory)

    loss = nn.functional.mse_loss(
        memory[~mask],
        target[~mask],
    )

    loss.backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert features.grad.norm().item() > 0

    for name, parameter in encoder.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name

            assert torch.isfinite(parameter.grad).all(), name


def test_padding_gradient(encoder):
    features = torch.randn(
        2,
        64,
        1024,
        requires_grad=True,
    )

    lengths = torch.tensor([17, 64])

    memory, _, mask = encoder(
        features,
        lengths,
    )

    target = torch.randn_like(memory)

    loss = nn.functional.mse_loss(
        memory[~mask],
        target[~mask],
    )

    loss.backward()

    assert features.grad is not None

    assert torch.count_nonzero(features.grad[0, 17:]) == 0

    assert torch.count_nonzero(features.grad[0, :17]) > 0


def test_state_dict_roundtrip(encoder, encoder_config):
    restored = SignEncoder(encoder_config)

    restored.load_state_dict(encoder.state_dict())

    restored.eval()

    features = torch.randn(2, 64, 1024)

    lengths = torch.tensor([34, 64])

    with torch.no_grad():
        original, _, _ = encoder(
            features,
            lengths,
        )

        reloaded, _, _ = restored(
            features,
            lengths,
        )

    torch.testing.assert_close(
        original,
        reloaded,
    )


def test_configuration_not_modified(encoder_config):
    original = encoder_config["transformer"].copy()

    SignEncoder(encoder_config)

    assert encoder_config["transformer"] == original


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("num_layers", 0),
        ("num_layers", -1),
        ("nhead", 0),
        ("nhead", 3),
        ("dim_feedforward", 0),
        ("batch_first", False),
    ],
)
def test_invalid_configuration(
    encoder_config,
    key,
    value,
):
    encoder_config["transformer"][key] = value

    with pytest.raises(ValueError):
        SignEncoder(encoder_config)


def test_invalid_input_shape(encoder):
    features = torch.randn(64, 1024)

    lengths = torch.tensor([64])

    with pytest.raises(ValueError):
        encoder(features, lengths)


def test_invalid_input_dimension(encoder):
    features = torch.randn(2, 64, 512)

    lengths = torch.tensor([64, 64])

    with pytest.raises(ValueError):
        encoder(features, lengths)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA không khả dụng",
)
def test_cuda_forward_backward(encoder):
    model = encoder.cuda()
    model.train()

    features = torch.randn(
        2,
        128,
        1024,
        device="cuda",
        requires_grad=True,
    )

    lengths = torch.tensor(
        [34, 128],
        device="cuda",
    )

    memory, memory_lengths, mask = model(
        features,
        lengths,
    )

    assert memory.is_cuda
    assert memory_lengths.is_cuda
    assert mask.is_cuda

    assert memory.shape == (2, 32, 256)
    assert memory_lengths.tolist() == [9, 32]

    target = torch.randn_like(memory)

    loss = nn.functional.mse_loss(
        memory[~mask],
        target[~mask],
    )

    loss.backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()

    for layer in model.transformer.layers:
        gradient = layer.self_attn.in_proj_weight.grad

        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.norm().item() > 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA không khả dụng",
)
def test_cuda_padding_invariance(encoder, strict_fp32):
    model = encoder.cuda()
    model.eval()

    features = torch.randn(
        8,
        512,
        1024,
        device="cuda",
    )

    lengths = torch.tensor(
        [34, 512, 61, 512, 45, 104, 81, 59],
        device="cuda",
    )

    with torch.no_grad():
        standalone, _, _ = model(
            features[:1, :34],
            lengths[:1],
        )

        batched, _, _ = model(
            features,
            lengths,
        )

    torch.testing.assert_close(
        standalone[0],
        batched[0, :9],
        atol=1e-4,
        rtol=1e-4,
    )
