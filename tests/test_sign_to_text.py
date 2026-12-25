"""Kiểm thử tích hợp mô hình Sign-to-Text Transformer."""

import pytest
import torch
from torch.nn import functional as F

from sign_to_speech.models.sign_to_text import (
    SignToTextModel,
    SignToTextOutput,
)
from sign_to_speech.utils.config import PROJECT_ROOT, load_yaml


@pytest.fixture
def configs():
    """Đọc cấu hình Encoder và Decoder của project."""

    root = PROJECT_ROOT / "configs/model"

    return (
        load_yaml(root / "encoder.yaml"),
        load_yaml(root / "text_decoder.yaml"),
    )


@pytest.fixture
def model(configs):
    """Khởi tạo mô hình ở chế độ đánh giá."""

    return SignToTextModel(*configs).eval()


@pytest.fixture
def inputs():
    """Tạo batch dữ liệu có độ dài khác nhau."""

    return (
        torch.randn(2, 17, 1024),
        torch.tensor([17, 5]),
        torch.tensor(
            [
                [2, 10, 11],
                [2, 20, 0],
            ]
        ),
    )


def test_dimension_mismatch(configs):
    """Kiểm tra trường hợp Encoder và Decoder khác số chiều."""

    encoder_config, decoder_config = configs

    decoder_config["decoder"]["d_model"] = 128

    with pytest.raises(ValueError, match="d_model"):
        SignToTextModel(
            encoder_config,
            decoder_config,
        )


def test_parameters(model):
    """Kiểm tra số tham số và khả năng đóng băng Encoder."""

    assert model.parameter_summary() == {
        "encoder": 3817216,
        "decoder": 4209408,
        "total": 8026624,
        "trainable": 8026624,
        "frozen": 0,
    }

    model.encoder.requires_grad_(False)

    assert model.count_parameters() == 4209408

    assert model.parameter_summary()["frozen"] == 3817216


@torch.no_grad()
def test_forward(model, inputs):
    """Kiểm tra cấu trúc và kích thước đầu ra."""

    output = model(*inputs)

    assert isinstance(output, SignToTextOutput)

    assert output.logits.shape == (2, 3, 4096)

    assert output.hidden_states.shape == (2, 3, 256)

    assert output.memory.shape == (2, 5, 256)

    assert output.memory_lengths.tolist() == [5, 2]

    assert output.memory_padding_mask.tolist() == [
        [False] * 5,
        [False] * 2 + [True] * 3,
    ]

    assert not output.memory[output.memory_padding_mask].any()

    assert not output.hidden_states[1, 2].any()

    assert torch.isfinite(output.logits).all()


@torch.no_grad()
def test_encode_decode(model, inputs):
    """Kiểm tra tính nhất quán giữa forward và encode/decode."""

    src_features, src_lengths, token_ids = inputs

    output = model(*inputs)

    memory, reduced_lengths, mask = model.encode(
        src_features,
        src_lengths,
    )

    logits, hidden_states = model.decode(
        token_ids,
        memory,
        mask,
    )

    expected = SignToTextOutput(
        logits=logits,
        hidden_states=hidden_states,
        memory=memory,
        memory_lengths=reduced_lengths,
        memory_padding_mask=mask,
    )

    torch.testing.assert_close(
        output,
        expected,
    )


@torch.no_grad()
def test_prefix(model, inputs):
    """Kiểm tra tính tự hồi quy của toàn bộ mô hình."""

    src_features, src_lengths, token_ids = inputs

    full_output = model(*inputs)

    prefix_output = model(
        src_features,
        src_lengths,
        token_ids[:, :2],
    )

    torch.testing.assert_close(
        prefix_output.logits,
        full_output.logits[:, :2],
        atol=1e-5,
        rtol=1e-5,
    )


def test_optimizer_step(model, inputs):
    """Kiểm tra cập nhật tham số Encoder và Decoder bằng AdamW."""

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.0,
    )

    weights = [
        model.encoder.frontend.feature_projection.projection.weight,
        model.decoder.embedding.weight,
    ]

    before = [weight.detach().clone() for weight in weights]

    labels = torch.tensor(
        [
            [10, 11, 3],
            [20, 3, 0],
        ]
    )

    optimizer.zero_grad(set_to_none=True)

    output = model(*inputs)

    loss = F.cross_entropy(
        output.logits.transpose(1, 2),
        labels,
        ignore_index=model.pad_id,
    )

    assert torch.isfinite(loss)

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True,
    )

    optimizer.step()

    for weight, old_weight in zip(
        weights,
        before,
        strict=True,
    ):
        assert weight.grad is not None

        assert weight.grad.norm().item() > 0

        assert not torch.equal(
            weight,
            old_weight,
        )

    assert model.decoder.output_projection.weight is model.decoder.embedding.weight
