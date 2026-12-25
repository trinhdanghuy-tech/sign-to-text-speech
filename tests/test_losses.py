"""Kiểm thử Cross Entropy Loss và thống kê token."""

import math

import pytest
import torch
from torch.nn import functional as F

from sign_to_speech.training.losses import compute_text_loss


def test_uniform_distribution():
    """Kiểm tra loss khi xác suất dự đoán phân phối đều."""

    logits = torch.zeros(1, 3, 4096)

    labels = torch.tensor([[7, 3, 0]])

    result = compute_text_loss(
        logits,
        labels,
    )

    assert result.loss.item() == pytest.approx(math.log(4096))

    assert result.tokens.item() == 2


@pytest.mark.parametrize(
    "epsilon",
    [0.0, 0.05, 0.1, 0.2],
)
def test_masked_loss(epsilon):
    """Kiểm tra Label Smoothing, padding và gradient."""

    labels = torch.tensor(
        [
            [1, 2, 3],
            [4, 0, 0],
        ]
    )

    predictions = torch.tensor(
        [
            [1, 2, 5],
            [4, 0, 0],
        ]
    )

    logits = (
        F.one_hot(
            predictions,
            num_classes=6,
        )
        .float()
        .requires_grad_()
    )

    result = compute_text_loss(
        logits,
        labels,
        label_smoothing=epsilon,
    )

    # Đối chiếu với các token hợp lệ được lọc trực tiếp.
    reference = F.cross_entropy(
        logits[labels != 0],
        labels[labels != 0],
        label_smoothing=epsilon,
    )

    torch.testing.assert_close(
        result.loss,
        reference,
    )

    torch.testing.assert_close(
        result.loss_sum,
        reference * 4,
    )

    assert not result.loss_sum.requires_grad

    assert result.correct.item() == 3
    assert result.tokens.item() == 4

    # Kiểm tra gradient.
    result.loss.backward()

    assert logits.grad is not None

    assert not logits.grad[labels == 0].any()

    assert logits.grad[labels != 0].norm() > 0


def test_all_padding():
    """Kiểm tra batch chỉ chứa padding."""

    logits = torch.randn(
        1,
        3,
        6,
        requires_grad=True,
    )

    labels = torch.full(
        (1, 3),
        5,
    )

    result = compute_text_loss(
        logits,
        labels,
        pad_id=5,
        label_smoothing=0.1,
    )

    assert result.loss.item() == 0
    assert result.tokens.item() == 0
    assert result.correct.item() == 0

    result.loss.backward()

    assert logits.grad is not None
    assert not logits.grad.any()


def test_invalid_inputs():
    """Kiểm tra dữ liệu và cấu hình không hợp lệ."""

    logits = torch.zeros(1, 2, 6)

    labels = torch.ones(
        1,
        2,
        dtype=torch.long,
    )

    invalid_inputs = [
        (logits[0], labels),
        (logits, labels[0]),
        (logits, labels[:, :1]),
        (logits[:, :, :1], labels),
        (logits, labels.to("meta")),
    ]

    for invalid_logits, invalid_labels in invalid_inputs:
        with pytest.raises(ValueError):
            compute_text_loss(
                invalid_logits,
                invalid_labels,
            )

    with pytest.raises(TypeError):
        compute_text_loss(
            logits.long(),
            labels,
        )

    with pytest.raises(TypeError):
        compute_text_loss(
            logits,
            labels.float(),
        )

    with pytest.raises(TypeError):
        compute_text_loss(
            logits,
            labels,
            pad_id=True,
        )

    with pytest.raises(ValueError):
        compute_text_loss(
            logits,
            labels,
            pad_id=6,
        )

    with pytest.raises(ValueError):
        compute_text_loss(
            logits,
            labels,
            label_smoothing=1.0,
        )
