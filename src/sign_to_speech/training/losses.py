"""Hàm mất mát và thống kê token cho mô hình dịch."""

from typing import NamedTuple

import torch
from torch.nn import functional as F


class TextLoss(NamedTuple):
    """Kết quả tính hàm mất mát văn bản.

    Attributes:
        loss:
            Loss trung bình trên các token hợp lệ.

        loss_sum:
            Tổng loss đã tách khỏi computational graph.

        correct:
            Số lượng token dự đoán chính xác.

        tokens:
            Tổng số token hợp lệ, không bao gồm padding.
    """

    loss: torch.Tensor
    loss_sum: torch.Tensor
    correct: torch.Tensor
    tokens: torch.Tensor


def compute_text_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pad_id: int = 0,
    label_smoothing: float = 0.0,
) -> TextLoss:
    """Tính Cross Entropy Loss cho chuỗi văn bản.

    Hỗ trợ Label Smoothing và bỏ qua các vị trí padding.

    Args:
        logits:
            Điểm dự đoán của mô hình [B, L, V].

        labels:
            Token tham chiếu [B, L].

        pad_id:
            Mã token padding.

        label_smoothing:
            Hệ số làm mượt nhãn trong khoảng [0, 1).

    Returns:
        Loss trung bình, tổng loss, số token đúng
        và tổng số token hợp lệ.

    Raises:
        ValueError:
            Khi kích thước tensor hoặc cấu hình không hợp lệ.

        TypeError:
            Khi kiểu dữ liệu tensor không phù hợp.
    """

    # Kiểm tra kích thước tensor.
    if logits.ndim != 3:
        raise ValueError("Logits phải có kích thước [B, L, V].")

    if labels.ndim != 2:
        raise ValueError("Labels phải có kích thước [B, L].")

    if logits.shape[:2] != labels.shape:
        raise ValueError("Kích thước logits và labels không khớp.")

    if logits.size(-1) <= 1:
        raise ValueError("Kích thước từ vựng phải lớn hơn 1.")

    # Kiểm tra kiểu dữ liệu.
    if not logits.is_floating_point():
        raise TypeError("Logits phải có kiểu số thực.")

    if labels.dtype != torch.long:
        raise TypeError("Labels phải có kiểu torch.long.")

    if logits.device != labels.device:
        raise ValueError("Logits và labels phải nằm trên cùng thiết bị.")

    # Kiểm tra cấu hình.
    if isinstance(pad_id, bool) or not isinstance(pad_id, int):
        raise TypeError("pad_id phải là số nguyên.")

    if not 0 <= pad_id < logits.size(-1):
        raise ValueError("pad_id nằm ngoài phạm vi từ vựng.")

    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("Label smoothing phải nằm trong khoảng [0, 1).")

    # Xác định các token hợp lệ.
    valid_mask = labels.ne(pad_id)

    num_tokens = valid_mask.sum()

    # Chuyển logits từ [B, L, V] thành [B*L, V].
    flat_logits = logits.reshape(
        -1,
        logits.size(-1),
    )

    # Chuyển labels từ [B, L] thành [B*L].
    flat_labels = labels.reshape(-1)

    # Tính tổng Cross Entropy trên các token hợp lệ.
    loss_sum = F.cross_entropy(
        flat_logits,
        flat_labels,
        ignore_index=pad_id,
        label_smoothing=label_smoothing,
        reduction="sum",
    )

    # Tránh chia cho 0 nếu toàn bộ nhãn là padding.
    loss = loss_sum / num_tokens.clamp_min(1)

    # Thống kê token đúng mà không lưu computational graph.
    with torch.no_grad():
        predictions = logits.argmax(dim=-1)

        correct = (predictions.eq(labels) & valid_mask).sum()

    return TextLoss(
        loss=loss,
        loss_sum=loss_sum.detach(),
        correct=correct,
        tokens=num_tokens,
    )
