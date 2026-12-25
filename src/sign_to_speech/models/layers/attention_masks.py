"""Các hàm tạo attention mask cho kiến trúc Transformer."""

import torch


def create_causal_mask(
    sequence_length: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Tạo causal mask cho quá trình giải mã tự hồi quy.

    Args:
        sequence_length: Độ dài chuỗi đầu vào Decoder.
        device: Thiết bị lưu tensor.

    Returns:
        Tensor boolean có kích thước [T, T].
        True biểu thị vị trí bị che trong nn.Transformer.
        False biểu thị vị trí được phép attention.

    Raises:
        TypeError: Khi độ dài không phải số nguyên.
        ValueError: Khi độ dài không hợp lệ.
    """

    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
        raise TypeError("Độ dài chuỗi phải là số nguyên.")

    if sequence_length <= 0:
        raise ValueError("Độ dài chuỗi phải lớn hơn 0.")

    mask = torch.ones(
        (sequence_length, sequence_length),
        dtype=torch.bool,
        device=device,
    )

    return torch.triu(
        mask,
        diagonal=1,
    )
