"""Mã hóa vị trí dạng hàm sin và cos cho Transformer."""

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """Bổ sung thông tin vị trí cho chuỗi đặc trưng."""

    def __init__(
        self,
        d_model: int = 256,
        max_length: int = 512,
        dropout: float = 0.1,
    ) -> None:

        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model phải lớn hơn 0.")

        if max_length <= 0:
            raise ValueError("max_length phải lớn hơn 0.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout phải nằm trong khoảng [0, 1).")

        self.d_model = d_model

        self.max_length = max_length

        self.dropout = nn.Dropout(dropout)

        # Khởi tạo vị trí từ 0 đến max_length - 1
        positions = torch.arange(
            max_length,
            dtype=torch.float32,
        ).unsqueeze(1)

        # Tính hệ số tần số
        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32,
            )
            * (-math.log(10000.0) / d_model)
        )

        encoding = torch.zeros(
            max_length,
            d_model,
            dtype=torch.float32,
        )

        # Chiều chẵn sử dụng hàm sin
        encoding[:, 0::2] = torch.sin(positions * div_term)

        # Chiều lẻ sử dụng hàm cos
        encoding[:, 1::2] = torch.cos(positions * div_term[: d_model // 2])

        # Lưu dưới dạng buffer để di chuyển cùng mô hình
        self.register_buffer(
            "encoding",
            encoding.unsqueeze(0),
            persistent=True,
        )

    def forward(
        self,
        features: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bổ sung thông tin vị trí vào tensor [B, T, D]."""

        if features.ndim != 3:
            raise ValueError("Tensor đầu vào phải có dạng [B, T, D].")

        if features.shape[-1] != self.d_model:
            raise ValueError("Số chiều đặc trưng không hợp lệ.")

        sequence_length = features.shape[1]

        if sequence_length > self.max_length:
            raise ValueError(f"Độ dài {sequence_length} vượt giới hạn {self.max_length}.")

        if padding_mask is not None:
            if padding_mask.shape != features.shape[:2]:
                raise ValueError("Kích thước padding mask không hợp lệ.")

            if padding_mask.dtype != torch.bool:
                raise TypeError("Padding mask phải có kiểu torch.bool.")

        positional_encoding = self.encoding[
            :,
            :sequence_length,
            :,
        ].to(dtype=features.dtype)

        output = features + positional_encoding

        output = self.dropout(output)

        # Không bổ sung thông tin vị trí cho phần padding
        if padding_mask is not None:
            output = output.masked_fill(
                padding_mask.unsqueeze(-1),
                0.0,
            )

        return output
