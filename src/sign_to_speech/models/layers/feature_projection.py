"""Chiếu đặc trưng I3D sang không gian biểu diễn Transformer."""

import torch
from torch import nn


class FeatureProjection(nn.Module):
    """Biến đổi đặc trưng I3D từ input_dim sang d_model."""

    def __init__(
        self,
        input_dim: int = 1024,
        d_model: int = 256,
        dropout: float = 0.1,
        bias: bool = True,
        layer_norm: bool = True,
    ) -> None:

        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim phải lớn hơn 0.")

        if d_model <= 0:
            raise ValueError("d_model phải lớn hơn 0.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout phải nằm trong khoảng [0, 1).")

        self.input_dim = input_dim
        self.d_model = d_model

        # Chiếu đặc trưng sang không gian Transformer
        self.projection = nn.Linear(
            in_features=input_dim,
            out_features=d_model,
            bias=bias,
        )

        # Chuẩn hóa theo chiều đặc trưng
        self.norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()

        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Khởi tạo trọng số của phép chiếu tuyến tính."""

        nn.init.xavier_uniform_(self.projection.weight)

        if self.projection.bias is not None:
            nn.init.zeros_(self.projection.bias)

    def forward(
        self,
        features: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Chiếu đặc trưng từ [B, T, input_dim] sang [B, T, d_model]."""

        if features.ndim != 3:
            raise ValueError("Tensor đầu vào phải có dạng [B, T, D].")

        if features.shape[-1] != self.input_dim:
            raise ValueError(f"Mong đợi {self.input_dim} chiều, nhận được {features.shape[-1]}.")

        if padding_mask is not None:
            if padding_mask.shape != features.shape[:2]:
                raise ValueError("Kích thước padding mask không hợp lệ.")

            if padding_mask.dtype != torch.bool:
                raise TypeError("Padding mask phải có kiểu torch.bool.")

        output = self.projection(features)

        output = self.norm(output)

        output = self.dropout(output)

        # Giữ các vị trí padding bằng 0
        if padding_mask is not None:
            output = output.masked_fill(
                padding_mask.unsqueeze(-1),
                0.0,
            )

        return output
