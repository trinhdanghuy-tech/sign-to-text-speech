"""Khối xử lý đặc trưng thị giác trước Transformer Encoder."""

from typing import Any

import torch
from torch import nn

from sign_to_speech.data.collate import create_padding_mask
from sign_to_speech.models.layers.feature_projection import (
    FeatureProjection,
)
from sign_to_speech.models.layers.positional_encoding import (
    SinusoidalPositionalEncoding,
)
from sign_to_speech.models.layers.temporal_subsampling import (
    TemporalSubsampling,
)


class VisualFrontend(nn.Module):
    """Tích hợp Feature Projection, Conv1D và Positional Encoding."""

    def __init__(
        self,
        config: dict[str, Any],
    ) -> None:

        super().__init__()

        encoder_config = config["encoder"]

        projection_config = config["feature_projection"]

        subsampling_config = config["temporal_subsampling"]

        position_config = config["positional_encoding"]

        self.input_dim = encoder_config["input_dim"]

        self.d_model = encoder_config["d_model"]

        self.feature_projection = FeatureProjection(
            input_dim=self.input_dim,
            d_model=self.d_model,
            **projection_config,
        )

        self.temporal_subsampling = TemporalSubsampling(
            d_model=self.d_model,
            **subsampling_config,
        )

        if position_config["type"] != "sinusoidal":
            raise ValueError("Chưa hỗ trợ phương pháp mã hóa vị trí này.")

        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=self.d_model,
            max_length=position_config["max_length"],
            dropout=position_config["dropout"],
        )

    def forward(
        self,
        src_features: torch.Tensor,
        src_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Xử lý chuỗi I3D trước khi truyền vào Encoder."""

        if src_features.ndim != 3:
            raise ValueError("Đặc trưng phải có dạng [B, T, D].")

        src_lengths = src_lengths.to(src_features.device)

        # Bước 1: Tạo mask từ độ dài thực tế
        src_padding_mask = create_padding_mask(
            src_lengths,
            src_features.shape[1],
        )

        # Bước 2: Chiếu đặc trưng 1024 xuống 256 chiều
        features = self.feature_projection(
            src_features,
            src_padding_mask,
        )

        # Bước 3: Giảm chiều thời gian
        features, lengths, padding_mask = self.temporal_subsampling(
            features,
            src_lengths,
        )

        # Bước 4: Bổ sung thông tin vị trí
        features = self.positional_encoding(
            features,
            padding_mask,
        )

        return features, lengths, padding_mask
