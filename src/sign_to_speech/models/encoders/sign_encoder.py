"""Transformer Encoder cho chuỗi đặc trưng ngôn ngữ ký hiệu."""

from typing import Any

import torch
from torch import nn

from sign_to_speech.models.layers.visual_frontend import VisualFrontend


class SignEncoder(nn.Module):
    """Mã hóa đặc trưng thị giác thành biểu diễn ngữ cảnh.

    Kiến trúc bao gồm Visual Frontend và các lớp Transformer
    Encoder sử dụng cơ chế self-attention hai chiều.

    Đầu ra được sử dụng làm bộ nhớ cho Text Decoder
    và Speech Unit Decoder.
    """

    def __init__(
        self,
        config: dict[str, Any],
    ) -> None:
        super().__init__()

        encoder_config = config["encoder"]

        transformer_config = config["transformer"].copy()

        self.input_dim = encoder_config["input_dim"]

        self.d_model = encoder_config["d_model"]

        self.num_layers = transformer_config.pop("num_layers")

        self.nhead = transformer_config["nhead"]

        if self.num_layers <= 0:
            raise ValueError("Số lớp Transformer Encoder phải lớn hơn 0.")

        if self.nhead <= 0:
            raise ValueError("Số attention head phải lớn hơn 0.")

        if self.d_model % self.nhead != 0:
            raise ValueError("d_model phải chia hết cho nhead.")

        if not transformer_config.get("batch_first", False):
            raise ValueError("SignEncoder yêu cầu batch_first=True.")

        if transformer_config["dim_feedforward"] <= 0:
            raise ValueError("Kích thước Feed Forward phải lớn hơn 0.")

        # Bước 1: Xử lý đặc trưng thị giác.
        self.frontend = VisualFrontend(config)

        # Bước 2: Xây dựng một lớp Transformer Encoder.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            **transformer_config,
        )

        # Bước 3: Xếp chồng các lớp Transformer Encoder.
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=self.num_layers,
            norm=nn.LayerNorm(self.d_model),
            enable_nested_tensor=False,
        )

        # Bước 4: Khởi tạo trọng số các lớp Transformer.
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Khởi tạo độc lập các ma trận trọng số Transformer."""

        for parameter in self.transformer.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        src_features: torch.Tensor,
        src_lengths: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Mã hóa chuỗi I3D.

        Args:
            src_features: Đặc trưng I3D [B, T, 1024].
            src_lengths: Độ dài hợp lệ của từng video [B].

        Returns:
            memory: Biểu diễn Encoder [B, T', D].
            memory_lengths: Độ dài sau giảm mẫu [B].
            memory_padding_mask: Padding mask [B, T'].
        """

        # Chiếu đặc trưng, giảm độ dài và mã hóa vị trí.
        features, memory_lengths, memory_padding_mask = self.frontend(
            src_features,
            src_lengths,
        )

        # Học ngữ cảnh giữa các bước thời gian.
        memory = self.transformer(
            features,
            src_key_padding_mask=memory_padding_mask,
        )

        # Đưa các vị trí padding về 0.
        memory = memory.masked_fill(
            memory_padding_mask.unsqueeze(-1),
            0.0,
        )

        return (
            memory,
            memory_lengths,
            memory_padding_mask,
        )

    def count_parameters(
        self,
        trainable_only: bool = True,
    ) -> int:
        """Đếm tổng số tham số của Encoder."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if not trainable_only or parameter.requires_grad
        )
